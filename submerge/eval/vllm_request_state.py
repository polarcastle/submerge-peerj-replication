"""Request-local compressed KV state keyed by stable block and prefill generation."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..compress.svd_compressor import SVDCompressor
from .vllm_request_registry import BlockRequestTracker, PromptRegistry, RequestIdentity


@dataclass
class RequestKVState:
    identity: RequestIdentity
    compressor: SVDCompressor
    reference_k: torch.Tensor | None
    reference_v: torch.Tensor | None
    rope_positions: torch.Tensor
    decode_steps: int = 0
    prefill_index: int = 1
    cohort_eligible: bool = True
    role: str = "independent_svd"
    basis_version: int = 1
    validation_history: list = field(default_factory=list)
    shadow_record: dict = field(default_factory=dict)
    accounting_bytes: int | None = None
    merge_report: dict | None = None

    @property
    def reference_retained(self) -> bool:
        return self.reference_k is not None and self.reference_v is not None

    @property
    def logical_bytes(self) -> int:
        return self.accounting_bytes if self.accounting_bytes is not None \
            else int(self.compressor.num_bytes())


class RequestStateStore:
    def __init__(self, layer_idx: int, num_kv_heads: int, head_dim: int,
                 *, rK: int = 96, rV: int = 128, registry: PromptRegistry | None = None,
                 warmup_states: int = 0, latent_backing=None,
                 retain_reference: bool = True):
        if warmup_states < 0:
            raise ValueError("warmup_states must be non-negative")
        self.warmup_states = warmup_states
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rK = rK
        self.rV = rV
        self.latent_backing = latent_backing
        self.retain_reference = retain_reference
        self.tracker = BlockRequestTracker(registry)
        self._states: dict[tuple[int, int], RequestKVState] = {}
        self._active_by_block: dict[int, tuple[int, int]] = {}
        self.prefill_count = 0

    def begin_prefill(self, block_id: int, token_ids, key: torch.Tensor,
                      value: torch.Tensor, positions: torch.Tensor,
                      block_ids=None) -> RequestKVState:
        self._check_kv(key, value, positions)
        latent_store = self.latent_backing.writer(
            (block_id,) if block_ids is None or len(block_ids) == 0 else block_ids) \
            if self.latent_backing is not None else None
        compressor = SVDCompressor(self.layer_idx, self.num_kv_heads, self.head_dim,
                                   self.rK, self.rV, latent_store=latent_store)
        compressor.compress_prefill(key.transpose(0, 1), value.transpose(0, 1))
        identity = self.tracker.begin_prefill(block_id, token_ids)
        previous_key = self._active_by_block.get(block_id)
        if previous_key is not None:
            self._states.pop(previous_key, None)
        self.prefill_count += 1
        state = RequestKVState(identity, compressor,
                               key.detach().clone() if self.retain_reference else None,
                               value.detach().clone() if self.retain_reference else None,
                               positions.detach().clone(),
                               basis_version=self.prefill_count,
                               prefill_index=self.prefill_count,
                               cohort_eligible=self.prefill_count > self.warmup_states)
        key_id = (identity.block_id, identity.generation)
        self._states[key_id] = state
        self._active_by_block[block_id] = key_id
        return state

    def append_decode(self, block_id: int, key: torch.Tensor,
                      value: torch.Tensor, positions: torch.Tensor,
                      block_ids=None) -> RequestKVState:
        self._check_kv(key, value, positions, decode=True)
        state = self.get(block_id)
        if state.compressor.latent_store is not None and block_ids is not None:
            state.compressor.latent_store.set_block_ids(block_ids)
        if self.retain_reference and not state.reference_retained:
            raise RuntimeError("decode reference is unavailable")
        state.compressor.update_decode(key.transpose(0, 1), value.transpose(0, 1))
        if self.retain_reference:
            state.reference_k = torch.cat([state.reference_k, key], dim=0)
            state.reference_v = torch.cat([state.reference_v, value], dim=0)
        state.rope_positions = torch.cat([state.rope_positions, positions.detach()], dim=-1)
        state.decode_steps += 1
        self._check_token_count(state)
        return state

    def get(self, block_id: int) -> RequestKVState:
        identity = self.tracker.get(block_id)
        key_id = (identity.block_id, identity.generation)
        if self._active_by_block.get(block_id) != key_id or key_id not in self._states:
            raise KeyError(f"missing compressed state for block {block_id}")
        return self._states[key_id]

    def active_states(self) -> list[RequestKVState]:
        return [self._states[key] for key in sorted(self._states)]

    def retire(self, block_id: int) -> None:
        key_id = self._active_by_block.pop(block_id)
        self.tracker.retire(block_id)
        del self._states[key_id]

    def release_dense_reference(self, block_id: int) -> None:
        state = self.get(block_id)
        state.reference_k = None
        state.reference_v = None

    def manifest(self) -> list[dict]:
        records = []
        for (block_id, generation), state in sorted(self._states.items()):
            registration = state.identity.registration
            self._check_token_count(state)
            reference_bytes = 0
            if state.reference_retained:
                reference_bytes = (state.reference_k.numel() + state.reference_v.numel()) \
                    * state.reference_k.element_size()
            records.append({
                "layer_idx": self.layer_idx,
                "block_id": block_id,
                "generation": generation,
                "prefill_count": self.prefill_count,
                "prefill_index": state.prefill_index,
                "cohort_eligible": state.cohort_eligible,
                "request_key": f"{block_id}:{generation}",
                "tokens": state.compressor.n_tokens,
                "decode_steps": state.decode_steps,
                "role": state.role,
                "basis_version": state.basis_version,
                "registered": registration is not None,
                "content_hash": state.identity.content_hash,
                "compatibility_key": state.identity.compatibility_key,
                "cohort_id": registration.cohort_id if registration is not None else None,
                "master_request_id": registration.master_request_id if registration is not None else None,
                "compressed_bytes": state.logical_bytes,
                "dense_reference_bytes": int(reference_bytes),
                "reference_storage_not_freed": state.reference_retained,
                "merge_report": state.merge_report,
            })
        return records

    def _check_kv(self, key: torch.Tensor, value: torch.Tensor,
                  positions: torch.Tensor, *, decode: bool = False) -> None:
        if key.ndim != 3 or value.ndim != 3 or key.shape != value.shape:
            raise ValueError("request K/V must have identical [tokens, heads, dim] shapes")
        if key.shape[1:] != (self.num_kv_heads, self.head_dim):
            raise ValueError("request K/V head dimensions do not match the attention layer")
        if key.shape[0] <= 0 or (decode and key.shape[0] != 1):
            raise ValueError("decode expects one token")
        if positions.shape[-1] != key.shape[0]:
            raise ValueError("positions do not match request tokens")

    def _check_token_count(self, state: RequestKVState) -> None:
        if state.reference_retained and state.reference_k.shape[0] != state.compressor.n_tokens:
            raise RuntimeError("request token count differs between compressor and dense reference")
        if state.rope_positions.shape[-1] != state.compressor.n_tokens:
            raise RuntimeError("request token count differs from rotary positions")
