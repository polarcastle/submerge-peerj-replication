"""Request-local compressed KV state keyed by stable block and prefill generation."""
from __future__ import annotations

from dataclasses import dataclass, field

import os
from pathlib import Path

import torch

from ..compress.accounting import independent_svd_breakdown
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
    prompt_token_ids: tuple[int, ...] = ()

    @property
    def reference_retained(self) -> bool:
        return self.reference_k is not None and self.reference_v is not None

    @property
    def logical_bytes(self) -> int:
        return self.accounting_bytes if self.accounting_bytes is not None \
            else int(self.compressor.num_bytes())


def request_state_bytes_breakdown(state: RequestKVState) -> dict[str, int]:
    if state.role == "cohort_member" and state.merge_report \
            and state.merge_report.get("bytes_breakdown") is not None:
        output = {name: int(value) for name, value in state.merge_report["bytes_breakdown"].items()}
    else:
        output = independent_svd_breakdown(state.compressor,
                                           shared_master=state.role == "cohort_master")
    if sum(output.values()) != state.logical_bytes:
        raise RuntimeError("request-state seven-component accounting mismatch")
    return output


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
        self._request_block_ids: dict[str, int] = {}
        self.native_prefix_blocks: set[int] = set()
        self.native_prefix_request_ids: set[str] = set()
        self._completed_cohorts: set[str] = set()
        self.prefill_count = 0
        self.remote_import_count = 0

    def begin_prefill(self, block_id: int, token_ids, key: torch.Tensor,
                      value: torch.Tensor, positions: torch.Tensor,
                      block_ids=None, request_key: str | None = None) -> RequestKVState:
        if request_key is not None and (not request_key or request_key in self._request_block_ids):
            raise ValueError("request_key must be non-empty and have no active prefill")
        if request_key is not None and block_id in self._active_by_block:
            block_id = 1_000_000_000 + self.prefill_count
            while block_id in self._active_by_block:
                block_id += 1
        self.native_prefix_blocks.discard(block_id)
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
        for active_request, active_block in list(self._request_block_ids.items()):
            if active_block == block_id:
                del self._request_block_ids[active_request]
        if request_key is not None:
            self._request_block_ids[request_key] = block_id
        self.prefill_count += 1
        state = RequestKVState(identity, compressor,
                               key.detach().clone() if self.retain_reference else None,
                               value.detach().clone() if self.retain_reference else None,
                               positions.detach().clone(),
                               basis_version=self.prefill_count,
                               prefill_index=self.prefill_count,
                               cohort_eligible=self.prefill_count > self.warmup_states,
                               prompt_token_ids=tuple(int(token) for token in token_ids)
                                   if token_ids is not None else ())
        key_id = (identity.block_id, identity.generation)
        self._states[key_id] = state
        self._active_by_block[block_id] = key_id
        return state

    def begin_remote_packed_cohort(self, block_id: int, positions: torch.Tensor,
                                   request_key: str | None = None) -> RequestKVState:
        source = os.environ.get("SUBMERGE_PD_IMPORT_FILE")
        if not source or self.latent_backing is not None or self.retain_reference:
            raise RuntimeError("packed cohort import requires explicit continuous compressed state")
        from .pd_cohort_state import (PackedCohortCompressor, PackedCohortLayer,
                                      unpack_cohort_bundle)
        header, layers = unpack_cohort_bundle(Path(source).read_bytes())
        if self.layer_idx not in layers:
            raise ValueError(f"packed cohort lacks layer {self.layer_idx}")
        packed = PackedCohortLayer(layers[self.layer_idx].metadata,
                                   layers[self.layer_idx].tensors, positions.device)
        ordinal = self.remote_import_count
        if ordinal not in (0, 1):
            raise ValueError("the initial packed cohort protocol supports one master and one member")
        merged = packed.metadata.get("layer_mode") == "shared_key_subspace"
        role = ("cohort_master" if ordinal == 0 else "cohort_member") if merged \
            else "independent_svd"
        prompt_token_ids = tuple(int(token) for token in header[
            "master_prompt_token_ids" if ordinal == 0 else "member_prompt_token_ids"])
        prompt_tokens = len(prompt_token_ids)
        if prompt_tokens != int(positions.reshape(-1)[-1].item()):
            raise ValueError("packed cohort prompt length differs from decode position")
        if ordinal == 0:
            compressor = SVDCompressor(self.layer_idx, self.num_kv_heads, self.head_dim,
                                       self.rK, self.rV)
            compressor.key_basis = packed.tensors["master_key_basis"]
            compressor.value_basis_used = packed.tensors["master_value_basis"]
            compressor.Z_K = packed.tensors["master_z_k"]
            compressor.Z_V = packed.tensors["master_z_v"]
            compressor.n_tokens = prompt_tokens
            accounting_bytes = None
            merge_report = None
        elif not merged:
            compressor = SVDCompressor(self.layer_idx, self.num_kv_heads, self.head_dim,
                                       self.rK, self.rV)
            compressor.key_basis = packed.tensors["member_key_basis"]
            compressor.value_basis_used = packed.tensors["member_value_basis"]
            compressor.Z_K = packed.tensors["member_z_k"]
            compressor.Z_V = packed.tensors["member_z_v"]
            compressor.n_tokens = prompt_tokens
            accounting_bytes = None
            merge_report = {"merged": False, "reason": packed.metadata["fallback_reason"],
                            "bytes_breakdown": packed.metadata["bytes_breakdown"],
                            "merge_policy": packed.metadata.get("merge_policy"),
                            "plan_sha256": packed.metadata.get("plan_sha256"),
                            "basis_version": packed.metadata["basis_version"]}
        else:
            compressor = PackedCohortCompressor(packed, layer_idx=self.layer_idx,
                num_kv_heads=self.num_kv_heads, head_dim=self.head_dim,
                member_bytes=int(packed.metadata["member_bytes"]))
            accounting_bytes = int(packed.metadata["member_bytes"])
            merge_report = {"merged": True, "bytes_breakdown": packed.metadata["bytes_breakdown"],
                            "merge_policy": packed.metadata.get("merge_policy"),
                            "plan_sha256": packed.metadata.get("plan_sha256"),
                            "basis_version": packed.metadata["basis_version"]}
        if request_key is not None and request_key in self._request_block_ids:
            raise ValueError("request_key already has an active remote state")
        if request_key is not None and block_id in self._active_by_block:
            block_id = 1_000_000_000 + self.remote_import_count
            while block_id in self._active_by_block:
                block_id += 1
        identity = self.tracker.begin_prefill(block_id, prompt_token_ids)
        position_rows = int(os.environ.get("SUBMERGE_PD_POSITION_ROWS", "1"))
        initial_positions = torch.arange(prompt_tokens, device=positions.device,
                                         dtype=positions.dtype)
        if position_rows == 3:
            initial_positions = initial_positions.reshape(1, prompt_tokens).repeat(3, 1)
        elif position_rows != 1:
            raise ValueError("compressed PD position rows must be 1 or 3")
        state = RequestKVState(identity, compressor, None, None, initial_positions,
            prefill_index=0, cohort_eligible=False, role=role,
            basis_version=int(packed.metadata["basis_version"]), accounting_bytes=accounting_bytes,
            merge_report=merge_report, prompt_token_ids=prompt_token_ids)
        key_id = (identity.block_id, identity.generation)
        self._states[key_id] = state
        self._active_by_block[block_id] = key_id
        if request_key is not None:
            self._request_block_ids[request_key] = block_id
        self.remote_import_count += 1
        return state

    def begin_remote_decode(self, block_id: int, positions: torch.Tensor,
                            block_ids=None) -> RequestKVState:
        source = os.environ.get("SUBMERGE_PD_IMPORT_FILE")
        if not source or self.latent_backing is None or self.retain_reference:
            raise RuntimeError("remote compressed decode requires an imported BF16 latent payload")
        from .pd_compressed_state import read_consumer_layer
        header, tensors = read_consumer_layer(source, self.layer_idx, positions.device)
        prompt_tokens = int(header["prompt_tokens"])
        if prompt_tokens != int(positions.reshape(-1)[-1].item()):
            raise ValueError("remote compressed prompt length differs from the decode position")
        latent_store = self.latent_backing.writer(block_ids)
        latent_store.rank_k = int(header["rank_k"]) if "rank_k" in header else self.rK
        latent_store.rank_v = int(header["rank_v"]) if "rank_v" in header else self.rV
        latent_store.n_tokens = prompt_tokens
        compressor = SVDCompressor(self.layer_idx, self.num_kv_heads, self.head_dim,
                                   self.rK, self.rV, latent_store=latent_store)
        compressor.key_basis = tensors["key_basis"]
        compressor.value_basis_used = tensors["value_basis"]
        compressor.n_tokens = prompt_tokens
        prompt_token_ids = tuple(int(token) for token in header["prompt_token_ids"])
        identity = self.tracker.begin_prefill(block_id, prompt_token_ids)
        position_rows = int(os.environ.get("SUBMERGE_PD_POSITION_ROWS", "1"))
        if position_rows not in (1, 3):
            raise ValueError("compressed PD position rows must be 1 or 3")
        initial_positions = torch.arange(
            prompt_tokens, device=positions.device, dtype=positions.dtype)
        if position_rows == 3:
            initial_positions = initial_positions.reshape(1, prompt_tokens).repeat(3, 1)
        state = RequestKVState(
            identity, compressor, None, None, initial_positions,
            prefill_index=0, cohort_eligible=False, basis_version=0,
            prompt_token_ids=prompt_token_ids)
        key_id = (identity.block_id, identity.generation)
        self._states[key_id] = state
        self._active_by_block[block_id] = key_id
        self.remote_import_count += 1
        return state

    def append_decode(self, block_id: int, key: torch.Tensor,
                      value: torch.Tensor, positions: torch.Tensor,
                      block_ids=None, request_key: str | None = None) -> RequestKVState:
        self._check_kv(key, value, positions, decode=True)
        try:
            state = self.get(block_id, request_key=request_key)
        except KeyError:
            if not os.environ.get("SUBMERGE_PD_IMPORT_FILE"):
                raise
            if os.environ.get("SUBMERGE_PD_PACKED_COHORT") == "1":
                state = self.begin_remote_packed_cohort(block_id, positions, request_key=request_key)
            else:
                state = self.begin_remote_decode(block_id, positions, block_ids=block_ids)
        if state.compressor.latent_store is not None and block_ids is not None:
            state.compressor.latent_store.set_block_ids(block_ids)
        if self.retain_reference and not state.reference_retained:
            raise RuntimeError("decode reference is unavailable")
        state.compressor.update_decode(key.transpose(0, 1), value.transpose(0, 1))
        if self.retain_reference:
            state.reference_k = torch.cat([state.reference_k, key], dim=0)
            state.reference_v = torch.cat([state.reference_v, value], dim=0)
        appended_positions = positions.detach()
        if state.rope_positions.ndim == 2:
            if appended_positions.ndim == 1:
                appended_positions = appended_positions.unsqueeze(0)
            if state.rope_positions.shape[0] == 3 and appended_positions.shape[0] == 1:
                appended_positions = appended_positions.repeat(3, 1)
        state.rope_positions = torch.cat([state.rope_positions, appended_positions], dim=-1)
        state.decode_steps += 1
        self._check_token_count(state)
        return state

    def get(self, block_id: int, *, request_key: str | None = None) -> RequestKVState:
        if request_key is not None:
            if request_key not in self._request_block_ids:
                raise KeyError(f"unknown request ID: {request_key}")
            block_id = self._request_block_ids[request_key]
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
        for request_id, active_block in list(self._request_block_ids.items()):
            if active_block == block_id:
                del self._request_block_ids[request_id]

    def prune_finished(self, max_new_tokens: int, *, retain_masters: bool = False) -> list[int]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        finished = []
        for state in self.active_states():
            registration = state.identity.registration
            if registration is None:
                continue
            expected = len(registration.envelope.prompt_token_ids) + max_new_tokens - 1
            if state.compressor.n_tokens == expected:
                finished.append(state)
        retired = []
        for state in finished:
            registration = state.identity.registration
            cohort_id = registration.cohort_id
            is_master = registration.envelope.request_id == registration.master_request_id
            if retain_masters and is_master and registration.merge_policy == "frozen_rc_psm" \
                    and cohort_id not in self._completed_cohorts:
                continue
            if retain_masters and not is_master and registration.merge_policy == "frozen_rc_psm":
                self._completed_cohorts.add(cohort_id)
            block_id = state.identity.block_id
            self.retire(block_id)
            retired.append(block_id)
        if retain_masters:
            for state in self.active_states():
                registration = state.identity.registration
                if registration is not None and registration.cohort_id in self._completed_cohorts:
                    block_id = state.identity.block_id
                    self.retire(block_id)
                    retired.append(block_id)
        return retired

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
                "bytes_breakdown": request_state_bytes_breakdown(state),
                "merge_policy": registration.merge_policy if registration is not None else None,
                "plan_sha256": registration.plan_sha256 if registration is not None else None,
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
