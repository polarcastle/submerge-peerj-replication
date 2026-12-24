"""Packed master/member state with shared-basis and sparse-residual reconstruction."""
from __future__ import annotations

import os
from pathlib import Path

import torch

from ..compress.accounting import independent_svd_breakdown
from .pd_compressed_state import decode_state, encode_state


def pack_cohort_layer(master, member, *, layer_idx: int) -> bytes:
    if master.compressor.latent_store is not None or member.compressor.latent_store is not None:
        raise NotImplementedError("packed cohort uses explicit continuous tensors")
    if len(master.identity.registration.envelope.prompt_token_ids) != master.compressor.n_tokens \
            or len(member.identity.registration.envelope.prompt_token_ids) != member.compressor.n_tokens:
        raise ValueError("registered prompt lengths must match cached compressed tokens")
    if member.role != "cohort_member":
        metadata = {
            "representation": "packed_submerge_cohort_layer_v1",
            "layer_mode": "independent_svd_fallback", "layer_idx": int(layer_idx),
            "master_id": master.identity.registration.envelope.request_id,
            "member_id": member.identity.registration.envelope.request_id,
            "cohort_id": member.identity.registration.cohort_id,
            "basis_version": int(member.basis_version),
            "master_tokens": int(master.compressor.n_tokens),
            "member_tokens": int(member.compressor.n_tokens),
            "rank_k": int(member.compressor.key_basis.shape[-1]),
            "rank_v": int(member.compressor.value_basis_used.shape[-1]),
            "residual_rows": 0, "member_bytes": int(member.compressor.num_bytes()),
            "master_bytes": int(master.compressor.num_bytes()),
            "member_full_key_cache_bytes_excluded": 0,
            "original_runtime_dense_residual_bytes": 0,
            "bytes_breakdown": independent_svd_breakdown(member.compressor),
            "merge_policy": member.identity.registration.merge_policy,
            "plan_sha256": member.identity.registration.plan_sha256,
            "fallback_reason": (member.merge_report or {}).get("reason", "not_merged"),
            "master_prompt_token_ids": list(master.identity.registration.envelope.prompt_token_ids),
            "member_prompt_token_ids": list(member.identity.registration.envelope.prompt_token_ids),
        }
        tensors = {}
        for prefix, state in (("master", master), ("member", member)):
            tensors[f"{prefix}_key_basis"] = state.compressor.key_basis
            tensors[f"{prefix}_value_basis"] = state.compressor.value_basis_used
            tensors[f"{prefix}_z_k"] = state.compressor.Z_K
            tensors[f"{prefix}_z_v"] = state.compressor.Z_V
        return encode_state(metadata, tensors)
    if not member.compressor.merged_correction:
        raise ValueError("member must have an active merged correction")
    correction = member.compressor.merged_correction
    indices = [int(index) for index in correction["residual_row_idx"]]
    tensors = {
        "master_key_basis": master.compressor.key_basis,
        "master_value_basis": master.compressor.value_basis_used,
        "master_z_k": master.compressor.Z_K,
        "master_z_v": master.compressor.Z_V,
        "member_value_basis": member.compressor.value_basis_used,
        "member_z_v": member.compressor.Z_V,
        "tail": correction["tail"],
        "residual_values": member.compressor.residual_k[:, indices].contiguous(),
        "residual_rows": torch.tensor(indices, dtype=torch.int32),
    }
    for head, (left, right) in enumerate(correction["factors"]):
        tensors[f"delta_left_{head}"] = left
        tensors[f"delta_right_{head}"] = right
    if correction.get("master_row_indices") is not None:
        tensors["master_row_indices"] = torch.tensor(correction["master_row_indices"],
                                                      dtype=torch.int32)
    metadata = {
        "representation": "packed_submerge_cohort_layer_v1",
        "layer_mode": "shared_key_subspace",
        "layer_idx": int(layer_idx), "master_id": master.identity.registration.envelope.request_id,
        "member_id": member.identity.registration.envelope.request_id,
        "cohort_id": member.identity.registration.cohort_id,
        "basis_version": int(member.basis_version),
        "master_tokens": int(master.compressor.n_tokens),
        "member_tokens": int(member.compressor.n_tokens),
        "rank_k": int(master.compressor.key_basis.shape[-1]),
        "rank_v": int(member.compressor.value_basis_used.shape[-1]),
        "residual_rows": len(indices),
        "alignment": "exact_token_sequence_match_v1" if "master_row_indices" in tensors
            else "positional_prefix_v0",
        "member_bytes": int(member.accounting_bytes),
        "master_bytes": int(master.compressor.num_bytes()),
        "member_full_key_cache_bytes_excluded":
            member.compressor.Z_K.numel() * member.compressor.Z_K.element_size(),
        "original_runtime_dense_residual_bytes":
            member.compressor.residual_k.numel() * member.compressor.residual_k.element_size()
            + member.compressor.residual_v.numel() * member.compressor.residual_v.element_size(),
        "bytes_breakdown": member.merge_report["bytes_breakdown"],
        "merge_policy": member.merge_report.get("merge_policy"),
        "plan_sha256": member.merge_report.get("plan_sha256"),
        "master_prompt_token_ids": list(master.identity.registration.envelope.prompt_token_ids),
        "member_prompt_token_ids": list(member.identity.registration.envelope.prompt_token_ids),
    }
    return encode_state(metadata, tensors)


def write_producer_cohort_layer(directory: str, master, member, *, layer_idx: int) -> None:
    payload = pack_cohort_layer(master, member, layer_idx=layer_idx)
    path = Path(directory) / f"layer_{int(layer_idx)}.cohortstate"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def bundle_cohort_layers(directory: str, expected_prompt_tokens) -> bytes:
    paths = sorted(Path(directory).glob("layer_*.cohortstate"))
    if not paths:
        raise ValueError("no packed cohort layers are available")
    bundle = {"representation": "packed_submerge_cohort_bundle_v1", "layer_records": {}}
    tensors = {}
    layers = []
    common = ("master_id", "member_id", "cohort_id", "master_prompt_token_ids",
              "member_prompt_token_ids", "merge_policy", "plan_sha256")
    for path in paths:
        metadata, layer_tensors = decode_state(path.read_bytes())
        layer = int(metadata["layer_idx"])
        public = {key: value for key, value in metadata.items()
                  if key not in ("format", "tensors", "representation", "layer_idx")}
        if layers:
            for key in common:
                if bundle.get(key) != public.get(key):
                    raise ValueError(f"packed cohort layers disagree on {key}")
        else:
            for key in common:
                bundle[key] = public.get(key)
        bundle["layer_records"][str(layer)] = public
        for name, tensor in layer_tensors.items():
            tensors[f"layer_{layer}.{name}"] = tensor
        layers.append(layer)
    cached_by_request = {"master": len(bundle["master_prompt_token_ids"]),
                         "member": len(bundle["member_prompt_token_ids"])}
    expected_by_request = expected_prompt_tokens if isinstance(expected_prompt_tokens, list) \
        else [expected_prompt_tokens, expected_prompt_tokens]
    if len(expected_by_request) != 2 or any(
            expected_by_request[index] != cached_by_request[role] + 1
            for index, role in enumerate(("master", "member"))):
        raise ValueError("packed cohort expects one trailing PD token per request")
    bundle.update({"layers": layers, "prompt_tokens": cached_by_request["master"],
                   "prompt_tokens_by_request": cached_by_request,
                   "submitted_prompt_tokens": expected_by_request,
                   "trailing_tokens_on_consumer": 1})
    return encode_state(bundle, tensors)


def unpack_cohort_bundle(payload: bytes) -> tuple[dict, dict[int, PackedCohortLayer]]:
    metadata, tensors = decode_state(payload)
    if metadata.get("representation") != "packed_submerge_cohort_bundle_v1":
        raise ValueError("invalid packed cohort bundle")
    layers = {}
    for layer in metadata.get("layers", []):
        prefix = f"layer_{int(layer)}."
        selected = {name[len(prefix):]: tensor for name, tensor in tensors.items()
                    if name.startswith(prefix)}
        layer_metadata = {key: value for key, value in metadata.items()
                          if key not in ("format", "tensors", "layer_records")}
        layer_metadata.update(metadata["layer_records"][str(int(layer))])
        layer_metadata.update({"representation": "packed_submerge_cohort_layer_v1",
                               "layer_idx": int(layer)})
        layers[int(layer)] = PackedCohortLayer(layer_metadata, selected)
    if not layers:
        raise ValueError("packed cohort bundle contains no layers")
    return metadata, layers


class PackedCohortLayer:
    def __init__(self, metadata: dict, tensors: dict[str, torch.Tensor], device=None):
        if metadata.get("representation") != "packed_submerge_cohort_layer_v1":
            raise ValueError("unsupported packed cohort representation")
        self.metadata = metadata
        self.tensors = {name: tensor.to(device) if device is not None else tensor
                        for name, tensor in tensors.items()}
        self.heads = int(self.tensors["master_key_basis"].shape[0])

    @classmethod
    def from_bytes(cls, payload: bytes, device=None):
        metadata, tensors = decode_state(payload)
        return cls(metadata, tensors, device)

    def _member_coefficients(self) -> torch.Tensor:
        if self.metadata.get("layer_mode") == "independent_svd_fallback":
            return self.tensors["member_z_k"]
        master = self.tensors["master_z_k"].float()
        member_tokens = int(self.metadata["member_tokens"])
        aligned = min(int(self.metadata["master_tokens"]), member_tokens)
        rank = int(self.metadata["rank_k"])
        row_mapping = self.tensors.get("master_row_indices")
        if row_mapping is not None:
            rows = row_mapping.long()
            if rows.shape != (member_tokens,):
                raise ValueError("packed cohort master row mapping shape mismatch")
            pieces = []
            for head in range(self.heads):
                delta = self.tensors[f"delta_left_{head}"].float() @ \
                    self.tensors[f"delta_right_{head}"].float()
                if delta.shape != (member_tokens, rank):
                    raise ValueError("aligned delta-factor shape mismatch")
                reference = torch.zeros_like(delta)
                matched = rows >= 0
                reference[matched] = master[head, rows[matched]]
                pieces.append(reference + delta)
            return torch.stack(pieces).to(self.tensors["master_z_k"].dtype)
        pieces = []
        for head in range(self.heads):
            delta = self.tensors[f"delta_left_{head}"].float() @ \
                self.tensors[f"delta_right_{head}"].float()
            if delta.shape != (aligned, rank):
                raise ValueError("packed cohort delta-factor shape mismatch")
            pieces.append(master[head, :aligned] + delta)
        aligned_coefficients = torch.stack(pieces)
        tail = self.tensors["tail"]
        coefficients = torch.cat([aligned_coefficients, tail], dim=1)
        if coefficients.shape[1] != int(self.metadata["member_tokens"]):
            raise ValueError("packed cohort member token count mismatch")
        return coefficients.to(self.tensors["master_z_k"].dtype)

    def reconstruct_member(self) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self._member_coefficients()
        basis = self.tensors.get("member_key_basis", self.tensors["master_key_basis"])
        key = torch.bmm(coefficients.float(), basis.transpose(1, 2).float()).to(basis.dtype)
        rows = self.tensors.get("residual_rows", torch.empty(0, dtype=torch.int32)).long()
        residual = self.tensors.get("residual_values")
        if rows.numel() != int(self.metadata["residual_rows"]):
            raise ValueError("packed cohort residual index count mismatch")
        if rows.numel():
            key[:, rows] = key[:, rows] + residual
        value_basis = self.tensors["member_value_basis"]
        value = torch.bmm(self.tensors["member_z_v"].float(),
                          value_basis.transpose(1, 2).float()).to(value_basis.dtype)
        return key, value

    def stored_tensor_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.tensors.values())


class PackedCohortCompressor:
    def __init__(self, packed: PackedCohortLayer, *, layer_idx: int, num_kv_heads: int,
                 head_dim: int, member_bytes: int):
        self.packed = packed
        self.layer_idx = int(layer_idx)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.member_bytes = int(member_bytes)
        self.latent_store = None
        self.merged_correction = None
        self.value_basis = None
        self.quant_bits = None
        self.decode_z_k = None
        self.decode_z_v = None
        self.n_tokens = int(packed.metadata["member_tokens"])

    @property
    def key_basis(self):
        return self.packed.tensors["master_key_basis"]

    @property
    def value_basis_used(self):
        return self.packed.tensors["member_value_basis"]

    def update_decode(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        z_k = (k_new.float() @ self.key_basis.float()).to(k_new.dtype)
        z_v = (v_new.float() @ self.value_basis_used.float()).to(v_new.dtype)
        self.decode_z_k = z_k if self.decode_z_k is None else torch.cat(
            [self.decode_z_k, z_k], dim=1)
        self.decode_z_v = z_v if self.decode_z_v is None else torch.cat(
            [self.decode_z_v, z_v], dim=1)
        self.n_tokens += 1

    def reconstruct(self) -> tuple[torch.Tensor, torch.Tensor]:
        key, value = self.packed.reconstruct_member()
        if self.decode_z_k is not None:
            decode_key = torch.bmm(self.decode_z_k.float(),
                self.key_basis.transpose(1, 2).float()).to(self.key_basis.dtype)
            decode_value = torch.bmm(self.decode_z_v.float(),
                self.value_basis_used.transpose(1, 2).float()).to(self.value_basis_used.dtype)
            key = torch.cat([key, decode_key], dim=1)
            value = torch.cat([value, decode_value], dim=1)
        return key, value

    def num_bytes(self) -> int:
        decode_bytes = 0 if self.decode_z_k is None else (
            self.decode_z_k.numel() * self.decode_z_k.element_size()
            + self.decode_z_v.numel() * self.decode_z_v.element_size())
        return self.member_bytes + decode_bytes
