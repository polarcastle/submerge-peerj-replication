"""Opt-in native vLLM backing for independent latent K/V requests."""
from __future__ import annotations

import dataclasses
import json
import os
import weakref
from pathlib import Path

import torch

from .latent_backing import LatentBacking


def full_attention_layers_from_config(model) -> list[int]:
    payload = json.loads((Path(model) / "config.json").read_text())
    text_config = payload.get("text_config", payload)
    if "layer_types" not in text_config:
        layers = list(range(int(text_config["num_hidden_layers"])))
    else:
        layers = [index for index, kind in enumerate(text_config["layer_types"])
                  if kind == "full_attention"]
    if not layers:
        raise ValueError("model has no full-attention layers")
    return layers


def pooled_protocol_enabled() -> bool:
    return os.environ.get("SUBMERGE_LATENT_POOL") == "1"


def validate_pooled_protocol() -> None:
    packed_cohort = os.environ.get("SUBMERGE_PD_PACKED_COHORT") == "1"
    if os.environ.get("SUBMERGE_RELEASE_DENSE_REFERENCES") == "1" \
            and not pooled_protocol_enabled() and not packed_cohort:
        raise RuntimeError("dense-reference release requires latent pooling or packed cohort")
    if packed_cohort:
        if pooled_protocol_enabled() or os.environ.get("SUBMERGE_ACTIVE") != "1" \
                or os.environ.get("SUBMERGE_MULTI_INDEPENDENT") != "1" \
                or os.environ.get("SUBMERGE_COHORT_ENABLE") != "1" \
                or os.environ.get("SUBMERGE_VALIDATE_NATIVE") == "1":
            raise RuntimeError("packed cohort requires active multi-request cohort without native validation")
        return
    if not pooled_protocol_enabled():
        return
    if os.environ.get("SUBMERGE_ACTIVE") != "1" \
            or os.environ.get("SUBMERGE_MULTI_INDEPENDENT") != "1":
        raise RuntimeError("latent pooling requires active, explicitly independent multi-request mode")
    if os.environ.get("SUBMERGE_VALIDATE_NATIVE") == "1":
        raise RuntimeError("latent pooling forbids native paged-cache validation")
    if os.environ.get("SUBMERGE_COHORT_ENABLE") == "1":
        raise NotImplementedError("cohort transitions are not implemented for latent pooling")


def compressed_layer_config(config, rank_k: int, rank_v: int):
    from vllm.v1.kv_cache_interface import AttentionSpec

    if config is None:
        return None
    spec = config.spec
    if not isinstance(spec, AttentionSpec) or spec.tokens_per_state != 1 \
            or spec.head_size < rank_k or spec.head_size_v < rank_v \
            or config.manager_cls.__name__ != "FullAttentionManager":
        raise ValueError("only dense per-token attention specs support latent pooling")
    if spec.dtype is not torch.bfloat16:
        raise ValueError("invalid latent cache dtype")
    fields = {field.name: getattr(spec, field.name)
              for field in dataclasses.fields(spec)}
    fields.update({"head_size": rank_k, "head_size_v": rank_v,
                   "page_size_padded": None})
    latent_spec = AttentionSpec(**fields)
    if not latent_spec.has_layer_views or latent_spec.num_states != spec.num_states:
        raise ValueError("latent spec changed cache views or token coverage")
    return dataclasses.replace(config, spec=latent_spec)


def record_cache_view(attention, raw_cache, backing=None) -> None:
    output = os.environ.get("SUBMERGE_CACHE_VIEW_AUDIT")
    if not output:
        return
    spec = getattr(attention, "_submerge_latent_spec", None)
    record = {
        "layer_idx": attention._submerge_state_store.layer_idx,
        "pool_enabled": pooled_protocol_enabled(),
        "raw": {
            "shape": list(raw_cache.shape), "stride": list(raw_cache.stride()),
            "dtype": str(raw_cache.dtype), "bytes": raw_cache.numel() * raw_cache.element_size(),
            "logical_view_bytes": raw_cache.numel() * raw_cache.element_size(),
            "strided_span_bytes": (sum((size - 1) * abs(stride) for size, stride in
                                       zip(raw_cache.shape, raw_cache.stride())) + 1
                                  ) * raw_cache.element_size(),
            "block_stride_bytes": raw_cache.stride(0) * raw_cache.element_size()
                if raw_cache.ndim == 4 else None,
            "storage_offset": raw_cache.storage_offset(), "contiguous": raw_cache.is_contiguous(),
            "data_ptr": raw_cache.data_ptr(),
            "untyped_storage_bytes": raw_cache.untyped_storage().nbytes(),
            "untyped_storage_data_ptr": raw_cache.untyped_storage().data_ptr(),
        },
        "spec": None if spec is None else {
            "block_size": spec.block_size, "num_states": spec.num_states,
            "num_kv_heads": spec.num_kv_heads, "head_size": spec.head_size,
            "head_size_v": spec.head_size_v,
            "state_content_size_bytes": spec.state_content_size_bytes,
            "page_size_bytes": spec.page_size_bytes,
            "has_layer_views": spec.has_layer_views,
            "tokens_per_state": str(spec.tokens_per_state),
        },
        "backing": None if backing is None else {
            "num_blocks": backing.num_blocks,
            "logical_view_bytes": backing.logical_view_bytes,
            "strided_span_bytes": backing.strided_span_bytes,
            "k_shape": list(backing.k_cache.shape), "v_shape": list(backing.v_cache.shape),
            "k_stride": list(backing.k_cache.stride()), "v_stride": list(backing.v_cache.stride()),
        },
        "cuda": None if not torch.cuda.is_available() else {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
        },
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def record_hybrid_cache_view(layer_idx: int, raw_cache: torch.Tensor, states) -> None:
    output = os.environ.get("SUBMERGE_HYBRID_CACHE_AUDIT")
    if not output:
        return

    def tensor_record(tensor):
        span = (sum((size - 1) * abs(stride) for size, stride in
                    zip(tensor.shape, tensor.stride())) + 1) * tensor.element_size()
        return {
            "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype), "data_ptr": tensor.data_ptr(),
            "storage_offset": tensor.storage_offset(), "span_bytes": span,
            "logical_bytes": tensor.numel() * tensor.element_size(),
            "storage_bytes": tensor.untyped_storage().nbytes(),
        }

    record = {"layer_idx": layer_idx, "layer_kind": "linear_attention",
              "raw": tensor_record(raw_cache),
              "states": [tensor_record(state) for state in states]}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def record_cache_layout(config, groups) -> None:
    output = os.environ.get("SUBMERGE_HYBRID_CACHE_AUDIT")
    if not output:
        return
    groups = [item for subgroup in groups
              for item in (subgroup if isinstance(subgroup, list) else [subgroup])]
    record = {"event": "worker_kv_cache_layout", "config": repr(config),
              "attention_groups": [repr(group) for group in groups],
              "kernel_block_sizes": [group.kernel_block_size for group in groups]}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def bind_latent_backing(attention, raw_cache) -> LatentBacking:
    spec = getattr(attention, "_submerge_latent_spec", None)
    if spec is None:
        raise RuntimeError("latent cache config was not installed before binding")
    try:
        backing = LatentBacking(
            raw_cache, block_size=spec.block_size, num_heads=spec.num_kv_heads,
            rank_k=spec.head_size, rank_v=spec.head_size_v, dtype=spec.dtype)
    except ValueError as exc:
        raise ValueError(
            f"latent raw layout mismatch: shape={tuple(raw_cache.shape)}, "
            f"dtype={raw_cache.dtype}, nbytes={raw_cache.numel() * raw_cache.element_size()}, "
            f"page_bytes={spec.page_size_bytes}, block_size={spec.block_size}, "
            f"num_kv_heads={spec.num_kv_heads}, rank_k={spec.head_size}, "
            f"rank_v={spec.head_size_v}, states={spec.num_states}") from exc
    attention.kv_cache = raw_cache
    attention._submerge_latent_backing = backing
    attention._submerge_state_store.latent_backing = backing
    record_cache_view(attention, raw_cache, backing)
    return backing


_PHYSICAL_POOLS = weakref.WeakValueDictionary()


def _record_physical_pool(pool, event: str, requested_blocks=None) -> None:
    output = os.environ.get("SUBMERGE_PHYSICAL_CACHE_AUDIT")
    if not output:
        return
    _PHYSICAL_POOLS[id(pool)] = pool
    record = {
        "event": event,
        "pool_id": id(pool),
        "requested_blocks": requested_blocks,
        "capacity_blocks": pool.capacity_blocks,
        "num_committed_blocks": pool.num_committed_blocks,
        "physical_bytes": pool.physical_bytes,
        "virtual_capacity_bytes": pool.buffer.capacity_bytes,
        "virtual_size_bytes": pool.size,
        "num_physical_chunks": pool.buffer.num_physical_chunks,
        "num_segments": len(pool.segment_strides),
        "bytes_per_block": pool.bytes_per_block,
        "scope": "physically mapped bytes including granule rounding; not full-server or virtual-only bytes",
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def install_physical_cache_audit() -> None:
    if not os.environ.get("SUBMERGE_PHYSICAL_CACHE_AUDIT"):
        return
    from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache
    if getattr(ExtensibleKVCache, "_submerge_physical_audit_installed", False):
        return
    original_allocate = ExtensibleKVCache.allocate
    original_commit = ExtensibleKVCache.commit

    def allocate(pool, size):
        result = original_allocate(pool, size)
        _record_physical_pool(pool, "after_allocate")
        return result

    def commit(pool, num_blocks, defragment=False, shrink=False):
        result = original_commit(pool, num_blocks, defragment=defragment, shrink=shrink)
        _record_physical_pool(pool, "after_commit", requested_blocks=num_blocks)
        return result

    ExtensibleKVCache.allocate = allocate
    ExtensibleKVCache.commit = commit
    ExtensibleKVCache._submerge_original_allocate_for_physical_audit = original_allocate
    ExtensibleKVCache._submerge_original_commit_for_physical_audit = original_commit
    ExtensibleKVCache._submerge_physical_audit_installed = True
