"""vLLM pre-RoPE capture, per-request compression and explicit hybrid cache paths."""
from __future__ import annotations

import json
import os
import types
import weakref
from contextlib import contextmanager
from pathlib import Path

import torch

from ..serving.schema import token_ids_sha256
from .vllm_cohort import cohort_eta_for_layer, merge_registered_cohort
from .vllm_latent_cache import (bind_latent_backing, compressed_layer_config,
                                pooled_protocol_enabled, record_cache_view,
                                record_hybrid_cache_view, record_cache_layout,
                                validate_pooled_protocol)
from .vllm_request_registry import load_prompt_registry, parse_request_batch
from .vllm_request_state import RequestStateStore, request_state_bytes_breakdown


_INPUT_IDS_BY_MODEL = weakref.WeakKeyDictionary()
_INPUT_REQUEST_IDS_BY_MODEL = weakref.WeakKeyDictionary()


def _install_input_capture() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if os.environ.get("SUBMERGE_HYBRID_CACHE_AUDIT") \
            and not getattr(GPUModelRunner, "_submerge_layout_audit_installed", False):
        original_initialize = GPUModelRunner.initialize_kv_cache

        def capture_layout(runner, config, *args, **kwargs):
            result = original_initialize(runner, config, *args, **kwargs)
            record_cache_layout(config, runner.attn_groups)
            return result

        GPUModelRunner.initialize_kv_cache = capture_layout
        GPUModelRunner._submerge_layout_audit_installed = True
    if getattr(GPUModelRunner, "_submerge_input_capture_installed", False):
        return
    original = GPUModelRunner.prepare_inputs

    def capture_inputs(runner, *args, **kwargs):
        input_batch = original(runner, *args, **kwargs)
        if type(runner.model).__name__ in {"SubmergeQwen3_5ForCausalLM",
                                           "SubmergeQwen3_5ForConditionalGeneration",
                                           "SubmergeTransformersForCausalLM"}:
            _INPUT_IDS_BY_MODEL[runner.model] = input_batch.input_ids[:input_batch.num_tokens].detach().clone()
            _INPUT_REQUEST_IDS_BY_MODEL[runner.model] = [str(x) for x in input_batch.req_ids]
            _record_input_batch_debug(input_batch)
        return input_batch

    GPUModelRunner.prepare_inputs = capture_inputs
    GPUModelRunner._submerge_input_capture_installed = True
    GPUModelRunner._submerge_original_prepare_inputs = original


def _active_mode() -> bool:
    return os.environ.get("SUBMERGE_ACTIVE") == "1"


def _install_prefill_synchronization() -> None:
    if os.environ.get("SUBMERGE_SYNCHRONIZED_PREFILL") != "2":
        return
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    if getattr(Scheduler, "_submerge_prefill_barrier_installed", False):
        return
    armed = os.environ.get("SUBMERGE_SHADOW_ARMED_FILE")
    if not armed:
        raise RuntimeError("synchronized prefill requires the model-load armed-file protocol")
    original = Scheduler.schedule

    def synchronized_schedule(scheduler, *args, **kwargs):
        armed = os.environ.get("SUBMERGE_SHADOW_ARMED_FILE")
        if os.environ.get("SUBMERGE_SYNCHRONIZED_PREFILL") != "2" or not armed:
            return original(scheduler, *args, **kwargs)
        is_armed = Path(armed).is_file()
        satisfied = getattr(scheduler, "_submerge_prefill_barrier_satisfied", False)
        if os.environ.get("SUBMERGE_TRACE_PREFILL_SCHEDULE") == "1" and is_armed:
            _metadata_debug_write({
                "event": "prefill_barrier", "running": len(scheduler.running),
                "waiting": len(scheduler.waiting), "armed_file": armed,
                "barrier_satisfied": satisfied,
                "running_request_ids": [request.request_id for request in scheduler.running],
                "waiting_request_ids": [request.request_id for request in scheduler.waiting],
            })
        if not satisfied and not scheduler.running and len(scheduler.waiting) < 2 and is_armed:
            return SchedulerOutput.make_empty()
        if not satisfied and len(scheduler.waiting) >= 2:
            scheduler._submerge_prefill_barrier_satisfied = True
        return original(scheduler, *args, **kwargs)

    Scheduler.schedule = synchronized_schedule
    Scheduler._submerge_prefill_barrier_installed = True


def _requested_ranks() -> tuple[int, int]:
    rank_k = int(os.environ.get("SUBMERGE_RK", "96"))
    rank_v = int(os.environ.get("SUBMERGE_RV", "128"))
    if not 1 <= rank_k <= 256 or not 1 <= rank_v <= 256:
        raise ValueError("SUBMERGE_RK/SUBMERGE_RV must be in [1, 256]")
    return rank_k, rank_v


def _expand_gqa(attention, key, value):
    if attention.num_heads % attention.num_kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    repeats = attention.num_heads // attention.num_kv_heads
    return key.repeat_interleave(repeats, dim=1), value.repeat_interleave(repeats, dim=1)


class _CompressedAttention:
    def __init__(self, attention):
        self.attention = weakref.ref(attention)

    def __call__(self, query, key, value):
        attention = self.attention()
        rows = getattr(attention, "_submerge_current_rows", None)
        armed = os.environ.get("SUBMERGE_SHADOW_ARMED_FILE")
        if rows is not None and (len(rows) > 1 or os.environ.get("SUBMERGE_MULTI_INDEPENDENT") == "1") \
                and _active_mode() and (not armed or Path(armed).is_file()):
            return _compressed_attention_batch(attention, query, key, value, rows)
        return self._compressed_attention_single(query, key, value)

    def _compressed_attention_single(self, query, key, value):
        attention = self.attention()
        original = getattr(attention, "_submerge_original_attn_forward",
                           attention._submerge_original_attn)
        armed = os.environ.get("SUBMERGE_SHADOW_ARMED_FILE")
        if armed and not Path(armed).is_file():
            if pooled_protocol_enabled():
                return torch.zeros_like(query)
            return original(query, key, value)
        if not _active_mode():
            return original(query, key, value)
        compressor = getattr(attention, "_submerge_compressor", None)
        if compressor is None:
            if pooled_protocol_enabled():
                raise RuntimeError("latent pooling cannot fall back to native paged attention")
            return original(query, key, value)
        reconstructed_k, reconstructed_v = compressor.reconstruct()
        native_value = value
        k_flat = reconstructed_k.transpose(0, 1).flatten(1)
        query = query.reshape(query.shape[0], -1)
        positions = getattr(attention, "_submerge_rope_positions", None)
        if positions is None:
            positions = torch.arange(k_flat.shape[0], device=query.device)
        if positions.shape[-1] != k_flat.shape[0]:
            raise ValueError(f"cached rotary positions do not match tokens: "
                             f"positions={tuple(positions.shape)}, tokens={k_flat.shape[0]}")
        _, k_rope = attention._submerge_original_rotary(
            positions, torch.empty_like(k_flat), k_flat)
        k_rope = k_rope.reshape(k_rope.shape[0], attention.num_kv_heads,
                                attention.head_dim).transpose(0, 1).unsqueeze(0)
        output_tokens = query.shape[0]
        causal_mask = torch.ones(output_tokens, k_rope.shape[2], dtype=torch.bool,
                                 device=query.device).tril(
                                     diagonal=k_rope.shape[2] - output_tokens)
        flat_query = query
        query = query.reshape(output_tokens, attention.num_heads,
                              attention.head_dim).transpose(0, 1).unsqueeze(0)
        value = reconstructed_v.unsqueeze(0)
        k_rope, value = _expand_gqa(attention, k_rope, value)
        active = torch.nn.functional.scaled_dot_product_attention(
            query, k_rope, value, attn_mask=causal_mask)
        active = active.transpose(1, 2).reshape(output_tokens, -1)
        if os.environ.get("SUBMERGE_VALIDATE_NATIVE") == "1":
            original = getattr(attention, "_submerge_original_attn_forward",
                               attention._submerge_original_attn)
            reference = original(flat_query, key, native_value)
            reference_k = attention._submerge_reference_k
            reference_v = attention._submerge_reference_v
            dense_k_flat = reference_k.flatten(1).clone()
            _, dense_k_rope = attention._submerge_original_rotary(
                positions, torch.empty_like(dense_k_flat), dense_k_flat)
            dense_k_rope = dense_k_rope.reshape(
                dense_k_rope.shape[0], attention.num_kv_heads,
                attention.head_dim).transpose(0, 1).unsqueeze(0)
            dense = torch.nn.functional.scaled_dot_product_attention(
                query, *_expand_gqa(attention, dense_k_rope, reference_v.transpose(0, 1).unsqueeze(0)),
                attn_mask=causal_mask).transpose(1, 2).reshape(output_tokens, -1)
            if not hasattr(attention, "_submerge_shadow_record"):
                attention._submerge_shadow_record = {"layer_idx": int(attention.layer_idx)}
            attention._submerge_shadow_record["dense_path_relative_error"] = (
                (dense - reference).float().norm()
                / reference.float().norm().clamp_min(1e-12)).item()
            attention._submerge_shadow_record["active_relative_error"] = (
                (active - reference).float().norm()
                / reference.float().norm().clamp_min(1e-12)).item()
            current_key = key.reshape(-1, attention.num_kv_heads, attention.head_dim)
            current_value = native_value.reshape(-1, attention.num_kv_heads, attention.head_dim)
            rope_key = dense_k_rope[0].transpose(0, 1)[-current_key.shape[0]:]
            reference_value = reference_v[-current_value.shape[0]:]
            validation = {
                "decode_step": int(getattr(attention, "_submerge_decode_steps", 0)),
                "query_tokens": output_tokens,
                "cached_tokens": int(reference_k.shape[0]),
                "rope_key_relative_error": ((rope_key - current_key).float().norm()
                    / current_key.float().norm().clamp_min(1e-12)).item(),
                "native_value_relative_error": ((reference_value - current_value).float().norm()
                    / current_value.float().norm().clamp_min(1e-12)).item(),
                "native_output_norm": reference.float().norm().item(),
                "dense_output_norm": dense.float().norm().item(),
                "dense_path_absolute_error": (dense - reference).float().norm().item(),
                "active_absolute_error": (active - reference).float().norm().item(),
                "dense_path_relative_error": attention._submerge_shadow_record[
                    "dense_path_relative_error"],
                "active_relative_error": attention._submerge_shadow_record["active_relative_error"],
                "query_shape": list(flat_query.shape),
                "key_shape": list(key.shape),
                "value_shape": list(native_value.shape),
                "query_dtype": str(flat_query.dtype),
                "key_dtype": str(key.dtype),
                "value_dtype": str(native_value.dtype),
                "native_attention_type": type(attention._submerge_original_attn).__name__,
            }
            history = getattr(attention, "_submerge_validation_history", [])
            history.append(validation)
            attention._submerge_validation_history = history
            attention._submerge_shadow_record["validation_history"] = history
            debug_dir = os.environ.get("SUBMERGE_DEBUG_DIR")
            debug_layers = {int(value) for value in
                            os.environ.get("SUBMERGE_DEBUG_LAYERS", "3").split(",")}
            if debug_dir and int(attention.layer_idx) in debug_layers:
                debug_path = Path(debug_dir)
                debug_path.mkdir(parents=True, exist_ok=True)
                metadata = getattr(attention._submerge_original_attn, "kv_cache", None)
                tensors = {
                    "query": flat_query, "key": key, "value": native_value,
                    "reference_k": reference_k, "reference_v": reference_v,
                    "dense_k_rope": dense_k_rope, "dense": dense,
                    "reference": reference, "active": active,
                    "positions": positions,
                }
                torch.save({name: tensor.detach().cpu() for name, tensor in tensors.items()},
                           debug_path / f"layer_{attention.layer_idx}_step_"
                                        f"{getattr(attention, '_submerge_decode_steps', 0)}.pt")
                (debug_path / f"layer_{attention.layer_idx}_step_"
                              f"{getattr(attention, '_submerge_decode_steps', 0)}.json").write_text(
                    json.dumps({"validation": validation,
                                "native_attention_attributes": {
                                    name: str(getattr(attention._submerge_original_attn, name, None))
                                    for name in ("scale", "num_heads", "num_kv_heads", "head_dim",
                                                 "kv_cache_dtype", "backend", "impl")
                                }, "kv_cache_shape": [list(tensor.shape) if tensor is not None else None
                                    for tensor in metadata] if isinstance(metadata, (list, tuple)) else None},
                               ensure_ascii=False, indent=2) + "\n")
            _write_shadow_record(attention)
        return active


class _AttentionView(types.SimpleNamespace):
    pass


def _state_attention_view(attention, state, rows, reference=None):
    if reference is None:
        original = attention._submerge_original_attn
        original_forward = attention._submerge_original_attn_forward
    else:
        original = types.SimpleNamespace(forward=lambda query, key, value: reference)
        original_forward = original.forward
    return _AttentionView(
        layer_idx=attention.layer_idx,
        num_heads=attention.num_heads,
        num_kv_heads=attention.num_kv_heads,
        head_dim=attention.head_dim,
        _submerge_original_rotary=attention._submerge_original_rotary,
        _submerge_dense_rotary=getattr(attention, "_submerge_dense_rotary", None),
        _submerge_original_attn=original,
        _submerge_original_attn_forward=original_forward,
        _submerge_compressor=state.compressor,
        _submerge_reference_k=state.reference_k,
        _submerge_reference_v=state.reference_v,
        _submerge_rope_positions=state.rope_positions,
        _submerge_decode_steps=state.decode_steps,
        _submerge_shadow_record=state.shadow_record,
        _submerge_validation_history=state.validation_history,
        _submerge_request_identity=state.identity,
        _submerge_reference_retained=state.reference_retained,
        _submerge_role=state.role,
        _submerge_current_rows=rows,
    )
    view._submerge_shadow_record["batch_size"] = len(rows)
    return view


@contextmanager
def _suspend_native_validation():
    previous = os.environ.get("SUBMERGE_VALIDATE_NATIVE")
    os.environ["SUBMERGE_VALIDATE_NATIVE"] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SUBMERGE_VALIDATE_NATIVE", None)
        else:
            os.environ["SUBMERGE_VALIDATE_NATIVE"] = previous


def _compressed_attention_batch(attention, query, key, value, rows):
    if os.environ.get("SUBMERGE_MULTI_INDEPENDENT") != "1" \
            and os.environ.get("SUBMERGE_PREFIX_FIRST") != "1":
        raise NotImplementedError("multi-request support is limited to explicitly independent SVD")
    store = attention._submerge_state_store
    native_mask = [_native_prefix_reason(attention, row, key.shape[0]) is not None for row in rows]
    states = [None if native else store.get(row.block_id, request_key=row.request_key)
              for row, native in zip(rows, native_mask)]
    if any(state.compressor is None for state in states if state is not None):
        raise RuntimeError("a request is missing its independent compressed state")
    original = getattr(attention, "_submerge_original_attn_forward",
                       attention._submerge_original_attn)
    native_output = original(query, key, value) \
        if any(native_mask) or os.environ.get("SUBMERGE_VALIDATE_NATIVE") == "1" else None
    outputs = []
    with _suspend_native_validation():
        for row, state, native in zip(rows, states, native_mask):
            if native:
                outputs.append(native_output[row.start:row.end])
                continue
            view = _state_attention_view(attention, state, rows)
            outputs.append(_CompressedAttention(view)._compressed_attention_single(
                query[row.start:row.end], key[row.start:row.end], value[row.start:row.end]))
    if native_output is not None:
        attention._submerge_native_batch_calls = getattr(attention, "_submerge_native_batch_calls", 0) + 1
    if os.environ.get("SUBMERGE_VALIDATE_NATIVE") != "1":
        return torch.cat(outputs, dim=0)
    for row, state, native in zip(rows, states, native_mask):
        if native:
            continue
        view = _state_attention_view(
            attention, state, rows, reference=native_output[row.start:row.end])
        _CompressedAttention(view)._compressed_attention_single(
            query[row.start:row.end], key[row.start:row.end], value[row.start:row.end])
        view._submerge_shadow_record["native_batch_calls"] = attention._submerge_native_batch_calls
        _write_shadow_record(view)
    return torch.cat(outputs, dim=0)


class _PreRopeCapture(torch.nn.Module):
    def __init__(self, rotary, owner):
        super().__init__()
        self.rotary = rotary
        object.__setattr__(self, "owner", weakref.ref(owner))

    def forward(self, positions, q, k):
        self.owner()._submerge_pending_key = k.detach().clone()
        self.owner()._submerge_pending_positions = positions.detach().clone()
        return self.rotary(positions, q, k)

    def __getattr__(self, name):
        if name in {"rotary", "owner"}:
            return torch.nn.Module.__getattr__(self, name)
        return getattr(self.rotary, name)


def _capture_projection(attention, qkv, positions):
    q, k, v, gate = attention._submerge_original_project(qkv, positions)
    key = getattr(attention, "_submerge_pending_key", None)
    positions = getattr(attention, "_submerge_pending_positions", None)
    if key is not None:
        _record_shadow(attention, key, v, positions=positions)
        attention._submerge_pending_key = None
        attention._submerge_pending_positions = None
    return q, k, v, gate


def _metadata_output() -> str | None:
    output = os.environ.get("SUBMERGE_METADATA_OUT")
    if output:
        return output
    if os.environ.get("SUBMERGE_DEBUG_LAYERS") and os.environ.get("SUBMERGE_SHADOW_OUT"):
        return str(Path(os.environ["SUBMERGE_SHADOW_OUT"]).parent / "metadata.jsonl")
    return None


def _metadata_debug_write(record: dict) -> None:
    output = _metadata_output()
    if not output:
        return
    path = Path(output)
    if not path.suffix:
        path = path / "metadata.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _record_input_batch_debug(input_batch) -> None:
    _metadata_debug_write({
        "event": "prepare_inputs",
        "request_ids": list(input_batch.req_ids),
        "num_tokens": int(input_batch.num_tokens),
        "input_ids_shape": list(input_batch.input_ids.shape),
        "query_start_loc": input_batch.query_start_loc.detach().cpu().tolist(),
    })


def _metadata_list(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return list(value)


def _record_metadata_probe(attention, metadata, is_prefill: bool) -> None:
    output = _metadata_output()
    layer_idx = int(attention.layer_idx)
    layers = {int(value) for value in os.environ.get("SUBMERGE_DEBUG_LAYERS", "3").split(",")}
    if not output or layer_idx not in layers:
        return
    block_table = getattr(metadata, "block_table", None)
    block_head = None
    if isinstance(block_table, torch.Tensor) and block_table.ndim == 2:
        block_head = block_table.detach().cpu().tolist()
    slot_mapping = getattr(metadata, "slot_mapping", None)
    if isinstance(slot_mapping, torch.Tensor):
        slot_mapping = slot_mapping.detach().cpu().flatten()[:8].tolist()
    layer_name = getattr(attention._submerge_original_attn, "layer_name", None)
    record = {
        "layer_idx": layer_idx,
        "layer_name": layer_name,
        "is_prefill": is_prefill,
        "sequence_lengths": _metadata_list(getattr(metadata, "seq_lens", None)),
        "query_start_loc": _metadata_list(getattr(metadata, "query_start_loc", None)),
        "block_table_shape": list(block_table.shape) if isinstance(block_table, torch.Tensor) else None,
        "block_table_head": block_head,
        "slot_mapping_head": slot_mapping,
    }
    path = Path(output)
    if not path.suffix:
        path = path / "metadata.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _debug_pool_state(attention, state) -> None:
    debug_steps = os.environ.get("SUBMERGE_DEBUG_POOL_STEPS",
                                 os.environ.get("SUBMERGE_DEBUG_POOL_STEP", "127"))
    debug_layers = {int(value) for value in os.environ.get("SUBMERGE_DEBUG_POOL_LAYERS", "3").split(",")}
    debug_blocks = {int(value) for value in os.environ.get("SUBMERGE_DEBUG_POOL_BLOCKS", "").split(",") if value}
    if os.environ.get("SUBMERGE_DEBUG_POOL_TENSORS") != "1" \
            or int(attention.layer_idx) not in debug_layers \
            or (debug_blocks and state.identity.block_id not in debug_blocks) \
            or state.decode_steps not in {int(value) for value in debug_steps.split(",")}:
        return
    compressor = state.compressor
    store = compressor.latent_store
    latent_k, latent_v = store.reconstruct() if store is not None else (compressor.Z_K, compressor.Z_V)
    directory = Path(os.environ.get("SUBMERGE_DEBUG_DIR") or
                     Path(os.environ["SUBMERGE_SHADOW_OUT"]).parent / "debug")
    directory.mkdir(parents=True, exist_ok=True)
    identity = state.identity
    observed_prefill = attention._submerge_state_store.prefill_count
    suffix = f"_step_{state.decode_steps}_observed_prefill_{observed_prefill}" \
        if os.environ.get("SUBMERGE_DEBUG_POOL_INCLUDE_PREFILL_COUNT") == "1" else ""
    path = directory / f"layer_{attention.layer_idx}_block_{identity.block_id}_generation_{identity.generation}{suffix}.pt"
    owner = attention._submerge_original_attn
    bound = getattr(attention, "_submerge_latent_backing", None) \
        or getattr(owner, "_submerge_latent_backing", None)
    torch.save({
        "layer_idx": attention.layer_idx,
        "block_id": identity.block_id,
        "generation": identity.generation,
        "observed_prefill_count": observed_prefill,
        "backing_k_ptr": None if store is None else store.backing.k_cache.data_ptr(),
        "backing_v_ptr": None if store is None else store.backing.v_cache.data_ptr(),
        "bound_k_ptr": None if bound is None else bound.k_cache.data_ptr(),
        "block_ids": None if store is None else store.block_ids,
        "n_tokens": compressor.n_tokens,
        "key_basis": compressor.key_basis.detach().cpu(),
        "value_basis": compressor.value_basis_used.detach().cpu(),
        "latent_k": latent_k.detach().cpu(),
        "latent_v": latent_v.detach().cpu(),
        "reference_k": None if state.reference_k is None else state.reference_k.detach().cpu(),
        "reference_v": None if state.reference_v is None else state.reference_v.detach().cpu(),
    }, path)


def _audit_gdn_cache_bind(attention, raw_cache) -> None:
    attention._submerge_original_bind_for_hybrid_audit(raw_cache)
    record_hybrid_cache_view(attention.layer_idx, raw_cache, attention.kv_cache)


def _audit_gdn_forward(attention, *args, **kwargs):
    if attention.layer_idx == int(os.environ.get("SUBMERGE_DEBUG_GDN_LAYER", "0")):
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            metadata = metadata.get(attention._submerge_layer_name)
        if metadata is not None and getattr(metadata, "num_prefills", 0):
            _metadata_debug_write({
                "event": "gdn_state_indices", "layer_idx": attention.layer_idx,
                "num_prefills": metadata.num_prefills,
                "num_decodes": metadata.num_decodes,
                "non_spec_state_indices": _metadata_list(
                    getattr(metadata, "non_spec_state_indices_tensor", None)),
                "prefill_state_indices": _metadata_list(
                    getattr(metadata, "prefill_state_indices", None)),
                "spec_state_indices": _metadata_list(
                    getattr(metadata, "spec_state_indices_tensor", None)),
                "prefill_query_start_loc": _metadata_list(
                    getattr(metadata, "prefill_query_start_loc", None)),
            })
    return attention._submerge_original_forward_for_hybrid_audit(*args, **kwargs)



def _native_prefix_reason(attention, row, token_count: int) -> str | None:
    if os.environ.get("SUBMERGE_PREFIX_FIRST") != "1":
        return None
    store = attention._submerge_state_store
    registration = None
    if row.is_prefill and not row.cached_prefix:
        token_ids = _request_token_ids(attention, row, token_count)
        registration = store.tracker.registry.lookup(token_ids) if token_ids is not None else None
    if row.cached_prefix:
        reason = "prefix_cache_hit"
    elif registration is not None and registration.merge_policy == "prefix_only":
        reason = "prefix_only_prefill"
    elif row.request_key in store.native_prefix_request_ids:
        reason = "prefix_only_decode"
    elif row.request_key is None and row.block_id in store.native_prefix_blocks:
        reason = "prefix_only_decode"
    else:
        reason = None
    _metadata_debug_write({"event": "native_prefix_decision", "layer_idx": int(attention.layer_idx),
                           "block_id": row.block_id, "request_key": row.request_key,
                           "is_prefill": row.is_prefill,
                           "cached_prefix": row.cached_prefix, "reason": reason,
                           "merge_policy": registration.merge_policy if registration is not None else None,
                           "native_prefix_blocks": sorted(store.native_prefix_blocks),
                           "native_prefix_request_ids": sorted(store.native_prefix_request_ids)})
    return reason


def _record_native_prefix_event(attention, row, reason: str, token_count: int) -> None:
    if reason == "prefix_only_decode" or not row.is_prefill and not row.cached_prefix:
        return
    output = os.environ.get("SUBMERGE_SHADOW_OUT")
    if not output:
        return
    store = attention._submerge_state_store
    store.native_prefix_blocks.add(row.block_id)
    if row.request_key is not None:
        store.native_prefix_request_ids.add(row.request_key)
    registration = None
    if row.is_prefill:
        token_ids = _request_token_ids(attention, row, token_count)
        registration = store.tracker.registry.lookup(token_ids) if token_ids is not None else None
    request_id = row.request_key if row.request_key is not None else (
        registration.envelope.request_id if registration is not None else None)
    event = {"layer_idx": int(attention.layer_idx), "block_id": row.block_id,
             "reason": reason, "request_id": request_id,
             "cohort_id": registration.cohort_id if registration is not None else None,
             "sequence_tokens": row.sequence_tokens, "query_tokens": row.query_tokens,
             "reused_prefix_tokens": max(0, row.sequence_tokens - row.query_tokens)}
    path = Path(output) / "prefix_events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def _record_shadow_batch(attention, metadata, rows, key, value, positions) -> None:
    if os.environ.get("SUBMERGE_MULTI_INDEPENDENT") != "1":
        raise NotImplementedError("SubMerge shadow is explicitly single-request; cohort metadata is not implemented")
    if positions is None:
        positions = torch.arange(key.shape[0], device=key.device)
    if positions.shape[-1] != key.shape[0]:
        raise ValueError("native rotary positions do not match captured tokens")
    active_block_ids = [row.block_id for row in rows
                        if _native_prefix_reason(attention, row, key.shape[0]) is None]
    if len(set(active_block_ids)) != len(active_block_ids):
        raise ValueError("SubMerge request-state identity is shared by concurrent requests")
    for row in rows:
        _record_metadata_probe(attention, metadata, row.is_prefill)
    attention._submerge_current_rows = rows
    store = attention._submerge_state_store
    if os.environ.get("SUBMERGE_PRUNE_FINISHED") == "1":
        retired = store.prune_finished(
            int(os.environ["SUBMERGE_MAX_TOKENS"]),
            retain_masters=os.environ.get("SUBMERGE_RETAIN_MASTER") == "1")
        if retired:
            _metadata_debug_write({"event": "retire_finished", "block_ids": retired,
                                   "layer_idx": int(attention.layer_idx)})
    states = []
    for row in rows:
        native_prefix = _native_prefix_reason(attention, row, key.shape[0])
        if native_prefix is not None:
            _record_native_prefix_event(attention, row, native_prefix, key.shape[0])
            continue
        token_ids = _request_token_ids(attention, row, key.shape[0])
        request_k = key[row.start:row.end]
        request_value = value[row.start:row.end]
        request_positions = positions[..., row.start:row.end]
        if row.is_prefill:
            if (len(rows) == 1
                    and os.environ.get("SUBMERGE_SYNCHRONIZED_PREFILL") == "1"
                    and os.environ.get("SUBMERGE_COHORT_ENABLE") != "1"):
                for active in list(store.active_states()):
                    store.retire(active.identity.block_id)
            state = store.begin_prefill(row.block_id, token_ids, request_k,
                                        request_value, request_positions,
                                        block_ids=row.block_ids, request_key=row.request_key)
        else:
            state = store.append_decode(row.block_id, request_k, request_value,
                                        request_positions, block_ids=row.block_ids,
                                        request_key=row.request_key)
        previous_max_batch = state.shadow_record.get("batch_size_max", 0)
        reconstructed_k, reconstructed_v = state.compressor.reconstruct()
        reconstructed_k = reconstructed_k.transpose(0, 1)
        reconstructed_v = reconstructed_v.transpose(0, 1)
        if state.reference_retained:
            key_error = ((reconstructed_k - state.reference_k).float().norm()
                         / state.reference_k.float().norm().clamp_min(1e-12)).item()
            value_error = ((reconstructed_v - state.reference_v).float().norm()
                           / state.reference_v.float().norm().clamp_min(1e-12)).item()
            dense_reference_bytes = int((state.reference_k.numel() + state.reference_v.numel())
                                        * state.reference_k.element_size())
        else:
            key_error = None
            value_error = None
            dense_reference_bytes = 0
        state.shadow_record = {
            "layer_idx": int(attention.layer_idx),
            "block_id": state.identity.block_id,
            "physical_block_id": row.block_id,
            "vllm_request_id": row.request_key,
            "generation": state.identity.generation,
            "prefill_count": store.prefill_count,
            "prefill_index": state.prefill_index,
            "remote_state_imported": state.prefill_index == 0,
            "remote_import_count": store.remote_import_count,
            "cohort_eligible": state.cohort_eligible,
            "tokens": state.compressor.n_tokens,
            "decode_steps": state.decode_steps,
            "content_hash": state.identity.content_hash,
            "compatibility_key": state.identity.compatibility_key,
            "registered": state.identity.registration is not None,
            "tenant_id": state.identity.registration.envelope.tenant_id
                if state.identity.registration is not None else None,
            "system_scope_id": state.identity.registration.envelope.system_scope_id
                if state.identity.registration is not None else None,
            "cohort_id": state.identity.registration.cohort_id
                if state.identity.registration is not None else None,
            "master_request_id": state.identity.registration.master_request_id
                if state.identity.registration is not None else None,
            "batch_size": len(rows),
            "batch_size_max": max(previous_max_batch, len(rows)),
            "role": state.role,
            "key_relative_error": key_error,
            "value_relative_error": value_error,
            "compressed_bytes": int(state.compressor.num_bytes()),
            "dense_reference_bytes": dense_reference_bytes,
            "rank_k": int(state.compressor.key_basis.shape[-1]),
            "rank_v": int(state.compressor.value_basis_used.shape[-1]),
        }
        states.append(state)
    if os.environ.get("SUBMERGE_COHORT_ENABLE") == "1":
        attention._submerge_cohort_report = merge_registered_cohort(
            store, tau=float(os.environ.get("SUBMERGE_COHORT_TAU", "0.90")),
            eta=cohort_eta_for_layer(int(attention.layer_idx),
                float(os.environ.get("SUBMERGE_COHORT_ETA", "0.15"))))
    for state in store.active_states():
        state.shadow_record["prefill_count"] = store.prefill_count
        state.shadow_record["role"] = state.role
        state.shadow_record["compressed_bytes"] = state.logical_bytes
        state.shadow_record["bytes_breakdown"] = request_state_bytes_breakdown(state)
        state.shadow_record["merge"] = state.merge_report
        state.shadow_record["merge_policy"] = state.identity.registration.merge_policy \
            if state.identity.registration is not None else None
        state.shadow_record["plan_sha256"] = state.identity.registration.plan_sha256 \
            if state.identity.registration is not None else None
        if os.environ.get("SUBMERGE_CACHE_VIEW_AUDIT") and torch.cuda.is_available():
            state.shadow_record["cuda_allocated_bytes"] = torch.cuda.memory_allocated()
            state.shadow_record["cuda_reserved_bytes"] = torch.cuda.memory_reserved()
        if state in states or any(row.is_prefill for row in rows) \
                or os.environ.get("SUBMERGE_COHORT_ENABLE") == "1":
            _write_shadow_record(attention, state)
    cohort_export = os.environ.get("SUBMERGE_PD_COHORT_EXPORT_DIR")
    if cohort_export:
        states = [state for state in store.active_states()
                  if state.identity.registration is not None]
        masters = [state for state in states if state.identity.registration.envelope.request_id
                   == state.identity.registration.master_request_id]
        members = [state for state in states if state.identity.registration.envelope.request_id
                   != state.identity.registration.master_request_id]
        if len(masters) == 1 and len(members) == 1 and members[0].merge_report is not None:
            from .pd_cohort_state import write_producer_cohort_layer
            write_producer_cohort_layer(cohort_export, masters[0], members[0],
                                        layer_idx=int(attention.layer_idx))
    attention._submerge_prefill_count = store.prefill_count
    if os.environ.get("SUBMERGE_DEBUG_POOL_TENSORS") == "1":
        for state in store.active_states():
            _debug_pool_state(attention, state)
    attention._submerge_shadow_record = {
        "layer_idx": int(attention.layer_idx),
        "requests": [state.shadow_record for state in states],
    }


def _record_shadow(attention, key: torch.Tensor, value: torch.Tensor,
                   positions: torch.Tensor | None = None) -> None:
    armed = os.environ.get("SUBMERGE_SHADOW_ARMED_FILE")
    if armed and not Path(armed).is_file():
        return
    if key.ndim == 2 and value.ndim == 2:
        key = key.reshape(key.shape[0], attention.num_kv_heads, attention.head_dim)
        value = value.reshape(value.shape[0], attention.num_kv_heads, attention.head_dim)
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("shadow capture expects flattened [tokens, heads, head_dim] tensors; "
                         f"key_shape={tuple(key.shape)}, value_shape={tuple(value.shape)}, "
                         f"key_type={type(key).__name__}, value_type={type(value).__name__}")
    try:
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata
    except (ImportError, AttributeError, RuntimeError):
        metadata = None
    if metadata is None:
        if _active_mode():
            raise RuntimeError("active compressed attention requires vLLM attention metadata")
        return
    if isinstance(metadata, list):
        raise NotImplementedError("SubMerge does not support DBO attention metadata")
    if isinstance(metadata, dict):
        layer_name = getattr(attention._submerge_original_attn, "layer_name", None)
        if layer_name not in metadata:
            raise RuntimeError(f"missing attention metadata for layer {layer_name}")
        metadata = metadata[layer_name]
    sequence_lengths = getattr(metadata, "seq_lens", None)
    if sequence_lengths is None:
        raise RuntimeError("captured attention metadata is missing sequence lengths")
    owner = getattr(attention, "_submerge_model_owner", None)
    model = owner() if owner is not None else None
    request_ids = _INPUT_REQUEST_IDS_BY_MODEL.get(model) if model is not None else None
    if request_ids is None and model is not None:
        top_level_ref = getattr(model, "_submerge_top_level_model", None)
        top_level = top_level_ref() if top_level_ref is not None else None
        request_ids = _INPUT_REQUEST_IDS_BY_MODEL.get(top_level) if top_level is not None else None
    rows = parse_request_batch(metadata, key.shape[0],
                               allow_cached_prefix=os.environ.get("SUBMERGE_PREFIX_FIRST") == "1",
                               request_ids=request_ids)
    if len(rows) > 1 or os.environ.get("SUBMERGE_MULTI_INDEPENDENT") == "1" \
            or any(row.cached_prefix for row in rows):
        _record_shadow_batch(attention, metadata, rows, key, value, positions)
        return
    is_prefill = rows[0].is_prefill
    layer_idx = int(attention.layer_idx)
    _record_metadata_probe(attention, metadata, is_prefill)
    if positions is None:
        positions = torch.arange(key.shape[0], device=key.device)
    if positions.shape[-1] != key.shape[0]:
        raise ValueError(f"native rotary positions do not match captured tokens: "
                         f"positions={tuple(positions.shape)}, key_shape={tuple(key.shape)}")
    row = rows[0]
    token_ids = _request_token_ids(attention, row, key.shape[0])
    key = key[row.start:row.end]
    value = value[row.start:row.end]
    positions = positions[..., row.start:row.end]
    store = attention._submerge_state_store
    if is_prefill:
        state = store.begin_prefill(row.block_id, token_ids, key, value, positions)
        attention._submerge_validation_history = []
    else:
        state = store.append_decode(row.block_id, key, value, positions)
    attention._submerge_current_rows = rows
    attention._submerge_compressor = state.compressor
    attention._submerge_rope_positions = state.rope_positions
    attention._submerge_reference_k = state.reference_k
    attention._submerge_reference_v = state.reference_v
    attention._submerge_decode_steps = state.decode_steps
    attention._submerge_prefill_count = store.prefill_count
    attention._submerge_request_identity = state.identity
    attention._submerge_reference_retained = state.reference_retained
    state.validation_history = attention._submerge_validation_history
    compressor = state.compressor
    reconstructed_k, reconstructed_v = compressor.reconstruct()
    reconstructed_k = reconstructed_k.transpose(0, 1)
    reconstructed_v = reconstructed_v.transpose(0, 1)
    reference_k = attention._submerge_reference_k
    reference_v = attention._submerge_reference_v
    key_error = ((reconstructed_k - reference_k).float().norm()
                 / reference_k.float().norm().clamp_min(1e-12)).item()
    value_error = ((reconstructed_v - reference_v).float().norm()
                   / reference_v.float().norm().clamp_min(1e-12)).item()
    attention._submerge_shadow_record = {
        "layer_idx": layer_idx,
        "tokens": compressor.n_tokens,
        "decode_steps": attention._submerge_decode_steps,
        "prefill_count": attention._submerge_prefill_count,
        "block_id": row.block_id,
        "generation": state.identity.generation,
        "content_hash": state.identity.content_hash,
        "compatibility_key": state.identity.compatibility_key,
        "registered": state.identity.registration is not None,
        "key_relative_error": key_error,
        "value_relative_error": value_error,
        "compressed_bytes": int(compressor.num_bytes()),
        "dense_reference_bytes": int((reference_k.numel() + reference_v.numel())
                                     * reference_k.element_size()),
        "rank_k": int(compressor.key_basis.shape[-1]),
        "rank_v": int(compressor.value_basis_used.shape[-1]),
    }
    state.shadow_record = attention._submerge_shadow_record
    _write_shadow_record(attention)


def _write_shadow_record(attention, state=None) -> None:
    output = os.environ.get("SUBMERGE_SHADOW_OUT")
    if not output:
        return
    identity = state.identity if state is not None else getattr(
        attention, "_submerge_request_identity", None)
    rows = getattr(attention, "_submerge_current_rows", [])
    path = Path(output)
    if not path.suffix:
        path = path / f"layer_{attention.layer_idx}.json"
    if identity is not None and (len(rows) > 1 or os.environ.get("SUBMERGE_MULTI_INDEPENDENT") == "1"):
        path = path.parent / f"block_{identity.block_id}_generation_{identity.generation}" / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    reference_retained = state.reference_retained if state is not None else getattr(
        attention, "_submerge_reference_retained", True)
    payload = {
        "status": "shadow_capture_recorded",
        "shadow_only": True,
        "armed_after_model_load": True,
        "latent_backing_bound": state.compressor.latent_store is not None if state is not None
            else getattr(attention, "_submerge_latent_backing", None) is not None,
        "production_compression_enabled": _active_mode(),
        "native_paged_attention_bypassed": _active_mode(),
        "attention_uses_compressed_reconstruction": _active_mode(),
        "active_merge_enabled": (state.role != "independent_svd") if state is not None
            else getattr(attention, "_submerge_role", "independent_svd") != "independent_svd",
        "multi_request_independent": os.environ.get("SUBMERGE_MULTI_INDEPENDENT") == "1",
        "reference_storage_not_freed": reference_retained,
        "production_performance_claim_allowed": False,
        "request": None if identity is None else {
            "block_id": identity.block_id,
            "generation": identity.generation,
            "content_hash": identity.content_hash,
            "compatibility_key": identity.compatibility_key,
            "registered": identity.registration is not None,
        },
        "layer": state.shadow_record if state is not None else attention._submerge_shadow_record,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)
    export_dir = os.environ.get("SUBMERGE_PD_EXPORT_DIR")
    if export_dir and state is not None and state.decode_steps == 0:
        from .pd_compressed_state import write_producer_layer
        write_producer_layer(export_dir, int(attention.layer_idx),
                             state.prompt_token_ids, state.compressor)
    latent_audit_dir = os.environ.get("SUBMERGE_PD_LATENT_AUDIT_DIR")
    if latent_audit_dir and state is not None and state.compressor.latent_store is not None \
            and (state.decode_steps == 0
                 or (state.prefill_index == 0 and state.decode_steps == 1)):
        from .pd_compressed_state import write_latent_layer
        write_latent_layer(latent_audit_dir, int(attention.layer_idx),
                           state.prompt_token_ids, state.compressor)


def _capture_input_forward(model, input_ids=None, *args, **kwargs):
    if input_ids is not None:
        model._submerge_current_input_ids = input_ids.detach()
    return model._submerge_original_model_forward(input_ids, *args, **kwargs)


def _request_token_ids(attention, row, token_count: int) -> list[int] | None:
    owner = getattr(attention, "_submerge_model_owner", None)
    model = owner() if owner is not None else None
    input_ids = getattr(model, "_submerge_current_input_ids", None)
    if input_ids is None and model is not None:
        input_ids = _INPUT_IDS_BY_MODEL.get(model)
    if input_ids is None and model is not None:
        top_level_ref = getattr(model, "_submerge_top_level_model", None)
        top_level = top_level_ref() if top_level_ref is not None else None
        input_ids = _INPUT_IDS_BY_MODEL.get(top_level) if top_level is not None else None
    if input_ids is None:
        _metadata_debug_write({"event": "lookup", "block_id": row.block_id,
                               "input_ids_present": False, "registered": False})
        return None
    flattened = input_ids.reshape(-1)
    if flattened.numel() not in (token_count, token_count + 1):
        raise ValueError(f"input IDs do not match captured tokens: "
                         f"input_ids={flattened.numel()}, tokens={token_count}")
    token_ids = flattened[row.start:row.end].detach().cpu().tolist()
    store = getattr(attention, "_submerge_state_store", None)
    registration = store.tracker.registry.lookup(token_ids) if store is not None else None
    _metadata_debug_write({"event": "lookup", "block_id": row.block_id,
                           "input_ids_present": True, "registered": registration is not None,
                           "content_hash": token_ids_sha256(token_ids),
                           "token_count": len(token_ids),
                           "token_ids_head": token_ids[:8], "token_ids_tail": token_ids[-8:]})
    return token_ids


def _latent_cache_config(attention, vllm_config):
    config = attention._submerge_original_get_kv_cache_config(vllm_config)
    config = compressed_layer_config(config, attention._submerge_state_store.rK,
                                     attention._submerge_state_store.rV)
    if config is not None:
        attention._submerge_latent_spec = config.spec
    return config


def _latent_cache_bind(attention, raw_cache) -> None:
    backing = bind_latent_backing(attention, raw_cache)
    attention._submerge_latent_binding_record = backing


def _audit_native_cache_bind(attention, raw_cache) -> None:
    attention._submerge_original_bind_kv_cache(raw_cache)
    record_cache_view(attention, raw_cache)


def _install_shadow(model) -> None:
    validate_pooled_protocol()
    model._submerge_shadow_layers = {}
    registry = getattr(model, "_submerge_prompt_registry", None) or load_prompt_registry()
    model._submerge_prompt_registry = registry
    rank_k, rank_v = _requested_ranks()
    if callable(getattr(model.model, "forward", None)):
        model._submerge_original_model_forward = model.model.forward
        model.model.forward = types.MethodType(_capture_input_forward, model)
    for layer in model.model.layers:
        if os.environ.get("SUBMERGE_HYBRID_CACHE_AUDIT"):
            linear_attention = getattr(layer, "linear_attn", None)
            if linear_attention is not None:
                linear_attention.layer_idx = int(layer.layer_idx)
                linear_attention._submerge_layer_name = f"model.layers.{layer.layer_idx}.linear_attn"
                linear_attention._submerge_original_bind_for_hybrid_audit = \
                    linear_attention.bind_kv_cache
                linear_attention.bind_kv_cache = types.MethodType(
                    _audit_gdn_cache_bind, linear_attention)
                linear_attention._submerge_original_forward_for_hybrid_audit = \
                    linear_attention.forward
                linear_attention.forward = types.MethodType(
                    _audit_gdn_forward, linear_attention)
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            continue
        layer_idx = getattr(layer, "layer_idx", None)
        if layer_idx is None:
            layer_idx = getattr(attention, "layer_idx", None)
        if layer_idx is None:
            raise ValueError("attention layer index is unavailable")
        layer_idx = int(layer_idx)
        attention.layer_idx = layer_idx
        attention.use_fused_qk_norm_rope_gate = False
        if any(name in os.environ for name in ("SUBMERGE_RK", "SUBMERGE_RV")) \
                and (rank_k > attention.head_dim or rank_v > attention.head_dim):
            raise ValueError("explicitly requested rank exceeds attention head_dim")
        attention._submerge_original_rotary = getattr(attention, "rotary_emb", None)
        attention._submerge_original_attn = attention.attn
        attention._submerge_original_attn_forward = attention.attn.forward
        if hasattr(attention, "_project_qkv_gate"):
            attention._submerge_original_project = attention._project_qkv_gate
        else:
            if not all(hasattr(attention, name) for name in ("qkv_proj", "o_proj")):
                raise ValueError("unsupported attention projection interface")
            from .vllm_dense_model import install_dense_attention
            install_dense_attention(model, attention)
        attention._submerge_state_store = RequestStateStore(
            layer_idx, getattr(attention, "num_kv_heads", None) or attention.num_key_value_heads,
            attention.head_dim, registry=registry,
            rK=rank_k, rV=rank_v,
            warmup_states=int(os.environ.get("SUBMERGE_WARMUP_STATES", "0")),
            retain_reference=os.environ.get("SUBMERGE_RELEASE_DENSE_REFERENCES") != "1")
        if pooled_protocol_enabled() or os.environ.get("SUBMERGE_CACHE_VIEW_AUDIT"):
            original_attention = attention._submerge_original_attn
            original_attention._submerge_state_store = attention._submerge_state_store
            original_attention._submerge_original_bind_kv_cache = original_attention.bind_kv_cache
            if pooled_protocol_enabled():
                original_attention._submerge_original_get_kv_cache_config = \
                    original_attention.get_kv_cache_config
                original_attention.get_kv_cache_config = types.MethodType(
                    _latent_cache_config, original_attention)
                original_attention.bind_kv_cache = types.MethodType(
                    _latent_cache_bind, original_attention)
            else:
                original_attention.bind_kv_cache = types.MethodType(
                    _audit_native_cache_bind, original_attention)
        attention._submerge_model_owner = weakref.ref(model)
        if hasattr(attention, "rotary_emb"):
            attention.rotary_emb = _PreRopeCapture(attention.rotary_emb, attention)
        if hasattr(attention, "_project_qkv_gate"):
            attention._project_qkv_gate = types.MethodType(_capture_projection, attention)
        attention.attn.forward = _CompressedAttention(attention)
        model._submerge_shadow_layers[layer_idx] = attention


def submerge_shadow_metrics(model) -> dict:
    records = [attention._submerge_shadow_record
               for attention in model._submerge_shadow_layers.values()
               if hasattr(attention, "_submerge_shadow_record")]
    return {
        "status": "shadow_capture_recorded" if records else "no_shadow_records",
        "shadow_only": True,
        "production_compression_enabled": _active_mode(),
        "native_paged_attention_bypassed": _active_mode(),
        "attention_uses_compressed_reconstruction": _active_mode(),
        "active_merge_enabled": any(state.role != "independent_svd"
            for attention in model._submerge_shadow_layers.values()
            for state in attention._submerge_state_store.active_states()),
        "reference_storage_not_freed": True,
        "production_performance_claim_allowed": False,
        "request_manifests": {str(layer_idx): attention._submerge_state_store.manifest()
                              for layer_idx, attention in model._submerge_shadow_layers.items()},
        "layers": records,
    }


def _disable_attention_transfer_for_packed_cohort() -> None:
    if os.environ.get("SUBMERGE_PD_PACKED_COHORT") != "1":
        return
    from vllm.v1.engine import core as engine_core
    from vllm.v1.kv_cache_interface import AttentionSpec
    if getattr(engine_core, "_submerge_packed_transfer_installed", False):
        return
    original = engine_core.get_kv_cache_configs

    def filtered_configs(*args, **kwargs):
        configs = original(*args, **kwargs)
        audit = []
        for config in configs:
            for group in config.kv_cache_groups:
                if any(isinstance(spec, AttentionSpec)
                       for spec in group.kv_cache_specs.values()):
                    group.enable_kv_transfer = False
                    audit.append({"layers": group.layer_names, "enable_kv_transfer": False})
            for name in ("transfer_group_ids", "transfer_groups",
                         "transfer_group_index_by_layer", "prefix_cacheable_group_ids",
                         "prefix_cacheable_groups"):
                config.__dict__.pop(name, None)
        output = os.environ.get("SUBMERGE_PD_TRANSFER_AUDIT")
        if output:
            path = Path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"event": "packed_cohort_attention_transfer_disabled",
                                         "groups": audit}) + "\n")
        return configs

    engine_core.get_kv_cache_configs = filtered_configs
    engine_core._submerge_packed_transfer_installed = True


def submerge_architecture(model_path: str) -> str:
    config = json.loads((Path(model_path) / "config.json").read_text())
    architectures = config.get("architectures", [])
    if "Qwen3_5ForConditionalGeneration" in architectures:
        return "SubmergeQwen3_5ForConditionalGeneration"
    if "Qwen3_5ForCausalLM" in architectures:
        return "SubmergeQwen3_5ForCausalLM"
    raise ValueError(f"unsupported Qwen3.5 architectures: {architectures}")


def register_submerge_model():
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.qwen3_5 import (Qwen3_5ForCausalLM,
                                                    Qwen3_5ForConditionalGeneration)

    from .vllm_latent_cache import install_physical_cache_audit
    install_physical_cache_audit()
    _disable_attention_transfer_for_packed_cohort()
    _install_input_capture()
    _install_prefill_synchronization()
    from .vllm_cold_schedule import install_cold_cohort_schedule
    install_cold_cohort_schedule(debug_write=_metadata_debug_write)
    from .vllm_cache_reset import install_native_cache_reset
    install_native_cache_reset(debug_write=_metadata_debug_write)
    name = "SubmergeQwen3_5ForCausalLM"
    if name not in ModelRegistry.get_supported_archs():
        class SubmergeQwen3_5ForCausalLM(Qwen3_5ForCausalLM):
            def __init__(self, *, vllm_config, prefix=""):
                super().__init__(vllm_config=vllm_config, prefix=prefix)
                _install_shadow(self)

        SubmergeQwen3_5ForCausalLM.__module__ = __name__
        ModelRegistry.register_model(name, SubmergeQwen3_5ForCausalLM)
    conditional_name = "SubmergeQwen3_5ForConditionalGeneration"
    if conditional_name not in ModelRegistry.get_supported_archs():
        class SubmergeQwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
            def __init__(self, *, vllm_config, prefix="model"):
                super().__init__(vllm_config=vllm_config, prefix=prefix)
                self.language_model._submerge_top_level_model = weakref.ref(self)
                _install_shadow(self.language_model)

        SubmergeQwen3_5ForConditionalGeneration.__module__ = __name__
        ModelRegistry.register_model(conditional_name, SubmergeQwen3_5ForConditionalGeneration)
    return ModelRegistry.get_model_cls(name) if hasattr(ModelRegistry, "get_model_cls") else name
