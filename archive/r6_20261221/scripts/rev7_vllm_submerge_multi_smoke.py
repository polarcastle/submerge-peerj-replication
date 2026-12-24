#!/usr/bin/env python
"""Validate two concurrent, independently compressed requests in a real vLLM engine."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from numbers import Integral
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
from submerge.constants import FULL_ATTN_LAYERS, MODEL_PATH
from submerge.eval.vllm_env import configure_vllm_environment
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.eval.vllm_submerge_model import register_submerge_model
from submerge.serving.schema import PromptEnvelope
from scripts.rev7_vllm_server_bench import GPUMemoryMonitor, _query_gpu_memory_mib
from scripts.rev7_vllm_submerge_smoke import _llm_options


def audit_multi_records(records: list[dict], registry: PromptRegistry,
                        max_tokens: int, *, cohort: bool = False,
                        expected_states: int = 2, expected_prefill_count: int = 2,
                        expected_warmup_states: int = 0,
                        validate_native: bool = True,
                        allow_released_reference: bool = False,
                        strict_native: bool | None = None,
                        full_attention_layers=None, max_batch_size: int = 2,
                        require_merge: bool = True,
                        allow_retired_snapshots: bool = False) -> dict:
    layers = tuple(FULL_ATTN_LAYERS if full_attention_layers is None else full_attention_layers)
    if not layers:
        raise ValueError("multi-request audit requires full-attention layers")
    if max_tokens < 2:
        raise ValueError("multi-request audit requires at least two output tokens")
    if allow_released_reference and (validate_native or cohort):
        raise ValueError("released dense references forbid native validation and cohort merging")
    if strict_native is None:
        strict_native = expected_states == 2 and expected_prefill_count == 2
    grouped = {}
    for record in records:
        layer = record["layer"]
        key = (layer["block_id"], layer["generation"])
        grouped.setdefault(key, []).append(record)
    if len(grouped) != expected_states \
            or any({row["layer"]["layer_idx"] for row in rows} != set(layers)
                   for rows in grouped.values()):
        raise ValueError(f"expected {expected_states} request states with {len(layers)} full-attention layers")
    if cohort:
        merged_layer_ids = set()
        for rows in grouped.values():
            for record in rows:
                layer = record["layer"]
                if layer["prefill_index"] <= expected_warmup_states:
                    if layer["role"] != "independent_svd" or record["active_merge_enabled"]:
                        raise ValueError("warmup request unexpectedly entered a cohort")
                    continue
                if layer["role"] not in {"cohort_master", "cohort_member", "independent_svd"}:
                    raise ValueError("invalid role in registered cohort")
                if layer["role"] == "cohort_member":
                    merged_layer_ids.add(layer["layer_idx"])
        if not merged_layer_ids and require_merge:
            raise ValueError("no cohort layer was merged")
        merged_layer_ids = sorted(merged_layer_ids)
    else:
        merged_layer_ids = []
    by_hash = {registration.content_hash: registration for registration in registry.registrations}
    max_dense = 0.0
    max_rope = 0.0
    max_value = 0.0
    min_batch = None
    for request_rows in grouped.values():
        prefill_indices = {row["layer"]["prefill_index"] for row in request_rows}
        if len(prefill_indices) != 1:
            raise ValueError("inconsistent prefill index within a request state")
        prefill_index = prefill_indices.pop()
        is_warmup = prefill_index <= expected_warmup_states
        if not 0 <= expected_warmup_states < expected_states \
                or not 1 <= prefill_index <= expected_prefill_count:
            raise ValueError("invalid warmup or prefill index in multi-request audit")
        for record in request_rows:
            layer = record["layer"]
            registration = by_hash.get(layer["content_hash"])
            if registration is None or not layer["registered"]:
                raise ValueError("unregistered request entered the multi-request audit")
            if not record["multi_request_independent"] \
                    or record["reference_storage_not_freed"] is allow_released_reference:
                raise ValueError("dense reference protocol was violated")
            if allow_released_reference and layer["dense_reference_bytes"] != 0:
                raise ValueError("released request retains dense reference bytes")
            if cohort:
                is_merged = layer["role"] != "independent_svd"
                if record["active_merge_enabled"] is not is_merged:
                    raise ValueError("cohort role and active merge flag differ")
                merge = layer.get("merge")
                if is_merged:
                    if not merge or not merge.get("merged") or not merge.get("basis_transition") \
                            or not merge.get("requires_output_quality_evaluation"):
                        raise ValueError("registered cohort merge was not certified")
                    if registration.merge_policy == "frozen_rc_psm":
                        if merge.get("merge_policy") != "frozen_rc_psm" \
                                or merge.get("plan_sha256") != registration.plan_sha256:
                            raise ValueError("frozen RC-PSM plan identity mismatch")
                        if layer["role"] == "cohort_member" \
                                and not dict(registration.layer_mask or ()).get(layer["layer_idx"], False):
                            raise ValueError("layer merged outside its frozen RC-PSM mask")
                    elif merge["score"] < merge["tau"]:
                        raise ValueError("cohort score is below its registered threshold")
                    if layer["role"] == "cohort_member" \
                            and merge["member_bytes"] != layer["compressed_bytes"]:
                        raise ValueError("cohort member accounting mismatch")
                elif merge and merge.get("merged"):
                    raise ValueError("independent layer contains a merged record")
            elif layer["role"] != "independent_svd" or record["active_merge_enabled"]:
                raise ValueError("independent protocol was replaced by an unrequested merge")
            prefill_count_invalid = layer["prefill_count"] != expected_prefill_count
            if allow_retired_snapshots:
                prefill_count_invalid = not (prefill_index <= layer["prefill_count"]
                                             <= expected_prefill_count)
            if prefill_count_invalid:
                raise ValueError(f"invalid multi-request prefill count: {layer}")
            if layer["tenant_id"] != registration.envelope.tenant_id \
                    or layer["system_scope_id"] != registration.envelope.system_scope_id \
                    or layer["cohort_id"] != registration.cohort_id \
                    or layer["master_request_id"] != registration.master_request_id \
                    or layer["batch_size"] < 1 \
                    or layer["batch_size_max"] < (1 if is_warmup else max_batch_size) \
                    or layer["cohort_eligible"] is is_warmup \
                    or layer["decode_steps"] != max_tokens - 1:
                raise ValueError(f"invalid multi-request lifecycle: {layer}")
            if validate_native:
                minimum_native = max_tokens - 1 if strict_native else layer["decode_steps"]
                maximum_native = max_tokens + expected_prefill_count - 1 if strict_native else None
                if layer["native_batch_calls"] < minimum_native \
                        or (maximum_native is not None and layer["native_batch_calls"] > maximum_native):
                    raise ValueError(f"invalid multi-request lifecycle: native batch count {layer}")
            expected_tokens = len(registration.envelope.prompt_token_ids) + max_tokens - 1
            if layer["tokens"] != expected_tokens:
                raise ValueError(f"request token count mismatch: {layer}")
            history = layer.get("validation_history", [])
            if validate_native:
                if len(history) != max_tokens:
                    raise ValueError("missing per-step native validation")
                for index, step in enumerate(history):
                    if step["decode_step"] != index \
                            or not math.isfinite(step["active_relative_error"]):
                        raise ValueError("invalid decode history")
                    max_dense = max(max_dense, step["dense_path_relative_error"])
                    max_rope = max(max_rope, step["rope_key_relative_error"])
                    max_value = max(max_value, step["native_value_relative_error"])
            min_batch = layer["batch_size_max"] if min_batch is None \
                else min(min_batch, layer["batch_size_max"])
    observed_prefill_indices = {row["layer"]["prefill_index"]
                                for rows in grouped.values() for row in rows}
    if observed_prefill_indices != set(range(1, expected_prefill_count + 1)):
        raise ValueError("request prefill indices do not cover the frozen lifecycle")
    if validate_native and (max_dense > 0.02 or max_rope > 1e-6 or max_value > 1e-6):
        raise ValueError(f"native consistency failed: dense={max_dense}, rope={max_rope}, value={max_value}")
    native_counts = sorted({row["layer"].get("native_batch_calls", 0)
                            for rows in grouped.values() for row in rows}) if validate_native else [0]
    minimum_native = min(row["layer"]["decode_steps"] for rows in grouped.values() for row in rows) \
        if validate_native else 0
    maximum_native = max_tokens + expected_prefill_count - 1 if strict_native else None
    native_range = [max_tokens - 1 if strict_native else minimum_native, maximum_native] \
        if validate_native else [0, 0]
    return {
        "n_request_states": len(grouped),
        "n_full_attention_layers": len(layers),
        "batch_size_min": min_batch,
        "native_batch_calls_per_layer": native_counts[0] if len(native_counts) == 1 else native_counts,
        "native_batch_calls_allowed_range": native_range,
        "max_dense_path_relative_error": max_dense if validate_native else None,
        "max_rope_key_relative_error": max_rope if validate_native else None,
        "max_native_value_relative_error": max_value if validate_native else None,
        "dense_native_tolerance": 0.02 if validate_native else None,
        "rope_and_value_tolerance": 1e-6 if validate_native else None,
        "native_consistency_evaluated": validate_native,
        "expected_states": expected_states,
        "allow_retired_snapshots": allow_retired_snapshots,
        "expected_prefill_count": expected_prefill_count,
        "expected_warmup_states": expected_warmup_states,
        "max_batch_size_required": max_batch_size,
        "active_merge_enabled": cohort,
        "cohort_merge_evaluated": cohort,
        "merge_required": require_merge,
        "merged_layer_ids": merged_layer_ids,
        "n_merged_layers": len(merged_layer_ids),
        "partial_layer_merge": 0 < len(merged_layer_ids) < len(layers),
        "reference_storage_not_freed": not allow_released_reference,
        "physical_memory_saving_claimed": False,
        "task_quality_evaluated": False,
    }


def _prompts(tokenizer) -> list[list[int]]:
    document = ("The city reservoir stores water for the town. "
                "The report describes rainfall, pipes, treatment, and annual usage. ") * 8
    prompts = []
    for tag in ("A", "B"):
        content = (f"Question {tag}: Answer with one short sentence: What is KV cache?\n\n"
                   f"Report:\n{document}")
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True)
        if hasattr(token_ids, "input_ids"):
            token_ids = token_ids.input_ids
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], (list, tuple)):
            token_ids = token_ids[0]
        if not token_ids or any(not isinstance(token, Integral) or isinstance(token, bool)
                                for token in token_ids):
            raise TypeError("chat template must return non-negative integer token IDs")
        prompts.append([int(token) for token in token_ids])
    if len(prompts[0]) != len(prompts[1]):
        raise RuntimeError(f"prompt lengths differ: {[len(row) for row in prompts]}")
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--cohort", action="store_true")
    parser.add_argument("--latent_pool", action="store_true")
    parser.add_argument("--release_dense_references", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=4)
    parser.add_argument("--max_model_len", type=int, default=768)
    parser.add_argument("--synchronize_prefill", action="store_true")
    args = parser.parse_args()
    if args.max_tokens < 2:
        raise SystemExit("max_tokens must be at least 2")
    if args.latent_pool and args.cohort:
        raise SystemExit("latent pooling does not support cohort merging")
    if args.release_dense_references and not args.latent_pool:
        raise SystemExit("dense-reference release requires latent pooling")
    status_prefix = "submerge_latent_pool" if args.latent_pool \
        else ("submerge_cohort" if args.cohort else "submerge_multi_independent")
    out = Path(args.out_dir or ("results_rev7/e15_submerge_cohort" if args.cohort
                                else "results_rev7/e15_submerge_multi_independent"))
    if (out / "summary.json").exists():
        raise SystemExit(f"refuse to overwrite existing summary: {out / 'summary.json'}")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "SUBMERGE_ACTIVE": "1", "SUBMERGE_VALIDATE_NATIVE": "0" if args.latent_pool else "1",
        "SUBMERGE_LATENT_POOL": "1" if args.latent_pool else "0",
        "SUBMERGE_RELEASE_DENSE_REFERENCES": "1" if args.release_dense_references else "0",
        "SUBMERGE_SYNCHRONIZED_PREFILL": "2" if args.synchronize_prefill else "0",
        "SUBMERGE_MULTI_INDEPENDENT": "1", "SUBMERGE_DEBUG_DIR": "",
        "SUBMERGE_COHORT_ENABLE": "1" if args.cohort else "0",
        "SUBMERGE_COHORT_TAU": "0.90", "SUBMERGE_COHORT_ETA": "0.15",
        "SUBMERGE_SHADOW_OUT": str(out / "shadow"),
        "SUBMERGE_SHADOW_ARMED_FILE": str(out / "armed.flag"),
        "SUBMERGE_PROMPT_REGISTRY_FILE": str(out / "registry.json"),
    })
    Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
    started = time.perf_counter()
    result = {
        "status": f"{status_prefix}_smoke_running",
        "latent_pool_enabled": args.latent_pool,
        "dense_reference_released": args.release_dense_references,
        "model": args.model,
        "synchronized_prefill_requests": 2 if args.synchronize_prefill else None,
        "cohort_mode_requested": args.cohort,
        "cohort_protocol": {"tau": 0.90, "eta": 0.15, "basis_transition": True,
                            "test_tuning_allowed": False,
                            "scope": "controlled_development_only"} if args.cohort else None,
        "multi_request_independent": True,
        "active_merge_enabled": False,
        "production_compression_enabled": True,
        "native_paged_attention_bypassed": True,
        "attention_uses_compressed_reconstruction": True,
        "reference_storage_not_freed": not args.release_dense_references,
        "production_performance_claim_allowed": False,
        "slo_goodput_evaluated": False,
    }
    monitor = None
    try:
        configure_vllm_environment(ROOT)
        import transformers
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        register_submerge_model()
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
        prompt_tokens = _prompts(tokenizer)
        config = json.loads((ROOT / args.model / "config.json").read_text())
        text_config = config.get("text_config", config)
        registrations = []
        for request_id, token_ids in zip(("master", "member"), prompt_tokens):
            envelope = PromptEnvelope(
                request_id=request_id, tenant_id="tenant-a", system_scope_id="system-a",
                model_key=Path(args.model).name,
                tokenizer_hash=hashlib.sha256((ROOT / args.model / "tokenizer_config.json").read_bytes()).hexdigest(),
                chat_template_hash=hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
                prompt_token_ids=tuple(token_ids),
                rope_config_hash=hashlib.sha256(json.dumps(
                    text_config.get("rope_parameters", {}), sort_keys=True).encode()).hexdigest(),
                dtype="bf16")
            registrations.append(RequestRegistration(envelope, "cohort_demo", "master"))
        registry = PromptRegistry(registrations)
        (out / "registry.json").write_text(json.dumps({
            "registrations": [{"envelope": registration.envelope.to_dict(),
                               "cohort_id": registration.cohort_id,
                               "master_request_id": registration.master_request_id}
                              for registration in registrations]}, indent=2) + "\n")
        monitor = GPUMemoryMonitor()
        monitor.start()
        llm = LLM(**_llm_options(argparse.Namespace(model=args.model,
                                                    max_model_len=args.max_model_len)))
        Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).touch()
        outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompt_tokens],
                               SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                                              ignore_eos=True))
        if len(outputs) != 2 or any(len(output.outputs[0].token_ids) != args.max_tokens
                                   for output in outputs):
            raise RuntimeError("multi-request generation did not return two fixed-length outputs")
        records = []
        for path in sorted((out / "shadow").glob("block_*_generation_*/layer_*.json")):
            records.append(json.loads(path.read_text()))
        layers = full_attention_layers_from_config(args.model)
        if len(records) != 2 * len(layers):
            raise RuntimeError(f"expected {2 * len(layers)} state records, found {len(records)}")
        result.update(audit_multi_records(records, registry, args.max_tokens, cohort=args.cohort,
                                          validate_native=not args.latent_pool,
                                          allow_released_reference=args.release_dense_references,
                                          full_attention_layers=layers))
        result["active_merge_enabled"] = args.cohort
        result.update({
            "status": f"{status_prefix}_smoke_pass",
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "generated_token_counts": [len(output.outputs[0].token_ids) for output in outputs],
            "generated_token_ids": [list(output.outputs[0].token_ids) for output in outputs],
            "output_texts": [output.outputs[0].text for output in outputs],
            "prompt_token_counts": [len(ids) for ids in prompt_tokens],
            "registry_manifest": registry.manifest(),
            "state_records": records,
            "notes": (["pooled independent requests; native validation is forbidden by the pooled protocol",
                       "matched-batch token output comparison is evaluated separately",
                       "logical view compression is not physical memory or SLO-goodput evidence"]
                      if args.latent_pool else
                      ["registered cohort member merged with basis_transition=True",
                       "principal-angle acceptance is not task-quality certification",
                       "dense references are retained; no physical memory or SLO-goodput claim"]
                      if args.cohort else
                      ["two independently compressed requests with one native call per forward step",
                       "same registered tenant and system scope; no cross-scope merge is evaluated",
                       "dense references are retained; no physical memory, cohort or SLO-goodput claim"]),
        })
    except Exception as exc:
        result.update({"status": f"{status_prefix}_smoke_failed",
                       "elapsed_ms": (time.perf_counter() - started) * 1000,
                       "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        if monitor is not None:
            result.update(monitor.stop())
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    expected_status = f"{status_prefix}_smoke_pass"
    if result["status"] != expected_status:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
