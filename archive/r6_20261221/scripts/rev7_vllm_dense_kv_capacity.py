#!/usr/bin/env python
"""Measure dense latent-cache scheduler capacity and direct backing allocation."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.eval.vllm_env import configure_vllm_environment
from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
from scripts.rev7_vllm_latent_pool_compare import cache_view_metrics
from scripts.rev7_vllm_offline_pool_compare import _prefill_schedule
from scripts.rev7_vllm_server_bench import GPUMemoryMonitor, _query_gpu_memory_mib
from scripts.rev7_vllm_submerge_multi_smoke import audit_multi_records
from scripts.rev7_vllm_submerge_smoke import _llm_options
from scripts.rev7_vllm_task_quality import build_workload, prepare_registry
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration

ARMS = ("full", "retained", "pool", "release")
PASS_STATUSES = {"production_server_smoke_pass", "submerge_multi_independent_smoke_pass",
                 "submerge_latent_pool_smoke_pass"}


def _capacity_registry(workload: list[dict], model: str, output: Path, chat_template: str) -> PromptRegistry:
    base = prepare_registry(workload, model, output, chat_template)
    registrations = [RequestRegistration(row.envelope, "cohort_demo", "master")
                     for row in base.registrations]
    payload = {"registrations": [{"envelope": registration.envelope.to_dict(),
                                  "cohort_id": registration.cohort_id,
                                  "master_request_id": registration.master_request_id}
                                 for registration in registrations]}
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return PromptRegistry(registrations)


def _required_blocks(prompt_token_ids, max_tokens: int, block_size: int) -> int:
    if max_tokens < 1 or block_size <= 0:
        raise ValueError("token and block sizes must be positive")
    return sum(math.ceil((len(ids) + max_tokens - 1) / block_size) for ids in prompt_token_ids)


def _pool_metrics(directory: Path, expected_layers: int = 28, expected_block_size: int | None = None) -> dict:
    views = cache_view_metrics(directory)
    if views is None or views["n_layers"] != expected_layers:
        raise RuntimeError("missing or incomplete cache-view audit")
    first = views["layers"][0]["raw"]
    capacity_blocks = first["shape"][0]
    block_size = first["shape"][2]
    if expected_block_size is not None and block_size != expected_block_size:
        raise RuntimeError(f"cache block size differs from protocol: {block_size} != {expected_block_size}")
    if any(row["raw"]["shape"][0] != capacity_blocks or row["raw"]["shape"][2] != block_size
           for row in views["layers"]):
        raise RuntimeError("cache views have inconsistent block capacity")
    storage = {}
    for row in views["layers"]:
        raw = row["raw"]
        storage[raw["untyped_storage_data_ptr"]] = raw["untyped_storage_bytes"]
    path = directory / "physical_pools.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return {
        "capacity_blocks": capacity_blocks,
        "schedulable_blocks": capacity_blocks - 1,
        "reserved_null_blocks": 1,
        "scheduler_capacity_scope": "raw block 0 is reserved as the vLLM null block; schedulable_blocks excludes it",
        "block_size": block_size,
        "raw_content_width": first["shape"][-1],
        "raw_block_stride_bytes": first["block_stride_bytes"],
        "raw_view_bytes_per_layer_sum": views["raw_bytes_per_layer_sum"],
        "raw_strided_span_bytes_per_layer_sum": views["raw_strided_span_bytes_per_layer_sum"],
        "unique_untyped_storage_bytes": sum(storage.values()),
        "untyped_storage_scope": "direct backing allocation in the non-extensible fixed-budget branch; not lazy commit or full-server peak",
        "backing_allocation_count": len(storage),
        "max_physical_bytes": sum(storage.values()),
        "final_physical_bytes": sum(storage.values()),
        "max_committed_blocks": capacity_blocks,
        "physical_commit_scope": "direct allocated backing bytes including storage granularity and the reserved null block; not lazy commit or full-server peak",
        "commit_record_count": len(records),
    }


def _engine_options(args, budget_mib=None) -> dict:
    budget_mib = args.budget_mib if budget_mib is None else budget_mib
    options = _llm_options(argparse.Namespace(
        model=args.model, max_model_len=args.max_model_len,
        architecture="SubmergeTransformersForCausalLM"))
    options.update({"max_num_seqs": 2, "max_num_batched_tokens": args.max_model_len,
                    "async_scheduling": True,
                    "kv_cache_memory_bytes": budget_mib * 2**20,
                    "enable_extensible_kv_cache": False, "block_size": args.block_size})
    return options


def _capacity_initialization_failure(directory: Path, error: Exception) -> bool:
    path = directory / "engine.log"
    text = path.read_text() if path.exists() else str(error)
    return "To serve at least one request with the model's max seq len" in text \
        and "larger than the available KV cache memory" in text


def _arm_dir(root: Path, phase: str, arm: str, budget_mib: int) -> Path:
    return Path(root) / f"budget_{budget_mib:03d}" / phase / arm


def _run_arm(args, phase: str, arm: str, workload: list[dict], registry, budget_mib: int) -> dict:
    directory = _arm_dir(args.out_dir, phase, arm, budget_mib)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "summary.json").exists():
        raise FileExistsError(f"refuse to overwrite capacity arm: {directory}")
    os.environ.update({
        "SUBMERGE_ACTIVE": "0" if arm == "full" else "1",
        "SUBMERGE_VALIDATE_NATIVE": "0", "SUBMERGE_MULTI_INDEPENDENT": "1",
        "SUBMERGE_LATENT_POOL": "1" if arm in ("pool", "release") else "0",
        "SUBMERGE_RELEASE_DENSE_REFERENCES": "1" if arm == "release" else "0",
        "SUBMERGE_RK": str(args.rK), "SUBMERGE_RV": str(args.rV),
        "SUBMERGE_COHORT_ENABLE": "0", "SUBMERGE_DEBUG_POOL_TENSORS": "0",
        "SUBMERGE_HYBRID_CACHE_AUDIT": "", "SUBMERGE_DEBUG_DIR": "",
        "SUBMERGE_PROMPT_REGISTRY_FILE": str(registry[1].resolve()),
        "SUBMERGE_METADATA_OUT": str((directory / "gdn_metadata.jsonl").resolve()),
        "SUBMERGE_CACHE_VIEW_AUDIT": str((directory / "cache_views.jsonl").resolve()),
        "SUBMERGE_PHYSICAL_CACHE_AUDIT": str((directory / "physical_pools.jsonl").resolve()),
        "SUBMERGE_SHADOW_ARMED_FILE": str((directory / "armed.flag").resolve()),
        "SUBMERGE_SHADOW_OUT": str((directory / "shadow").resolve()),
        "SUBMERGE_SYNCHRONIZED_PREFILL": "2", "SUBMERGE_WARMUP_STATES": "0",
        "SUBMERGE_TRACE_PREFILL_SCHEDULE": "1",
    })
    Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
    result = {
        "status": "dense_kv_capacity_running", "model": args.model,
        "architecture": "SubmergeTransformersForCausalLM",
        "phase": phase, "arm": arm, "kv_cache_memory_bytes": budget_mib * 2**20,
        "latent_pool_enabled": arm in ("pool", "release"),
        "dense_reference_released": arm == "release",
        "reference_storage_not_freed": arm != "release",
        "enable_extensible_kv_cache": False, "block_size": args.block_size,
        "registry_manifest": registry[0].manifest(),
        "prompt_token_counts": [len(row["prompt_token_ids"]) for row in workload],
        "max_tokens": args.max_tokens, "max_model_len": args.max_model_len,
        "task_quality_evaluated": False, "production_performance_claim_allowed": False,
    }
    monitor = GPUMemoryMonitor()
    monitor.start()
    started = time.perf_counter()
    stack = contextlib.ExitStack()
    try:
        log = stack.enter_context((directory / "engine.log").open("w"))
        stack.enter_context(contextlib.redirect_stdout(log))
        stack.enter_context(contextlib.redirect_stderr(log))
        configure_vllm_environment(ROOT)
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from submerge.eval.vllm_dense_model import register_submerge_dense_model
        register_submerge_dense_model()
        options = _engine_options(args, budget_mib)
        llm = LLM(**options)
        metrics = _pool_metrics(directory, expected_block_size=args.block_size)
        result["capacity_audit"] = metrics
        required = _required_blocks([row["prompt_token_ids"] for row in workload],
                                    args.max_tokens, metrics["block_size"])
        result["required_blocks"] = required
        if required > metrics["schedulable_blocks"]:
            result.update({
                "status": "fixed_budget_capacity_infeasible",
                "generation_attempted": False,
                "capacity_feasibility_scope": "scheduler block-count check excluding reserved null block 0; no request was queued or timed out",
            })
            return result
        Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).touch()
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=row["prompt_token_ids"]) for row in workload],
            SamplingParams(temperature=0.0, repetition_penalty=1.0,
                           max_tokens=args.max_tokens, ignore_eos=True), use_tqdm=False)
        if len(outputs) != len(workload) or any(len(output.outputs[0].token_ids) != args.max_tokens
                                              for output in outputs):
            raise RuntimeError("capacity generation did not return the expected fixed-length outputs")
        result.update({"generation_attempted": True,
                       "generated_token_counts": [len(output.outputs[0].token_ids) for output in outputs],
                       "generated_token_ids": [list(output.outputs[0].token_ids) for output in outputs],
                       "output_texts": [output.outputs[0].text for output in outputs]})
        records = [json.loads(path.read_text())
                   for path in sorted((directory / "shadow").glob("block_*_generation_*/layer_*.json"))]
        layers = full_attention_layers_from_config(args.model)
        result["observed_state_groups"] = [
            {"block_id": records[0]["layer"]["block_id"],
             "generation": records[0]["layer"]["generation"],
             "registered": records[0]["request"]["registered"],
             "content_hash": records[0]["layer"]["content_hash"],
             "prefill_count": records[0]["layer"]["prefill_count"],
             "prefill_index": records[0]["layer"]["prefill_index"],
             "tokens": records[0]["layer"]["tokens"],
             "decode_steps": records[0]["layer"]["decode_steps"],
             "layer_count": len(list(path.glob("layer_*.json")))}
            for path in sorted((directory / "shadow").glob("block_*_generation_*"))
            for records in [[json.loads((path / "layer_0.json").read_text())]]
            if (path / "layer_0.json").exists()]
        if len(records) != len(workload) * len(layers):
            raise RuntimeError("missing per-request full-attention state records")
        result.update(audit_multi_records(
            records, registry[0], args.max_tokens, cohort=False,
            expected_states=len(workload), expected_prefill_count=len(workload),
            expected_warmup_states=0, validate_native=False,
            allow_released_reference=arm == "release", full_attention_layers=layers))
        result["capacity_audit"] = _pool_metrics(directory)
        result.update({
            "status": "submerge_latent_pool_smoke_pass" if arm in ("pool", "release")
                      else ("submerge_multi_independent_smoke_pass" if arm == "retained"
                            else "production_server_smoke_pass"),
            "generation_attempted": True,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "generated_token_counts": [len(output.outputs[0].token_ids) for output in outputs],
            "generated_token_ids": [list(output.outputs[0].token_ids) for output in outputs],
            "output_texts": [output.outputs[0].text for output in outputs],
            "state_records": records,
        })
    except Exception as exc:
        log.flush()
        if _capacity_initialization_failure(directory, exc):
            result.update({
                "status": "fixed_budget_capacity_infeasible",
                "generation_attempted": False,
                "required_blocks": _required_blocks(
                    [row["prompt_token_ids"] for row in workload], args.max_tokens, args.block_size),
                "capacity_infeasibility_reason": "engine initialization exceeds the manual fixed KV budget",
                "error_type": type(exc).__name__, "error": str(exc),
            })
        else:
            result.update({"status": "dense_kv_capacity_failed", "error_type": type(exc).__name__,
                           "error": str(exc)})
    finally:
        stack.close()
        result.update(monitor.stop())
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        (directory / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({key: result.get(key) for key in (
            "status", "phase", "arm", "required_blocks", "capacity_audit",
            "gpu_memory_used_mib_max", "error")}, ensure_ascii=False, indent=2), flush=True)
    return result


def compare_pair(before: dict, after: dict) -> dict:
    if before["status"] == "fixed_budget_capacity_infeasible" \
            or after["status"] == "fixed_budget_capacity_infeasible":
        return {"status": "not_evaluated_incomplete_arm",
                "reason": "the non-pooled baseline cannot fit this fixed budget; no outputs were generated"}
    if before["status"] not in PASS_STATUSES or after["status"] not in PASS_STATUSES:
        return {"status": "not_evaluated_incomplete_arm"}
    if before["registry_manifest"] != after["registry_manifest"]:
        raise ValueError("capacity comparison registries differ")
    ids_before, ids_after = before["generated_token_ids"], after["generated_token_ids"]
    exact = ids_before == ids_after and before["output_texts"] == after["output_texts"]
    bytes_before = {(row["request"]["content_hash"], row["layer"]["layer_idx"]):
                    row["layer"]["compressed_bytes"] for row in before["state_records"]}
    bytes_after = {(row["request"]["content_hash"], row["layer"]["layer_idx"]):
                   row["layer"]["compressed_bytes"] for row in after["state_records"]}
    schedule_before = _prefill_schedule(Path(before["summary_path"]).parent)
    schedule_after = _prefill_schedule(Path(after["summary_path"]).parent)
    same_schedule = schedule_before is not None and schedule_before == schedule_after
    passed = exact and bytes_before == bytes_after and same_schedule
    before_memory = before["capacity_audit"]
    after_memory = after["capacity_audit"]
    return {
        "status": "latent_pool_output_consistency_pass" if passed
                  else "latent_pool_output_consistency_failed",
        "exact_match_rate": 1.0 if exact else 0.0,
        "same_logical_bytes": bytes_before == bytes_after,
        "same_prefill_schedule": same_schedule,
        "raw_view_bytes_pooled_over_retained": after_memory["raw_view_bytes_per_layer_sum"]
            / before_memory["raw_view_bytes_per_layer_sum"],
        "raw_strided_span_bytes_pooled_over_retained": after_memory["raw_strided_span_bytes_per_layer_sum"]
            / before_memory["raw_strided_span_bytes_per_layer_sum"],
        "raw_block_stride_bytes_pooled_over_retained": after_memory["raw_block_stride_bytes"]
            / before_memory["raw_block_stride_bytes"],
        "max_physical_bytes": {"before": before_memory["max_physical_bytes"],
                               "after": after_memory["max_physical_bytes"]},
        "max_physical_bytes_after_over_before": after_memory["max_physical_bytes"]
            / before_memory["max_physical_bytes"],
        "dense_reference_bytes": {
            "before": sum(row["layer"]["dense_reference_bytes"] for row in before["state_records"]),
            "after": sum(row["layer"]["dense_reference_bytes"] for row in after["state_records"]),
        },
        "task_quality_evaluated": False, "physical_memory_saving_claimed": False,
        "scope": "matched generation, scheduler feasibility and direct backing bytes; not production capacity",
    }


def _all_comparisons_pass(cases: list[dict]) -> bool:
    comparisons = [comparison for case in cases for comparison in case["comparisons"].values()
                   if comparison["status"] != "not_evaluated_incomplete_arm"]
    return bool(comparisons) and all(
        comparison["status"] == "latent_pool_output_consistency_pass" for comparison in comparisons)


def _parse_budgets(text: str | None, single: int) -> list[int]:
    if text is None:
        return [single]
    try:
        budgets = sorted({int(value) for value in text.split(",")})
    except ValueError as exc:
        raise ValueError("budgets must be comma-separated integers in MiB") from exc
    if not budgets or any(value <= 0 for value in budgets):
        raise ValueError("budgets must be positive integers in MiB")
    return budgets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models_local/qwen25-1_5b-instruct")
    parser.add_argument("--out_dir", default="results_rev7/e16_dense_qwen25_instruct/kv_capacity_128m_v1")
    parser.add_argument("--budget_mib", type=int, default=128)
    parser.add_argument("--budgets", default=None, help="comma-separated MiB budgets; overrides budget_mib")
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--max_tokens", type=int, default=8)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--capacity_input_tokens", type=int, default=2560)
    parser.add_argument("--matched_input_tokens", type=int, default=2048)
    parser.add_argument("--rK", type=int, default=96)
    parser.add_argument("--rV", type=int, default=128)
    args = parser.parse_args()
    budgets = _parse_budgets(args.budgets, args.budget_mib)
    if args.max_tokens < 2 or args.block_size <= 0 \
            or args.max_model_len <= args.capacity_input_tokens + args.max_tokens \
            or args.capacity_input_tokens <= args.matched_input_tokens:
        raise SystemExit("invalid capacity protocol")
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    protocol = {
        "model": args.model, "architecture": "SubmergeTransformersForCausalLM",
        "budget_mib": args.budget_mib if len(budgets) == 1 else None,
        "budgets_mib": budgets, "max_tokens": args.max_tokens,
        "enable_extensible_kv_cache": False, "block_size": args.block_size,
        "max_model_len": args.max_model_len, "max_num_seqs": 2,
        "max_num_batched_tokens": args.max_model_len, "async_scheduling": True,
        "reserved_null_blocks_per_engine": 1,
        "capacity_input_tokens": args.capacity_input_tokens,
        "matched_input_tokens": args.matched_input_tokens,
        "rK": args.rK, "rV": args.rV,
        "arms": list(ARMS), "prefill_barrier": 2,
        "sample_source": "hotpotqa IDs 0 and 1 for memory-only testing, not quality selection",
        "selection_policy": "bracket the measured boundary with infeasible, intermediate and larger budgets; report all outcomes",
        "scope": "fixed-budget scheduler feasibility, direct backing bytes and matched output equivalence",
        "prefill_schedule_trace": True,
        "stable_capacity_improvement_claimed": False,
        "physical_memory_saving_claimed": False,
        "task_quality_evaluated": False,
    }
    protocol_path = root / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise SystemExit("capacity protocol differs from the existing directory")
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    configure_vllm_environment(ROOT)
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    cases = []
    budget_results = []
    for budget_mib in budgets:
        budget_root = root / f"budget_{budget_mib:03d}"
        budget_root.mkdir(parents=True, exist_ok=True)
        budget_protocol = dict(protocol, budget_mib=budget_mib)
        (budget_root / "protocol.json").write_text(
            json.dumps(budget_protocol, ensure_ascii=False, indent=2) + "\n")
        budget_cases = []
        for phase, input_tokens in (("capacity", args.capacity_input_tokens),
                                    ("matched", args.matched_input_tokens)):
            phase_root = budget_root / phase
            phase_root.mkdir(exist_ok=True)
            workload = build_workload(tokenizer, args.model, ["hotpotqa"], 2, input_tokens,
                                      args.max_tokens, max_model_len=args.max_model_len,
                                      sample_offset=0)
            registry = (_capacity_registry(workload, args.model, phase_root / "registry.json",
                                            tokenizer.chat_template), phase_root / "registry.json")
            summaries = {}
            for arm in ARMS:
                summaries[arm] = _run_arm(args, phase, arm, workload, registry, budget_mib)
                summaries[arm]["summary_path"] = str(phase_root / arm / "summary.json")
                if summaries[arm]["status"] == "dense_kv_capacity_failed":
                    raise RuntimeError(summaries[arm]["error"])
            comparisons = {}
            for before, after in (("retained", "release"), ("pool", "release")):
                comparison = compare_pair(summaries[before], summaries[after])
                comparisons[f"{before}_vs_{after}"] = comparison
                (phase_root / f"comparison_{before}_vs_{after}.json").write_text(
                    json.dumps(comparison, ensure_ascii=False, indent=2) + "\n")
            case = {"budget_mib": budget_mib, "phase": phase, "input_tokens": input_tokens,
                    "arms": summaries, "comparisons": comparisons}
            cases.append(case)
            budget_cases.append(case)
        by_phase = {case["phase"]: case for case in budget_cases}
        pool_only = by_phase["capacity"]["arms"]["full"]["status"] == "fixed_budget_capacity_infeasible" \
            and all(by_phase["capacity"]["arms"][arm]["status"] == "submerge_latent_pool_smoke_pass"
                    for arm in ("pool", "release"))
        matched_pool_only = by_phase["matched"]["arms"]["full"]["status"] == "fixed_budget_capacity_infeasible" \
            and all(by_phase["matched"]["arms"][arm]["status"] == "submerge_latent_pool_smoke_pass"
                    for arm in ("pool", "release"))
        allowed = PASS_STATUSES | {"fixed_budget_capacity_infeasible"}
        all_statuses = all(row["status"] in allowed for case in budget_cases for row in case["arms"].values())
        budget_results.append({
            "budget_mib": budget_mib,
            "pool_only_capacity_feasibility_observed": pool_only,
            "matched_pool_only_capacity_feasibility_observed": matched_pool_only,
            "all_output_and_backing_comparisons_pass": _all_comparisons_pass(budget_cases),
            "evaluated_comparison_count": sum(
                comparison["status"] != "not_evaluated_incomplete_arm"
                for case in budget_cases for comparison in case["comparisons"].values()),
            "all_required_statuses_completed": all_statuses,
        })
    all_comparisons_pass = _all_comparisons_pass(cases)
    all_required = all(row["all_required_statuses_completed"] for row in budget_results)
    single = len(budgets) == 1
    complete = all_comparisons_pass and all_required
    if single:
        complete = complete and budget_results[0]["pool_only_capacity_feasibility_observed"]
    pool_only = budget_results[0]["pool_only_capacity_feasibility_observed"] if single else any(
        row["pool_only_capacity_feasibility_observed"] for row in budget_results)
    result = {
        "status": ("dense_kv_capacity_probe_complete" if single else "dense_kv_capacity_sweep_complete")
                  if complete else ("dense_kv_capacity_probe_incomplete" if single
                                    else "dense_kv_capacity_sweep_incomplete"),
        "pool_only_capacity_feasibility_observed": pool_only,
        "pool_only_budgets_mib": [row["budget_mib"] for row in budget_results
                                  if row["pool_only_capacity_feasibility_observed"]],
        "matched_pool_only_budgets_mib": [row["budget_mib"] for row in budget_results
                                          if row["matched_pool_only_capacity_feasibility_observed"]],
        "all_output_and_backing_comparisons_pass": all_comparisons_pass,
        "all_required_statuses_completed": all_required,
        "budget_results": budget_results,
        "capacity_advantage_scope": "fixed-budget scheduler feasibility only; not stable production capacity",
        "physical_commit_scope": "direct backing allocation in non-extensible fixed-budget branch; not full-server peak",
        "stable_capacity_improvement_claimed": False,
        "physical_memory_saving_claimed": False,
        "task_quality_evaluated": False,
        "protocol": protocol,
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "cases": cases,
    }
    out = root / "summary.json"
    if out.exists():
        raise SystemExit(f"refuse to overwrite capacity summary: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "pool_only_capacity_feasibility_observed", "pool_only_budgets_mib",
        "matched_pool_only_budgets_mib", "all_output_and_backing_comparisons_pass")}, indent=2))
    expected_status = "dense_kv_capacity_probe_complete" if single else "dense_kv_capacity_sweep_complete"
    if result["status"] != expected_status:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
