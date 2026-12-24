#!/usr/bin/env python
"""Run fixed-KV-budget retained/pooled comparisons without hiding failed budgets."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.constants import MODEL_PATH
from scripts.rev7_vllm_latent_pool_compare import cache_metrics, cache_view_metrics


def _parse_budgets(text: str) -> list[int]:
    budgets = sorted({int(value) for value in text.split(",")}, reverse=True)
    if not budgets or any(value <= 0 for value in budgets):
        raise ValueError("budgets must be positive integers in MiB")
    return budgets


def _snapshot(directory: Path, returncode: int) -> dict:
    path = directory / "summary.json"
    if not path.is_file():
        return {"status": "driver_failed", "driver_returncode": returncode,
                "kv_cache_memory_bytes": None}
    summary = json.loads(path.read_text())
    return {
        "status": summary["status"],
        "error": summary.get("error"),
        "error_type": summary.get("error_type"),
        "driver_returncode": returncode,
        "completion_rate": summary.get("completion_rate"),
        "oom_count": summary.get("oom_count"),
        "kv_cache_memory_bytes": summary.get("kv_cache_memory_bytes"),
        "latent_pool_enabled": summary.get("latent_pool_enabled"),
        "dense_reference_released": summary.get("dense_reference_released"),
        "reference_storage_not_freed": summary.get("reference_storage_not_freed"),
        "gpu_memory_used_mib_max": summary.get("gpu_memory_used_mib_max"),
        "throughput_completion_tokens_per_s": summary.get("throughput_completion_tokens_per_s"),
        "ttft_ms": summary.get("ttft_ms"),
        "tpot_ms": summary.get("tpot_ms"),
        "cache_metrics": cache_metrics(directory / "server.log"),
        "cache_views": cache_view_metrics(directory),
        "summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _comparison_snapshot(path: Path, returncode: int) -> dict:
    if not path.is_file():
        return {"status": "driver_failed", "driver_returncode": returncode}
    result = json.loads(path.read_text())
    return {
        "status": result["status"],
        "driver_returncode": returncode,
        "exact_match_rate": result["exact_match_rate"],
        "min_token_f1": result["min_token_f1"],
        "same_logical_bytes": result["same_logical_bytes"],
        "raw_view_bytes_pooled_over_retained": result["raw_view_bytes_pooled_over_retained"],
        "raw_strided_span_bytes_pooled_over_retained": result.get(
            "raw_strided_span_bytes_pooled_over_retained"),
        "memory_observation": result["memory_observation"],
        "comparison_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _sweep_summary(cases: list[dict]) -> dict:
    pool_only = []
    consistent = []
    capacity_differences = []
    failures = []
    for case in cases:
        budget = case["budget_mib"]
        retained = case["arms"]["retained"]
        pooled = case["arms"]["pooled"]
        retained_ok = retained["status"] == "production_server_smoke_pass"
        pooled_ok = pooled["status"] == "production_server_smoke_pass"
        if pooled_ok and not retained_ok:
            pool_only.append(budget)
        if not retained_ok or not pooled_ok:
            failures.append({"budget_mib": budget,
                             "retained": {"status": retained["status"], "error": retained.get("error")},
                             "pooled": {"status": pooled["status"], "error": pooled.get("error")}})
        comparison = case.get("comparison") or {}
        if comparison.get("status") == "latent_pool_output_consistency_pass":
            consistent.append(budget)
        if retained_ok and pooled_ok:
            before = retained["cache_metrics"]["gpu_kv_cache_tokens"]
            after = pooled["cache_metrics"]["gpu_kv_cache_tokens"]
            capacity_differences.append({
                "budget_mib": budget,
                "retained_tokens": before,
                "pooled_tokens": after,
                "pooled_over_retained": after / before if before else None,
                "raw_view_bytes_pooled_over_retained": comparison.get(
                    "raw_view_bytes_pooled_over_retained"),
                "raw_strided_span_bytes_pooled_over_retained": comparison.get(
                    "raw_strided_span_bytes_pooled_over_retained"),
            })
    return {
        "status": "fixed_budget_sweep_complete",
        "dense_reference_retained": True,
        "pool_only_success_budgets": pool_only,
        "budgets_with_output_consistency": consistent,
        "capacity_differences": capacity_differences,
        "capacity_advantage_observed": bool(pool_only) or any(
            row["pooled_over_retained"] is not None and row["pooled_over_retained"] > 1
            for row in capacity_differences),
        "failure_details": failures,
        "capacity_advantage_requires_task_quality_validation": True,
        "stable_capacity_improvement_claimed": False,
        "whole_card_memory_saving_claimed": False,
        "physical_memory_saving_claimed": False,
        "slo_goodput_evaluated": False,
    }


def _run_case(root: Path, budget: int, args) -> dict:
    case = {"budget_mib": budget, "arms": {}}
    for arm in ("retained", "pooled"):
        directory = root / arm
        if (directory / "summary.json").exists():
            raise FileExistsError(f"refuse to overwrite budget arm: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "scripts/rev7_vllm_server_bench.py",
                   "--model", args.model, "--out_dir", str(directory),
                   "--submerge_mode", "active", "--submerge_multi_independent",
                   "--submerge_cache_audit", "--prompt_registry", args.prompt_registry,
                   "--prompt_mode", "shared", "--n_requests", "2", "--concurrency", "2",
                   "--max_tokens", str(args.max_tokens), "--ignore_eos",
                   "--warmup_requests", "1", "--repetitions", "1",
                   "--max_model_len", "768", "--disable_thinking",
                   "--no-enable_prefix_caching", "--kv_cache_memory_bytes",
                   str(budget * 2**20), "--port", str(args.port),
                   "--startup_timeout_s", str(args.startup_timeout_s)]
        if arm == "pooled":
            command.append("--submerge_latent_pool")
        with (directory / "driver.log").open("w") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        case["arms"][arm] = _snapshot(directory, completed.returncode)
        time.sleep(2)
    comparison_path = root / "comparison.json"
    if all(case["arms"][arm]["status"] == "production_server_smoke_pass"
           for arm in ("retained", "pooled")):
        with (root / "comparison_driver.log").open("w") as log:
            completed = subprocess.run([
                sys.executable, "scripts/rev7_vllm_latent_pool_compare.py",
                "--retained", str(root / "retained"), "--pooled", str(root / "pooled"),
                "--out", str(comparison_path)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        case["comparison"] = _comparison_snapshot(comparison_path, completed.returncode)
    else:
        case["comparison"] = {"status": "not_evaluated_incomplete_arm"}
    return case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", default="128,64,32", help="comma-separated MiB budgets")
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--prompt_registry", default="results_rev7/e15_submerge_serving_v6/registry.json")
    parser.add_argument("--out_dir", default="results_rev7/e15_submerge_kv_budget_sweep")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup_timeout_s", type=float, default=600)
    args = parser.parse_args()
    budgets = _parse_budgets(args.budgets)
    if args.max_tokens < 2:
        raise SystemExit("max_tokens must be at least two")
    root = Path(args.out_dir)
    summary_path = root / "sweep_summary.json"
    if summary_path.exists():
        raise SystemExit(f"refuse to overwrite budget sweep: {summary_path}")
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    for budget in budgets:
        cases.append(_run_case(root / f"budget_{budget:03d}", budget, args))
    result = _sweep_summary(cases)
    result["cases"] = cases
    result["protocol"] = {
        "model": args.model, "prompt_registry": args.prompt_registry,
        "budgets_mib": budgets, "max_tokens": args.max_tokens,
        "concurrency": 2, "warmup_requests": 1,
        "dense_reference_retained": True,
        "comparison_isolated_to_latent_backing": True,
    }
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "pool_only_success_budgets", "budgets_with_output_consistency",
                       "capacity_advantage_observed", "failure_details")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
