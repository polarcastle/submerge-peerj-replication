#!/usr/bin/env python
"""Freeze and execute a repeated FullKV offered-load baseline from measured capacity."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_vllm_resource_summary import _validate_repeated_records
from scripts.rev7_vllm_server_bench import _arrival_offsets


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _build_plan(resource: dict, baseline: dict, source_sha256: str, out_dir: Path,
                fractions: list[float], n_requests: int, repetitions: int,
                warmup_requests: int, arrival_seed: int) -> dict:
    if resource.get("status") != "resource_sweep_complete" or resource.get("min_repetitions", 0) < 3:
        raise SystemExit("offered-load calibration requires a complete repeated resource sweep")
    concurrency = resource.get("recommended_concurrency")
    if not isinstance(concurrency, int) or concurrency <= 0:
        raise SystemExit("no eligible FullKV concurrency within the memory warning limit")
    if baseline.get("status") != "production_server_smoke_pass" \
            or baseline.get("prompt_mode") != "hardmerge" or baseline.get("split") != "development" \
            or baseline.get("enable_prefix_caching") is not False \
            or "--no-enable-prefix-caching" not in baseline.get("command", []):
        raise SystemExit("calibration must be an explicit no-prefix development HardMerge FullKV baseline")
    if baseline.get("max_tokens") != 128 or baseline.get("max_input_tokens") != 512:
        raise SystemExit("calibration must use 512 input tokens and 128 output tokens")
    if baseline.get("concurrency") != concurrency:
        raise SystemExit("baseline does not match the recommended concurrency")
    command = baseline["command"]
    max_model_len = int(command[command.index("--max-model-len") + 1])
    throughput = float(baseline["throughput_requests_per_s"])
    if throughput <= 0 or not fractions or any(f <= 0 for f in fractions) \
            or len(fractions) != len(set(fractions)):
        raise SystemExit("invalid measured throughput or offered-load fractions")
    if min(n_requests, repetitions, arrival_seed) < 0 or n_requests == 0 \
            or repetitions < 3 or warmup_requests < 0:
        raise SystemExit("offered-load requires positive requests, at least 3 repetitions and valid seeds")
    runs = []
    for fraction in fractions:
        rate = throughput * fraction
        directory = out_dir / f"load_{fraction * 100:03.0f}"
        argv = [sys.executable, str(ROOT / "scripts/rev7_vllm_server_bench.py"),
                "--model", baseline["model"], "--out_dir", str(directory),
                "--prompt_mode", "hardmerge", "--dataset", baseline["dataset"],
                "--split", "development", "--max_input_tokens", "512",
                "--max_model_len", str(max_model_len), "--n_requests", str(n_requests),
                "--concurrency", str(concurrency), "--max_tokens", "128",
                "--repetitions", str(repetitions), "--warmup_requests", str(warmup_requests),
                "--arrival_rate", str(rate), "--arrival_seed", str(arrival_seed),
                "--offered_load_fraction", str(fraction), "--no-enable_prefix_caching"]
        runs.append({"fraction": fraction, "arrival_rate": rate, "concurrency": concurrency,
                     "out_dir": str(directory), "command": argv})
    plan = {
        "protocol": "rev7_e15_fullkv_offered_load_v1",
        "source_resource_summary_sha256": source_sha256,
        "source_baseline_status": baseline["status"],
        "source_baseline_workload_sha256": baseline.get("workload_sha256"),
        "source_baseline_throughput_requests_per_s": throughput,
        "saturation_definition": "highest measured completion tokens/s within 14 GiB in the fixed-concurrency sweep",
        "model": baseline["model"], "dataset": baseline["dataset"], "split": "development",
        "max_input_tokens": 512, "max_tokens": 128, "max_model_len": max_model_len,
        "n_requests": n_requests, "repetitions": repetitions, "warmup_requests": warmup_requests,
        "arrival_seed": arrival_seed, "prefix_caching": False,
        "submerge_cache_hook_validated": False, "goodput_evaluated": False,
        "limitations": ["fixed-concurrency capacity is a calibration proxy, not a stability proof",
                        "FullKV production-stack baseline only, not SubMerge production integration",
                        "quality and latency SLO constraints must be frozen separately before goodput"],
        "runs": runs,
    }
    plan["plan_sha256"] = _hash(plan)
    return plan


def _validate_run(directory: Path, summary: dict, run: dict, plan: dict) -> None:
    if summary.get("status") != "production_server_smoke_pass" \
            or summary.get("n_ok") != plan["n_requests"] * plan["repetitions"] \
            or summary.get("n_failed") != 0:
        raise SystemExit(f"incomplete offered-load run: {directory}")
    expected = {"model": plan["model"], "n_requests": plan["n_requests"],
                "concurrency": run["concurrency"], "max_tokens": plan["max_tokens"],
                "prompt_mode": "hardmerge", "split": "development",
                "repetitions": plan["repetitions"], "warmup_requests": plan["warmup_requests"],
                "arrival_rate_requests_per_s": run["arrival_rate"],
                "arrival_seed": plan["arrival_seed"], "offered_load_fraction": run["fraction"],
                "client_max_inflight": run["concurrency"], "enable_prefix_caching": False}
    for field, value in expected.items():
        if summary.get(field) != value:
            raise SystemExit(f"offered-load protocol mismatch in {directory}: {field}")
    if not summary.get("workload_sha256"):
        raise SystemExit("offered-load run lacks token workload identity")
    _validate_repeated_records(directory, summary)
    rounds = summary.get("rounds", [])
    if len(rounds) != plan["repetitions"]:
        raise SystemExit("offered-load repetition count mismatch")
    for index, round_summary in enumerate(rounds):
        seed = plan["arrival_seed"] + index
        offsets = _arrival_offsets(plan["n_requests"], run["arrival_rate"], seed)
        if round_summary.get("arrival_seed") != seed \
                or round_summary.get("arrival_schedule_sha256") != _hash(offsets):
            raise SystemExit(f"arrival schedule mismatch in {directory}: repetition {index}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="results_rev7/e15_vllm_hardmerge/resource_summary.json")
    parser.add_argument("--out_dir", default="results_rev7/e15_vllm_offered_load")
    parser.add_argument("--fractions", default="0.25,0.5,0.75,0.9")
    parser.add_argument("--n_requests", type=int, default=128)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup_requests", type=int, default=2)
    parser.add_argument("--arrival_seed", type=int, default=42)
    parser.add_argument("--plan_only", action="store_true")
    args = parser.parse_args()
    source = Path(args.source)
    resource = json.loads(source.read_text())
    concurrency = resource.get("recommended_concurrency")
    if not isinstance(concurrency, int):
        raise SystemExit("resource summary has no recommended concurrency")
    baseline_path = source.parent / f"http_c{concurrency:02d}" / "summary.json"
    baseline = json.loads(baseline_path.read_text())
    out = Path(args.out_dir)
    fractions = [float(value) for value in args.fractions.split(",")]
    plan = _build_plan(resource, baseline, hashlib.sha256(source.read_bytes()).hexdigest(),
                       out, fractions, args.n_requests, args.repetitions,
                       args.warmup_requests, args.arrival_seed)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        if old.get("plan_sha256") != plan["plan_sha256"]:
            raise SystemExit("offered-load protocol differs; preserve it and use a new out_dir")
    else:
        protocol_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "offered_load_plan_frozen", "plan_sha256": plan["plan_sha256"],
                      "plan_only": args.plan_only}, indent=2), flush=True)
    if args.plan_only:
        return
    rows = []
    for run in plan["runs"]:
        directory = Path(run["out_dir"])
        summary_path = directory / "summary.json"
        if not summary_path.exists():
            subprocess.run(run["command"], cwd=ROOT, check=True)
        summary = json.loads(summary_path.read_text())
        _validate_run(directory, summary, run, plan)
        rows.append({"fraction": run["fraction"], "arrival_rate": run["arrival_rate"],
                     "concurrency": run["concurrency"], "n_ok": summary["n_ok"],
                     "completion_rate": summary["completion_rate"], "oom_count": summary["oom_count"],
                     "throughput_requests_per_s": summary["throughput_requests_per_s"],
                     "throughput_completion_tokens_per_s": summary["throughput_completion_tokens_per_s"],
                     "ttft_ms": summary["ttft_ms"], "tpot_ms": summary["tpot_ms"],
                     "e2e_ms": summary["e2e_ms"], "queue_delay_ms": summary["queue_delay_ms"],
                     "gpu_memory_used_mib_max": summary.get("gpu_memory_used_mib_max"),
                     "within_14gib": summary.get("gpu_memory_used_mib_max") is not None
                                     and summary["gpu_memory_used_mib_max"] <= 14 * 1024,
                     "workload_sha256": summary["workload_sha256"],
                     "arrival_schedule_sha256": [r["arrival_schedule_sha256"] for r in summary["rounds"]]})
    if len({row["workload_sha256"] for row in rows}) != 1:
        raise SystemExit("offered-load levels do not share an identical workload")
    result = {"status": "offered_load_fullkv_baseline_complete",
              "plan_sha256": plan["plan_sha256"], "goodput_evaluated": False,
              "production_submerge_claim_allowed": False, "rows": rows}
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
