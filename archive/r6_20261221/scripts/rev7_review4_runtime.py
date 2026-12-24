#!/usr/bin/env python
"""Summarize five interleaved hybrid micro-batch repetitions."""
import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_review4_quality import read_vllm_records
from submerge.workloads.course_qa import read_jsonl

ARMS = ("prefix_only", "submerge_only", "hybrid")


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def distribution(values) -> dict:
    return {"n": len(values), "median": statistics.median(values),
            "p95": percentile(values, 0.95), "p99": percentile(values, 0.99),
            "min": min(values), "max": max(values)}


def run_statistics(values: list[float]) -> dict:
    if len(values) != 5:
        raise ValueError("runtime protocol requires five runs")
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values)
    half_width = 2.7764451051977987 * standard_deviation / math.sqrt(5)
    return {"n": 5, "mean": mean, "sample_standard_deviation": standard_deviation,
            "median": statistics.median(values), "min": min(values), "max": max(values),
            "t95_interval": [mean - half_width, mean + half_width],
            "values": values}


def _relative_output(path: str) -> Path:
    parts = Path(path).parts
    index = parts.index("repeats")
    return Path(*parts[index:])


def expected_execution_order() -> list[Path]:
    expected = []
    for round_index in range(5):
        for micro_index in range(6):
            rotation = (round_index + micro_index) % 3
            for offset in range(3):
                arm = ARMS[(rotation + offset) % 3]
                expected.append(Path("repeats") / f"round_{round_index:02d}"
                                / f"micro_{micro_index:02d}" / arm)
    return expected


def audit_repeat_prefix(source: Path, run: Path) -> dict:
    events = read_jsonl(run / "execution_repeat.jsonl")
    expected = expected_execution_order()
    if not events or len(events) > 90 \
            or [_relative_output(row["output"]) for row in events] != expected[:len(events)]:
        raise ValueError("partial repeat order differs from the frozen schedule")
    token_matches = 0
    token_totals = 0
    for event in events:
        relative = _relative_output(event["output"])
        arm = relative.name
        micro_name = relative.parent.name
        micro_index = int(micro_name.split("_")[-1])
        original = source / micro_name
        expected_ids = {row["request_id"] for row in read_jsonl(original / "workload.jsonl")
                        if row["phase"] == "measurement"}
        path = run / relative
        summary, rows = read_vllm_records(path, expected_ids)
        if event["summary_sha256"] != hashlib.sha256((path / "summary.json").read_bytes()).hexdigest():
            raise ValueError("partial repeat summary hash mismatch")
        if arm != "submerge_only" and summary["native_prefix"]["n_cache_hit_events"] != 1:
            raise ValueError("partial prefix-first repeat lost its expected native hit")
        resets = [item for record in summary["rounds"] for item in record["native_prefix_resets"]]
        if len(resets) != 2 or any(not item["success"] for item in resets):
            raise ValueError("partial repeat reset sequence failed")
        _, original_rows = read_vllm_records(original / arm, expected_ids)
        for request_id, row in rows.items():
            token_matches += row["output_token_ids"] == original_rows[request_id]["output_token_ids"]
            token_totals += 1
    return {"status": "review4_runtime_partial_valid" if len(events) < 90
                else "review4_runtime_complete_valid",
            "n_completed_arms": len(events), "full_protocol_complete": len(events) == 90,
            "n_output_tokens_compared": token_totals,
            "n_output_tokens_matching_original": token_matches,
            "all_original_path_token_match": token_matches == token_totals,
            "not_a_final_five_run_result": len(events) < 90}


def collect_runtime(source: Path, run: Path) -> dict:
    preflight = audit_repeat_prefix(source, run)
    events = read_jsonl(run / "execution_repeat.jsonl")
    expected_order = expected_execution_order()
    if [_relative_output(row["output"]) for row in events] != expected_order:
        raise ValueError("actual interleaved execution order differs from the frozen schedule")
    if len({row["output"] for row in events}) != 90:
        raise ValueError("duplicate runtime output directory")
    per_run = {arm: [] for arm in ARMS}
    request_metrics = {arm: {"ttft_ms": [], "tpot_ms": [], "e2e_ms": []} for arm in ARMS}
    token_matches = {arm: 0 for arm in ARMS}
    token_totals = {arm: 0 for arm in ARMS}
    for round_index in range(5):
        totals = {arm: 0.0 for arm in ARMS}
        for micro_index in range(6):
            name = f"micro_{micro_index:02d}"
            original = source / name
            expected_ids = {row["request_id"] for row in read_jsonl(original / "workload.jsonl")
                            if row["phase"] == "measurement"}
            original_rows = {}
            for arm in ARMS:
                original_rows[arm] = read_vllm_records(original / arm, expected_ids)[1]
            for arm in ARMS:
                path = run / "repeats" / f"round_{round_index:02d}" / name / arm
                summary, rows = read_vllm_records(path, expected_ids)
                if arm != "submerge_only":
                    if not summary["hybrid_execution_validated"] \
                            or summary["native_prefix"]["n_cache_hit_events"] != 1:
                        raise ValueError("a repeated prefix-first arm lost its expected native hit")
                if arm == "hybrid" and not summary["submerge_prefix_first"]:
                    raise ValueError("hybrid repeat lacks prefix-first execution")
                if arm == "submerge_only" and summary["enable_prefix_caching"]:
                    raise ValueError("SubMerge-only repeat unexpectedly enabled prefix caching")
                resets = [event for item in summary["rounds"] for event in item["native_prefix_resets"]]
                if len(resets) != 2 or any(not event["success"] for event in resets):
                    raise ValueError("repeated native reset sequence failed")
                event = next(row for row in events
                             if _relative_output(row["output"]) == _relative_output(str(path)))
                if event["summary_sha256"] != hashlib.sha256((path / "summary.json").read_bytes()).hexdigest():
                    raise ValueError("runtime summary differs from the executed record")
                totals[arm] += summary["wall_ms"]
                for request_id, row in rows.items():
                    token_matches[arm] += row["output_token_ids"] == original_rows[arm][request_id]["output_token_ids"]
                    token_totals[arm] += 1
                    raw = next(item for item in read_jsonl(path / "records.jsonl")
                               if item.get("phase") == "measurement"
                               and item["workload"]["request_id"] == request_id)
                    for field in request_metrics[arm]:
                        request_metrics[arm][field].append(float(raw[field]))
        for arm in ARMS:
            peak = max(json.loads((run / "repeats" / f"round_{round_index:02d}"
                                   / f"micro_{micro:02d}" / arm / "summary.json").read_text())
                       ["gpu_memory_used_mib_max"] for micro in range(6))
            per_run[arm].append({"round": round_index, "wall_ms": totals[arm],
                                 "throughput_requests_per_s": 18 * 1000 / totals[arm],
                                 "whole_card_peak_mib": peak})
    summary = {}
    for arm in ARMS:
        rows = per_run[arm]
        summary[arm] = {
            "wall_ms": run_statistics([row["wall_ms"] for row in rows]),
            "throughput_requests_per_s": run_statistics([row["throughput_requests_per_s"] for row in rows]),
            "whole_card_peak_mib": distribution([row["whole_card_peak_mib"] for row in rows]),
            "request_latency": {field: distribution(values) for field, values in request_metrics[arm].items()},
            "path_output_token_agreement_with_original": {
                "n": token_totals[arm], "matched": token_matches[arm],
                "rate": token_matches[arm] / token_totals[arm]},
        }
    return {
        "status": "review4_runtime_repeats_complete",
        "rounds": 5, "micro_batches_per_round": 6, "requests_per_arm_per_round": 18,
        "interleaved_execution_events": len(events),
        "preflight": preflight,
        "aggregation": "sum six serial micro-batch measurement wall times per round; process startup and warmup excluded",
        "arms": summary,
        "hybrid_over_prefix_mean_throughput": summary["hybrid"]["throughput_requests_per_s"]["mean"]
            / summary["prefix_only"]["throughput_requests_per_s"]["mean"],
        "hybrid_over_prefix_median_tpot": summary["hybrid"]["request_latency"]["tpot_ms"]["median"]
            / summary["prefix_only"]["request_latency"]["tpot_ms"]["median"],
        "memory_warning_threshold_mib": 14336,
        "memory_warning_gate_pass": all(row["whole_card_peak_mib"] <= 14336
                                        for rows in per_run.values() for row in rows),
        "dense_reference_retained": True,
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "run_level_interval_scope": "descriptive t intervals over five serial runs; not an SLO or natural-traffic confidence interval",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refuse to overwrite review-4 runtime comparison")
    result = collect_runtime(Path(args.source), Path(args.run))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
