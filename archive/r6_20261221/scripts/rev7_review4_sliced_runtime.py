#!/usr/bin/env python
"""Audit five repeated rounds after reducing process scope to single-document components."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_review4_quality import read_vllm_records
from scripts.rev7_review4_runtime import distribution, run_statistics
from submerge.workloads.course_qa import read_jsonl

ARMS = ("prefix_only", "submerge_only", "hybrid")
COMPONENTS = ("prefix", "fuzzy")


def expected_sliced_order() -> list[str]:
    output = []
    for round_index in range(5):
        for micro_index in range(6):
            for component in COMPONENTS:
                rotation = (round_index + micro_index) % 3
                for offset in range(3):
                    arm = ARMS[(rotation + offset) % 3]
                    output.append(f"repeats/round_{round_index:02d}/micro_{micro_index:02d}_{component}/{arm}")
    return output


def audit_sliced(source: Path, run: Path) -> tuple[dict, list[dict]]:
    event_path = run / "execution_repeat_sliced.jsonl"
    if not event_path.is_file():
        event_path = run.parent / "execution_repeat_sliced.jsonl"
    events = read_jsonl(event_path)
    expected = expected_sliced_order()
    relative = []
    for row in events:
        parts = Path(row["output"]).parts
        relative.append(Path(*parts[parts.index("repeats"):]).as_posix())
    if not events or relative != expected[:len(events)]:
        raise ValueError("sliced execution order differs from the frozen schedule")
    details = []
    for event, relative_path in zip(events, relative):
        path = run / relative_path
        round_index = int(Path(relative_path).parts[1].split("_")[-1])
        component_name = Path(relative_path).parts[2]
        micro_index = int(component_name.split("_")[1])
        component = component_name.rsplit("_", 1)[-1]
        arm = Path(relative_path).name
        original = source / f"micro_{micro_index:02d}"
        original_workload = read_jsonl(original / "workload.jsonl")
        expected_ids = {row["request_id"] for row in original_workload
                        if row["phase"] == "measurement"
                        and row["expected_path"] == ("prefix_only" if component == "prefix" else "submerge")}
        summary, rows = read_vllm_records(path, expected_ids)
        if hashlib.sha256((path / "summary.json").read_bytes()).hexdigest() != event["summary_sha256"]:
            raise ValueError("sliced runtime summary hash mismatch")
        if arm != "submerge_only":
            expected_hits = 1 if component == "prefix" else 0
            if summary["native_prefix"]["n_cache_hit_events"] != expected_hits:
                raise ValueError("unexpected native-prefix hit in a sliced component")
        elif summary["enable_prefix_caching"]:
            raise ValueError("SubMerge-only slice enabled prefix caching")
        resets = [reset for record in summary["rounds"] for reset in record["native_prefix_resets"]]
        expected_resets = 2 if component == "fuzzy" else 0
        if len(resets) != expected_resets or any(not reset["success"] for reset in resets):
            raise ValueError("sliced reset sequence mismatch")
        _, original_rows = read_vllm_records(original / arm,
                                             {row["request_id"] for row in original_workload
                                              if row["phase"] == "measurement"})
        raw_by_id = {row["workload"]["request_id"]: row for row in read_jsonl(path / "records.jsonl")
                     if row.get("phase") == "measurement"}
        for request_id, row in rows.items():
            details.append({"round": round_index, "micro": micro_index, "component": component,
                            "arm": arm, "request_id": request_id,
                            "token_match_original": row["output_token_ids"] == original_rows[request_id]["output_token_ids"],
                            "ttft_ms": raw_by_id[request_id]["ttft_ms"],
                            "tpot_ms": raw_by_id[request_id]["tpot_ms"],
                            "e2e_ms": raw_by_id[request_id]["e2e_ms"],
                            "wall_ms": summary["wall_ms"],
                            "whole_card_peak_mib": summary["gpu_memory_used_mib_max"]})
    result = {
        "status": "review4_sliced_runtime_partial_valid" if len(events) < 180
            else "review4_sliced_runtime_complete_valid",
        "n_completed_arm_processes": len(events),
        "full_protocol_complete": len(events) == 180,
        "n_measurement_outputs": len(details),
        "n_matching_original_paths": sum(row["token_match_original"] for row in details),
        "all_original_path_token_match": all(row["token_match_original"] for row in details),
        "not_a_final_five_run_result": len(events) < 180,
    }
    return result, details


def collect_sliced_partial(source: Path, run: Path) -> dict:
    preflight, details = audit_sliced(source, run)
    complete_rounds = []
    per_run = {arm: [] for arm in ARMS}
    for round_index in range(5):
        round_rows = []
        complete = True
        for arm in ARMS:
            selected = [row for row in details if row["round"] == round_index and row["arm"] == arm]
            components = {(row["micro"], row["component"]): row["wall_ms"] for row in selected}
            if len(selected) != 18 or len({row["request_id"] for row in selected}) != 18 \
                    or len(components) != 12:
                complete = False
                continue
            round_rows.extend(selected)
            per_run[arm].append({"round": round_index, "wall_ms": sum(components.values()),
                                 "throughput_requests_per_s": 18000 / sum(components.values()),
                                 "whole_card_peak_mib": max(row["whole_card_peak_mib"] for row in selected)})
        if complete:
            complete_rounds.append(round_index)
    arms = {}
    for arm in ARMS:
        runs = per_run[arm]
        selected = [row for row in details if row["arm"] == arm and row["round"] in complete_rounds]
        def stats(values):
            return {"n": len(values), "mean": sum(values) / len(values) if values else None,
                    "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
                    "median": statistics.median(values) if values else None,
                    "min": min(values, default=None), "max": max(values, default=None),
                    "values": values, "t95_interval": None}
        arms[arm] = {
            "wall_ms": stats([row["wall_ms"] for row in runs]),
            "throughput_requests_per_s": stats([row["throughput_requests_per_s"] for row in runs]),
            "whole_card_peak_mib": distribution([row["whole_card_peak_mib"] for row in runs]) if runs else None,
            "request_latency": {field: distribution([row[field] for row in selected])
                                for field in ("ttft_ms", "tpot_ms", "e2e_ms")} if selected else None,
            "path_output_token_agreement_with_original": {
                "n": len(selected), "matched": sum(row["token_match_original"] for row in selected),
                "rate": sum(row["token_match_original"] for row in selected) / len(selected) if selected else None},
        }
    failed_path = run / "repeats/round_02/micro_00_fuzzy/submerge_only/summary.json"
    failed = json.loads(failed_path.read_text()) if failed_path.is_file() else None
    return {
        "status": "review4_sliced_runtime_partial_diagnostic",
        "complete_rounds": complete_rounds,
        "n_complete_rounds": len(complete_rounds),
        "required_rounds": 5,
        "full_protocol_complete": False,
        "preflight": preflight,
        "aggregation": "only complete rounds with all 12 components and all 18 requests per arm; no five-round estimate",
        "arms": arms,
        "hybrid_over_prefix_mean_throughput": arms["hybrid"]["throughput_requests_per_s"]["mean"]
            / arms["prefix_only"]["throughput_requests_per_s"]["mean"]
            if complete_rounds else None,
        "hybrid_over_prefix_median_tpot": arms["hybrid"]["request_latency"]["tpot_ms"]["median"]
            / arms["prefix_only"]["request_latency"]["tpot_ms"]["median"]
            if complete_rounds else None,
        "failed_arm": "round_02/micro_00_fuzzy/submerge_only" if failed else None,
        "failed_summary_sha256": hashlib.sha256(failed_path.read_bytes()).hexdigest() if failed else None,
        "failed_arm_peak_mib": failed["gpu_memory_used_mib_max"] if failed else None,
        "memory_warning_threshold_mib": 14336,
        "full_memory_warning_gate_pass": False,
        "dense_reference_retained": True,
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "scope": "descriptive partial-repeat evidence after a memory warning; not a completed five-round or SLO result",
    }


def collect_sliced_runtime(source: Path, run: Path) -> dict:
    preflight, details = audit_sliced(source, run)
    if not preflight["full_protocol_complete"]:
        raise ValueError("sliced runtime requires all 180 arm processes")
    per_run = {arm: [] for arm in ARMS}
    for round_index in range(5):
        for arm in ARMS:
            selected = [row for row in details if row["round"] == round_index and row["arm"] == arm]
            if len(selected) != 18 or len({row["request_id"] for row in selected}) != 18:
                raise ValueError("each arm and round must contain all 18 original requests")
            components = {}
            for row in selected:
                key = (row["micro"], row["component"])
                if key in components and components[key] != row["wall_ms"]:
                    raise ValueError("two requests in one component disagree on component wall time")
                components[key] = row["wall_ms"]
            if len(components) != 12:
                raise ValueError("missing single-document component wall time")
            per_run[arm].append({"round": round_index, "wall_ms": sum(components.values()),
                                 "throughput_requests_per_s": 18000 / sum(components.values()),
                                 "whole_card_peak_mib": max(row["whole_card_peak_mib"] for row in selected)})
    arms = {}
    for arm in ARMS:
        runs = per_run[arm]
        selected = [row for row in details if row["arm"] == arm]
        arms[arm] = {
            "wall_ms": run_statistics([row["wall_ms"] for row in runs]),
            "throughput_requests_per_s": run_statistics([row["throughput_requests_per_s"] for row in runs]),
            "whole_card_peak_mib": distribution([row["whole_card_peak_mib"] for row in runs]),
            "request_latency": {field: distribution([row[field] for row in selected])
                                for field in ("ttft_ms", "tpot_ms", "e2e_ms")},
            "path_output_token_agreement_with_original": {
                "n": len(selected), "matched": sum(row["token_match_original"] for row in selected),
                "rate": sum(row["token_match_original"] for row in selected) / len(selected)},
        }
    return {
        "status": "review4_sliced_runtime_repeats_complete",
        "rounds": 5, "documents": 12, "components_per_round": 12,
        "arm_processes": 180, "requests_per_arm_per_round": 18,
        "preflight": preflight,
        "aggregation": "sum 12 single-document component measurement wall times per arm/round; startup and warmup excluded",
        "protocol_change": "Triggered by the original round_03/micro_03/hybrid arm reaching 14354 MiB, above the 14336-MiB warning line; see sliced_protocol_correction.json for the corrected arm label",
        "arms": arms,
        "hybrid_over_prefix_mean_throughput": arms["hybrid"]["throughput_requests_per_s"]["mean"]
            / arms["prefix_only"]["throughput_requests_per_s"]["mean"],
        "hybrid_over_prefix_median_tpot": arms["hybrid"]["request_latency"]["tpot_ms"]["median"]
            / arms["prefix_only"]["request_latency"]["tpot_ms"]["median"],
        "memory_warning_threshold_mib": 14336,
        "memory_warning_gate_pass": all(row["whole_card_peak_mib"] <= 14336
                                        for runs in per_run.values() for row in runs),
        "original_logical_savings_not_recomputed_from_repeats": True,
        "dense_reference_retained": True,
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "run_level_interval_scope": "five descriptive serial rounds after a documented scope reduction; not an SLO or natural-traffic interval",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow_partial", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refuse to overwrite sliced runtime analysis")
    if args.allow_partial:
        result = collect_sliced_partial(Path(args.source), Path(args.run))
    else:
        result = collect_sliced_runtime(Path(args.source), Path(args.run))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
