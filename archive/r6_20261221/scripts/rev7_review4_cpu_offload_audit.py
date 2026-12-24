#!/usr/bin/env python
"""Audit explicit CPU weight-offload runs without mixing them with GPU-only results."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_review4_quality import read_vllm_records
from scripts.rev7_review4_sliced_runtime import audit_sliced, collect_sliced_runtime
from submerge.workloads.course_qa import read_jsonl


def audit_cpu_offload(source: Path, run: Path) -> dict:
    protocol_path = run / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    fixed = protocol["unchanged_fixed_inference"]
    expected_gb = float(fixed["cpu_offload_gb"])
    expected_backend = fixed["cpu_offload_backend"]
    smoke = protocol["experiment_id"].endswith("smoke_v1")
    repeat = protocol["component_protocol"] if smoke else protocol["repeat_protocol"]
    expected_processes = int(repeat["arm_processes"])
    expected_outputs = int(repeat.get("measured_outputs_expected",
        repeat.get("rounds", 5) * repeat.get("measured_requests_per_arm_per_round", 18) * 3))
    preflight, details = audit_sliced(source, run)
    events = read_jsonl(run / "execution_repeat_sliced.jsonl")
    processes = []
    for event in events:
        parts = Path(event["output"]).parts
        path = run / Path(*parts[parts.index("repeats"):])
        summary = json.loads((path / "summary.json").read_text())
        if summary.get("cpu_offload_gb") != expected_gb \
                or summary.get("offload_backend") != expected_backend:
            raise ValueError("CPU-offload configuration differs from the frozen protocol")
        server_log = (path / "server.log").read_text(errors="replace")
        if "Total CPU offloaded parameters:" not in server_log:
            raise ValueError("vLLM did not confirm actual CPU parameter offloading")
        processes.append({
            "arm": event["arm"],
            "output": path.relative_to(run).as_posix(),
            "summary_sha256": event["summary_sha256"],
            "peak_mib": summary["gpu_memory_used_mib_max"],
            "wall_ms": summary["wall_ms"],
            "n_ok": summary["n_ok"],
            "cpu_offload_gb": summary["cpu_offload_gb"],
            "offload_backend": summary["offload_backend"],
        })
    complete = len(events) == expected_processes and len(details) == expected_outputs
    completed_token_match = preflight["all_original_path_token_match"]
    token_match = completed_token_match and len(details) == expected_outputs
    threshold = int(fixed["whole_card_peak_warning_mib"])
    completed_memory_pass = bool(processes) and all(row["peak_mib"] <= threshold for row in processes)
    memory_pass = complete and completed_memory_pass
    passed = complete and token_match and memory_pass
    kind = "smoke" if smoke else "runtime_repeats"
    status = f"review4_cpu_offload_{kind}_pass" if passed else (
        f"review4_cpu_offload_{kind}_partial" if not complete
        else f"review4_cpu_offload_{kind}_failed")
    arms = {}
    for arm in ("prefix_only", "submerge_only", "hybrid"):
        selected = [row for row in processes if row["arm"] == arm]
        arms[arm] = {
            "processes": len(selected),
            "max_peak_mib": max((row["peak_mib"] for row in selected), default=None),
            "measurement_wall_ms_sum": sum(row["wall_ms"] for row in selected),
        }
    result = {
        "status": status,
        "experiment_id": protocol["experiment_id"],
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "cpu_offload_gb": expected_gb,
        "offload_backend": expected_backend,
        "offload_confirmed_in_every_server_log": True,
        "expected_arm_processes": expected_processes,
        "expected_measurement_outputs": expected_outputs,
        "complete": complete,
        "n_completed_arm_processes": len(events),
        "n_measurement_outputs": len(details),
        "all_original_path_token_match": completed_token_match,
        "all_required_original_path_token_match": token_match,
        "n_matching_original_paths": preflight["n_matching_original_paths"],
        "memory_warning_threshold_mib": threshold,
        "completed_processes_memory_warning_gate_pass": completed_memory_pass,
        "memory_warning_gate_pass": memory_pass,
        "max_peak_mib": max((row["peak_mib"] for row in processes), default=None),
        "arms": arms,
        "processes": processes,
        "details": details,
        "five_round_protocol_complete": complete and not smoke,
        "runtime_configuration_separate_from_gpu_only": True,
        "dense_reference_retained": True,
        "physical_memory_saving_claim_allowed": False,
        "production_performance_claim_allowed": False,
    }
    if complete and not smoke:
        result["runtime_statistics"] = collect_sliced_runtime(source, run)
    return result


def audit_memory_only(run: Path, original: Path) -> dict:
    protocol_path = run / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["status"] != "frozen_before_cpu_offload_memory_check":
        raise ValueError("not a frozen memory-only offload protocol")
    original_summary_path = original / "summary.json"
    original_summary = json.loads(original_summary_path.read_text())
    original_sha256 = hashlib.sha256(original_summary_path.read_bytes()).hexdigest()
    if original_sha256 != protocol["source"]["original_summary_sha256"]:
        raise ValueError("original failed-arm summary hash mismatch")
    path = run / "original_micro03_hybrid"
    expected_ids = {row["workload"]["request_id"] for row in read_jsonl(original / "records.jsonl")
                    if row.get("phase") == "measurement"}
    original_rows = read_vllm_records(original, expected_ids)[1]
    summary, rows = read_vllm_records(path, expected_ids)
    token_matches = {request_id: rows[request_id]["output_token_ids"] == original_rows[request_id]["output_token_ids"]
                     for request_id in sorted(expected_ids)}
    acceptance = protocol["acceptance"]
    intervention = protocol["intervention"]
    server_log = (path / "server.log").read_text(errors="replace")
    offload_confirmed = "Total CPU offloaded parameters:" in server_log
    resets = [reset for record in summary["rounds"] for reset in record["native_prefix_resets"]]
    original_merges = original_summary["submerge_multi_audit"]["merged_layer_ids"]
    new_merges = summary["submerge_multi_audit"]["merged_layer_ids"]
    checks = {
        "n_ok": summary["n_ok"] == acceptance["required_n_ok"] and summary["n_failed"] == 0,
        "token_match": all(token_matches.values()) and len(token_matches) == acceptance["required_original_path_token_matches"],
        "native_prefix_hits": summary["native_prefix"]["n_cache_hit_events"] == acceptance["required_native_prefix_hits"],
        "fuzzy_resets": len(resets) == acceptance["required_successful_fuzzy_resets"]
            and all(reset["success"] for reset in resets),
        "merged_layers_unchanged": new_merges == original_merges,
        "offload_configuration": summary.get("cpu_offload_gb") == intervention["cpu_offload_gb"]
            and summary.get("offload_backend") == intervention["cpu_offload_backend"],
        "offload_confirmed": offload_confirmed,
        "memory": summary["gpu_memory_used_mib_max"] <= acceptance["whole_card_peak_warning_mib"],
    }
    return {
        "status": "review4_cpu_offload_memory_only_pass" if all(checks.values())
            else "review4_cpu_offload_memory_only_failed",
        "experiment_id": protocol["experiment_id"],
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "checks": checks,
        "original_peak_mib": original_summary["gpu_memory_used_mib_max"],
        "offload_peak_mib": summary["gpu_memory_used_mib_max"],
        "observed_peak_delta_mib": summary["gpu_memory_used_mib_max"]
            - original_summary["gpu_memory_used_mib_max"],
        "memory_warning_threshold_mib": acceptance["whole_card_peak_warning_mib"],
        "original_summary_sha256": original_sha256,
        "offload_summary_sha256": hashlib.sha256((path / "summary.json").read_bytes()).hexdigest(),
        "original_path_token_matches": token_matches,
        "original_merged_layer_ids": original_merges,
        "offload_merged_layer_ids": new_merges,
        "scope": "single original failed-arm memory check; runtime timing is excluded",
        "dense_reference_retained": True,
        "physical_memory_saving_claim_allowed": False,
        "production_performance_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--memory_only", action="store_true")
    parser.add_argument("--allow_partial", action="store_true")
    parser.add_argument("--original", default=None)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refuse to overwrite CPU-offload audit")
    if args.memory_only:
        if not args.original:
            parser.error("--memory_only requires --original")
        result = audit_memory_only(Path(args.run), Path(args.original))
    else:
        result = audit_cpu_offload(Path(args.source), Path(args.run))
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("details", "processes", "runtime_statistics")},
                     ensure_ascii=False, indent=2))
    if not result["status"].endswith("_pass") \
            and not (args.allow_partial and result["status"].endswith("_partial")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
