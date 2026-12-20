#!/usr/bin/env python
"""Aggregate pre-registered interleaved serving SLO rounds without selecting a best run."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def aggregate_slo(root: Path, protocol_path: Path | None = None) -> dict:
    protocol_path = protocol_path or root / "slo_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if not protocol.get("pre_registered") or protocol.get("test_tuning_allowed", True):
        raise ValueError("SLO protocol is not frozen")
    protocol_sha256 = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    workload = json.loads((root / "protocol.json").read_text())
    if workload["registry_sha256"] != protocol["workload"]["registry_sha256"] \
            or workload["expected_prompt_token_counts"] \
            != protocol["workload"]["expected_prompt_token_counts"]:
        raise ValueError("SLO registry or prompt lengths differ from the frozen workload")
    if not protocol["rounds"]:
        raise ValueError("SLO protocol has no rounds")
    arms = {}
    source_sha256 = {}
    execution_order_verified = []
    for specification in protocol["rounds"]:
        round_index = specification["round"]
        order = specification["order"]
        round_dir = root / f"round_{round_index}"
        execution = json.loads((round_dir / "execution_order.json").read_text())
        if execution != specification:
            raise ValueError(f"execution order differs in round {round_index}")
        execution_order_verified.append(round_index)
        comparison_path = round_dir / "comparison.json"
        comparison = json.loads(comparison_path.read_text())
        if comparison["status"] != "serving_comparison_complete" \
                or not comparison.get("slo_goodput_evaluated") \
                or comparison["slo_protocol_sha256"] != protocol_sha256 \
                or comparison["slo"]["protocol"] != protocol:
            raise ValueError(f"invalid or mismatched SLO comparison in round {round_index}")
        source_sha256[f"round_{round_index}"] = hashlib.sha256(
            comparison_path.read_bytes()).hexdigest()
        if set(comparison["slo"]["arms"]) != set(order):
            raise ValueError(f"SLO arms differ in round {round_index}")
        for name, result in comparison["slo"]["arms"].items():
            metrics = comparison["metrics"][name]
            per_request = [{**row, "round": round_index} for row in result["per_request"]]
            if not per_request:
                raise ValueError(f"empty SLO request set: {name}, round {round_index}")
            arms.setdefault(name, []).append({
                "round": round_index,
                "n_requests": len(per_request),
                "n_slo_pass": result["n_slo_pass"],
                "wall_ms": metrics["wall_ms"],
                "slo_goodput_requests_per_s": result["slo_goodput_requests_per_s"],
                "completion_ok": result["completion_ok"],
                "completion_rate": result["completion_rate"],
                "oom_count": result["oom_count"],
                "tpot_ms_p50": metrics["tpot_ms_p50"],
                "ttft_ms_p50": metrics["ttft_ms_p50"],
                "gpu_memory_used_mib_max": metrics["gpu_memory_used_mib_max"],
                "min_token_f1_vs_independent": min(
                    row["token_f1_vs_independent"] for row in per_request),
                "per_request": per_request,
            })
    summaries = {}
    for name, rows in arms.items():
        goodput = [row["slo_goodput_requests_per_s"] for row in rows]
        n_slo_pass = sum(row["n_slo_pass"] for row in rows)
        total_wall_s = sum(row["wall_ms"] for row in rows) / 1000
        summaries[name] = {
            "n_requests": sum(row["n_requests"] for row in rows),
            "n_slo_pass": n_slo_pass,
            "pooled_slo_goodput_requests_per_s": n_slo_pass / total_wall_s,
            "median_round_slo_goodput_requests_per_s": statistics.median(goodput),
            "round_slo_goodput_range_requests_per_s": [min(goodput), max(goodput)],
            "median_tpot_ms_p50": statistics.median(row["tpot_ms_p50"] for row in rows),
            "median_ttft_ms_p50": statistics.median(row["ttft_ms_p50"] for row in rows),
            "min_token_f1_vs_independent": min(
                row["min_token_f1_vs_independent"] for row in rows),
            "all_rounds_completion_ok": all(row["completion_ok"] for row in rows),
            "max_oom_count": max(row["oom_count"] for row in rows),
            "per_round": rows,
        }
    return {
        "status": "slo_engineering_evaluation_complete",
        "n_rounds": len(protocol["rounds"]),
        "execution_order_verified": execution_order_verified,
        "arms": summaries,
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "source_sha256": source_sha256,
        "scope": protocol["scope"],
        "task_quality_evaluated": False,
        "physical_memory_saving_claimed": False,
        "production_slo_guarantee_claimed": False,
        "publication_readiness_evaluated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results_rev7/e15_submerge_serving_slo_v4")
    parser.add_argument("--protocol", default="results_rev7/e15_submerge_serving_slo/slo_protocol.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out or root / "slo_summary.json")
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing SLO summary: {out}")
    result = aggregate_slo(root, Path(args.protocol) if args.protocol else None)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
