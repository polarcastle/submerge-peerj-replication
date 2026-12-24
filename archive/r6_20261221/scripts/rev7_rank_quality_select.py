#!/usr/bin/env python
"""Freeze a rank choice from completed development results, never held-out results."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def select_rank(protocol_path: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    rule = protocol["selection_rule"]
    if rule != {"primary": "mean_quality_vs_fullkv_desc",
                "secondary": "min_quality_vs_fullkv_desc",
                "tie_break": "rank_sum_asc"}:
        raise ValueError("rank selection rule differs from the frozen protocol")
    candidates = []
    for candidate in protocol["candidates"]:
        directory = ROOT / candidate["out_dir"]
        path = directory / "comparison.json"
        result = json.loads(path.read_text())
        if result["status"] != "task_quality_comparison_complete" \
                or not result["same_prefill_schedule"] or not result["protocol_preregistered"]:
            raise ValueError(f"incomplete or incompatible rank candidate: {candidate['tag']}")
        if not result["release_vs_continuous"]["all_outputs_identical"]:
            raise ValueError(f"backing mismatch for rank candidate: {candidate['tag']}")
        experiment_protocol = json.loads((directory / "protocol.json").read_text())
        if experiment_protocol["split"] != "development" \
                or experiment_protocol["sample_offset"] != protocol["development_sample_offset"] \
                or experiment_protocol["rK"] != candidate["rK"] \
                or experiment_protocol["rV"] != candidate["rV"] \
                or experiment_protocol["ignore_eos"]:
            raise ValueError(f"development protocol mismatch for {candidate['tag']}")
        workload_sha = hashlib.sha256((directory / "workload.jsonl").read_bytes()).hexdigest()
        if workload_sha != experiment_protocol["workload_sha256"]:
            raise ValueError(f"workload hash mismatch for {candidate['tag']}")
        arm = result["arm_metrics"]["continuous"]
        candidates.append({
            "tag": candidate["tag"], "rK": candidate["rK"], "rV": candidate["rV"],
            "mean_quality_vs_fullkv": arm["mean_quality_vs_fullkv"],
            "min_quality_vs_fullkv": arm["min_quality_vs_fullkv"],
            "mean_task_score": arm["mean_task_score"],
            "output_agreement_gate_pass": arm["output_agreement_gate_pass"],
            "experiment_protocol_sha256": hashlib.sha256(
                (directory / "protocol.json").read_bytes()).hexdigest(),
            "workload_sha256": workload_sha,
            "comparison_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    if len(candidates) != len(protocol["candidates"]) or not candidates:
        raise ValueError("rank candidate set is incomplete")
    candidates.sort(key=lambda row: (-row["mean_quality_vs_fullkv"],
                                    -row["min_quality_vs_fullkv"], row["rK"] + row["rV"]))
    selected = candidates[0]
    return {
        "status": "rank_selection_frozen",
        "selected": selected,
        "candidate_metrics": candidates,
        "selection_rule": rule,
        "development_sample_offset": protocol["development_sample_offset"],
        "evaluation_sample_offset": protocol["evaluation_sample_offset"],
        "heldout_reselection_allowed": False,
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
    }


def audit_evaluation(selection_path: Path, evaluation_protocol_path: Path,
                     comparison_path: Path) -> dict:
    selection = json.loads(selection_path.read_text())
    protocol = json.loads(evaluation_protocol_path.read_text())
    comparison = json.loads(comparison_path.read_text())
    if selection["status"] != "rank_selection_frozen" \
            or selection["heldout_reselection_allowed"]:
        raise ValueError("development selection is not frozen")
    if protocol["selection_sha256"] != hashlib.sha256(selection_path.read_bytes()).hexdigest() \
            or protocol["reselection_allowed"]:
        raise ValueError("evaluation protocol is not bound to the frozen selection")
    if protocol["split"] != "evaluation" \
            or protocol["sample_offset"] != selection["evaluation_sample_offset"] \
            or protocol["selected"]["tag"] != selection["selected"]["tag"] \
            or protocol["selected"]["rK"] != selection["selected"]["rK"] \
            or protocol["selected"]["rV"] != selection["selected"]["rV"]:
        raise ValueError("evaluation split, offset or rank differs from the frozen selection")
    if comparison["status"] != "task_quality_comparison_complete" \
            or not comparison["same_prefill_schedule"] or not comparison["protocol_preregistered"] \
            or not comparison["release_vs_continuous"]["all_outputs_identical"]:
        raise ValueError("held-out comparison is incomplete or backing-inconsistent")
    return {
        "status": "rank_evaluation_audit_pass",
        "selected": selection["selected"],
        "development_candidate_metrics": selection["candidate_metrics"],
        "heldout_metrics": comparison["arm_metrics"],
        "release_vs_continuous": comparison["release_vs_continuous"],
        "reselection_performed": False,
        "full_official_longbench_evaluated": False,
        "production_slo_guarantee_claimed": False,
        "source_sha256": {
            "selection": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
            "evaluation_protocol": hashlib.sha256(evaluation_protocol_path.read_bytes()).hexdigest(),
            "comparison": hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--evaluation_protocol")
    parser.add_argument("--comparison")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite rank selection: {out}")
    if (args.evaluation_protocol is None) != (args.comparison is None):
        raise SystemExit("evaluation audit requires both protocol and comparison")
    result = audit_evaluation(Path(args.protocol), Path(args.evaluation_protocol),
                              Path(args.comparison)) if args.evaluation_protocol \
        else select_rank(Path(args.protocol))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
