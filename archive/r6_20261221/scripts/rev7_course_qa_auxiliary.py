#!/usr/bin/env python
"""Freeze and audit review-prompted C2/C3, isolation and matched-KIVI checks."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import read_jsonl
from scripts.rev7_course_qa_multisource import THRESHOLDS_SHA256, _cohort_metrics, _file_hash, _timing


def freeze_selection(dataset: Path, base_selection_path: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError("refuse to overwrite auxiliary selection")
    base = json.loads(base_selection_path.read_text())
    if base["status"] != "multisource_selection_frozen_before_features_and_generation" \
            or base["included_pair_count"] != 24:
        raise ValueError("unexpected base selection")
    pairs = [row for row in read_jsonl(dataset / "pairs.jsonl") if row["split"] == "validation"]
    by_id = {row["pair_id"]: row for row in pairs}
    c1 = base["selected_pair_ids"]
    selected = {
        "C2_same_document_lead": [row[:-2] + "c2" for row in c1],
        "C3_same_document_shift": [row[:-2] + "c3" for row in c1],
        "C6_cross_tenant": [row[:-2] + "c6" for row in c1],
        "C8_unrelated_document": [row["pair_id"] for row in pairs
                                  if row["pair_type"] == "C8_unrelated_document"
                                  and "_l2048_" in row["pair_id"]],
    }
    expected = {"C2_same_document_lead": 24, "C3_same_document_shift": 24,
                "C6_cross_tenant": 24, "C8_unrelated_document": 6}
    candidates = []
    for pair_type, count in expected.items():
        available = [row for row in pairs if row["pair_type"] == pair_type]
        target = [row for row in available if "_l2048_" in row["pair_id"]]
        if len(target) != count or set(selected[pair_type]) != {row["pair_id"] for row in target}:
            raise ValueError(f"auxiliary selection is not exhaustive for {pair_type}")
        if any(row not in by_id for row in selected[pair_type]):
            raise ValueError(f"unknown auxiliary pair for {pair_type}")
        for row in sorted(available, key=lambda item: item["pair_id"]):
            included = "_l2048_" in row["pair_id"]
            candidates.append({"pair_id": row["pair_id"], "pair_type": pair_type,
                               "included": included,
                               "exclusion_reason": None if included else "auxiliary_length_not_2048"})
    result = {
        "status": "review_prompted_auxiliary_selection_frozen_before_auxiliary_model_io",
        "role": "review-prompted auxiliary analysis within the existing generator; not independent confirmation",
        "dataset_protocol_sha256": _file_hash(dataset / "protocol.json"),
        "base_selection_sha256": _file_hash(base_selection_path),
        "selected_pair_ids": selected,
        "candidate_pairs": candidates,
        "candidate_counts": {key: sum(row["pair_type"] == key for row in candidates) for key in expected},
        "included_counts": expected,
        "controls_pair_ids": selected["C6_cross_tenant"] + selected["C8_unrelated_document"],
        "D4_pair_ids": c1, "D5_group4_ids": base["selected_group4_ids"],
        "kivi": {"bits": [2, 4], "group_size": 32, "residual_length": 32,
                 "same_prompts_lengths_and_decoding_as_D4_D5": True},
        "fixed_inference": {"dtype": "BF16", "max_new_tokens": 128,
                            "decoding": "greedy; apply_chat_template; enable_thinking=False; natural EOS"},
        "frozen_thresholds_sha256": THRESHOLDS_SHA256,
        "rK": 96, "rV": 128, "eta": 0.15,
        "n_boot": 2000, "seed": 42,
        "test_tuning_allowed": False,
        "natural_course_or_independent_source_claim_allowed": False,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return {key: value for key, value in result.items() if key not in ("candidate_pairs", "selected_pair_ids")}


def _comparison(root: Path, filename: str, selected_ids: set[str], required_arms: tuple[str, ...]) -> dict:
    comparison = json.loads((root / filename).read_text())
    if comparison["n_samples"] != 48 or comparison["primary"]["logical_saving_vs_svd"]["n_clusters"] != 12:
        raise ValueError(f"unexpected comparison size or cluster count: {root}")
    if any(arm not in comparison["arms"] for arm in required_arms):
        raise ValueError(f"missing required arms in {root}")
    for arm in comparison["arms"]:
        protocol = json.loads((root / arm / "protocol.json").read_text())
        summary = json.loads((root / arm / "summary.json").read_text())
        if set(protocol["selection_cohort_ids"]) != selected_ids \
                or summary["status"] != "course_qa_quality_arm_complete" \
                or summary["n_samples"] != 48 or summary["test_tuning_allowed"] is not False:
            raise ValueError(f"arm selection or completion mismatch: {root / arm}")
        if protocol["max_new_tokens"] != 128 or protocol["eta"] != 0.15:
            raise ValueError(f"generation protocol mismatch: {root / arm}")
    return comparison


def _arms(comparison: dict) -> dict:
    return {arm: {"logical_bytes": row["logical_bytes"], "qa_f1": row["mean_qa_f1"],
                  "records_sha256": row["records_sha256"]}
            for arm, row in comparison["arms"].items()}


def _control_metrics(records: list[dict]) -> dict:
    c6 = [row for row in records if row["pair_type"] == "C6_cross_tenant" and not row["is_master"]]
    c8 = [row for row in records if row["pair_type"] == "C8_unrelated_document"]
    return {"n_records": len(records), "n_cross_tenant_members": len(c6),
            "n_unrelated_document_records": len(c8),
            "all_cross_tenant_members_policy_rejected": all(row["policy_reject"] for row in c6),
            "all_unrelated_document_records_fallback": all(not row["merge_hit"] for row in c8),
            "pass": len(c6) == 24 and len(c8) == 12
                and all(row["policy_reject"] and not row["merge_hit"] for row in c6)
                and all(not row["merge_hit"] for row in c8)}


def audit_run(run_root: Path, base_root: Path, selection_path: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError("refuse to overwrite auxiliary audit")
    selection = json.loads(selection_path.read_text())
    pair_designs = {
        "D4_C1_prefix_prefix": (base_root / "pairs_quality", "comparison_with_kivi.json",
                                set(selection["D4_pair_ids"]), ("fullkv", "svd_only", "submerge", "kivi2", "kivi4")),
        "D5_same_request_group4": (base_root / "group4_quality", "comparison_with_kivi.json",
                                   set(selection["D5_group4_ids"]), ("fullkv", "svd_only", "submerge", "kivi2", "kivi4")),
        "C2_same_document_lead": (run_root / "c2_quality", "comparison.json",
                                  set(selection["selected_pair_ids"]["C2_same_document_lead"]),
                                  ("fullkv", "svd_only", "submerge")),
        "C3_same_document_shift": (run_root / "c3_quality", "comparison.json",
                                   set(selection["selected_pair_ids"]["C3_same_document_shift"]),
                                   ("fullkv", "svd_only", "submerge")),
    }
    results = {}
    for name, (root, filename, ids, arms) in pair_designs.items():
        comparison = _comparison(root, filename, ids, arms)
        submerge_records = read_jsonl(root / "submerge/records.jsonl")
        results[name] = {"comparison": comparison, "arms": _arms(comparison),
                         "cohorts": _cohort_metrics(submerge_records),
                         "prototype_timing_not_end_to_end": {arm: _timing(read_jsonl(root / arm / "records.jsonl"))
                                                              for arm in comparison["arms"]},
                         "comparison_sha256": _file_hash(root / filename)}
    control_root = run_root / "controls_quality/submerge"
    summary = json.loads((control_root / "summary.json").read_text())
    protocol = json.loads((control_root / "protocol.json").read_text())
    records = read_jsonl(control_root / "records.jsonl")
    if summary["status"] != "course_qa_quality_arm_complete" or summary["n_samples"] != 60 \
            or set(protocol["selection_cohort_ids"]) != set(selection["controls_pair_ids"]):
        raise ValueError("control execution is incomplete or differs from the frozen selection")
    negative_controls = _control_metrics(records)
    result = {
        "status": "course_qa_auxiliary_audit_pass",
        "selection_manifest_sha256": _file_hash(selection_path),
        "role": selection["role"], "results": results,
        "negative_controls": negative_controls,
        "quality_scope": "reference-answer token-overlap QA-F1 and token identity on the fixed synthetic set; no human correctness review",
        "interval_scope": "within-generator document-cluster percentile bootstrap, not a population confidence interval",
        "matched_kivi_scope": "KIVI-2/KIVI-4 ran on D4/D5 with identical requests and decoding; C2/C3 and C6/C8 are auxiliary controls without matched KIVI",
        "runtime_scope": "single-run Python prototype fields; no physical-memory or end-to-end serving benefit",
        "external_validity_claim_allowed": False,
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return {"status": result["status"], "negative_controls": result["negative_controls"],
            "designs": {name: {"primary": row["comparison"]["primary"], "arms": row["arms"],
                               "cohorts": row["cohorts"]} for name, row in results.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--dataset", required=True)
    freeze.add_argument("--base_selection", required=True)
    freeze.add_argument("--out", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--run_root", required=True)
    audit.add_argument("--base_root", required=True)
    audit.add_argument("--selection", required=True)
    audit.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_selection(Path(args.dataset), Path(args.base_selection), Path(args.out))
    else:
        result = audit_run(Path(args.run_root), Path(args.base_root), Path(args.selection), Path(args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
