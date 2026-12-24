#!/usr/bin/env python
"""Analyze matched CourseQA quality arms or create aligned reference labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.course_qa import build_paired_rows, paired_summary, stratified_summary
from submerge.analysis.eta_sweep import token_f1
from submerge.eval.hardmerge_runner import load_hardmerge
from submerge.workloads.course_qa import read_jsonl


def _read_arm(root: Path, arm: str) -> tuple[dict, dict, list[dict]]:
    directory = root / arm
    summary = json.loads((directory / "summary.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    if summary["status"] != "course_qa_quality_arm_complete" or summary["arm"] != arm:
        raise ValueError(f"incomplete CourseQA arm: {arm}")
    records = [row for row in read_jsonl(directory / "records.jsonl")
               if row.get("evaluated_for_selection", True)]
    return summary, protocol, records


def _deduplicate_pair_requests(rows: list[dict]) -> list[dict]:
    output = {}
    for row in sorted(rows, key=lambda item: (item["sample_id"], item["cohort_id"])):
        sample_id = row["sample_id"]
        if sample_id not in output:
            output[sample_id] = row
            continue
        previous = output[sample_id]
        for field in ("prompt_sha256", "output_token_ids", "req_bytes", "task_score"):
            if previous[field] != row[field]:
                raise ValueError(f"overlapping pair requests differ for {sample_id}: {field}")
    return list(output.values())


def compare(root: Path, out: Path, n_boot: int, seed: int, require_kivi: bool) -> dict:
    names = ["fullkv", "svd_only", "submerge"]
    if (root / "merge_reference" / "summary.json").is_file():
        names.append("merge_reference")
    if require_kivi or (root / "kivi2" / "summary.json").is_file():
        names.append("kivi2")
    if require_kivi or (root / "kivi4" / "summary.json").is_file():
        names.append("kivi4")
    loaded = {arm: _read_arm(root, arm) for arm in names}
    splits = {item[0]["split"] for item in loaded.values()}
    selections = {item[0]["selection"] for item in loaded.values()}
    if len(splits) != 1 or len(selections) != 1:
        raise ValueError("quality arms use different splits or selections")
    for arm, (_, protocol, _) in loaded.items():
        reference = loaded["fullkv"][1]
        for field in ("max_new_tokens", "decode_micro_batch", "decoding", "eta"):
            if protocol[field] != reference[field]:
                raise ValueError(f"protocol mismatch {arm}: {field}")
    records = {arm: item[2] for arm, item in loaded.items()}
    if next(iter(selections)) == "pairs":
        records = {arm: _deduplicate_pair_requests(rows) for arm, rows in records.items()}
    rows = build_paired_rows(records)
    result = {
        "status": "course_qa_quality_comparison_complete",
        "split": next(iter(splits)), "selection": next(iter(selections)),
        "n_samples": len(rows),
        "primary": paired_summary(rows, n_boot=n_boot, seed=seed),
        "stratified_exploratory": stratified_summary(rows),
        "arms": {},
        "formal": all(item[0]["formal"] for item in loaded.values()),
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "records": rows,
    }
    for arm in names:
        selected = records[arm]
        result["arms"][arm] = {
            "n": len(selected),
            "mean_qa_f1": sum(row["task_score"] for row in selected) / len(selected),
            "mean_exact_match": sum(row["exact_match"] for row in selected) / len(selected),
            "logical_bytes": sum(row["req_bytes"] for row in selected),
            "records_sha256": loaded[arm][0]["records_sha256"],
        }
    if out.exists():
        raise FileExistsError("refuse to overwrite CourseQA comparison")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def create_labels(root: Path, dataset: Path, out: Path) -> dict:
    arms = {arm: _read_arm(root, arm) for arm in ("fullkv", "svd_only", "merge_reference")}
    if any(item[0]["selection"] != "pairs" for item in arms.values()):
        raise ValueError("reference labels require pairs selection")
    split = arms["fullkv"][0]["split"]
    _, pairs = load_hardmerge(dataset)
    pair_by_id = {pair["pair_id"]: pair for pair in pairs}
    selected_ids = arms["fullkv"][1]["selection_cohort_ids"]
    expected = {pair_id for pair_id in selected_ids
                if pair_by_id[pair_id]["evaluation_scope"] != "isolation_only"}
    records = {arm: item[2] for arm, item in arms.items()}
    by_cohort = {arm: {} for arm in records}
    for arm, rows in records.items():
        for row in rows:
            by_cohort[arm].setdefault(row["cohort_id"], {})[row["sample_id"]] = row
    labels = []
    for pair_id in sorted(expected):
        try:
            merged_rows = by_cohort["merge_reference"][pair_id]
            members = [row for row in merged_rows.values() if row["merge_hit"]]
            if len(members) != 1:
                raise ValueError("forced reference must contain exactly one merged member")
            member_id = members[0]["sample_id"]
            full = by_cohort["fullkv"][pair_id][member_id]
            svd = by_cohort["svd_only"][pair_id][member_id]
            merged = merged_rows[member_id]
            quality_svd = token_f1(svd["output_text"], full["output_text"])
            quality_merge = token_f1(merged["output_text"], full["output_text"])
            induced = quality_svd - quality_merge
            total = 1.0 - quality_merge
            safe = bool(induced <= 0.02 and total <= 0.05)
            labels.append({"pair_id": pair_id, "split": split, "safe": safe,
                           "status": "aligned_reference_complete", "member_request_id": member_id,
                           "source_group_ids": merged["source_group_ids"],
                           "quality_fullkv": 1.0, "quality_svd_only": quality_svd,
                           "quality_reference_merge": quality_merge,
                           "merge_induced_loss": induced, "total_loss_vs_fullkv": total,
                           "quality_budget": 0.02, "total_quality_budget": 0.05,
                           "error": None})
        except (KeyError, ValueError) as exc:
            labels.append({"pair_id": pair_id, "split": split, "safe": None,
                           "status": "invalid_reference", "error": str(exc)})
    invalid = any(label["safe"] is None for label in labels)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite a non-empty label directory")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "labels.jsonl").open("w", encoding="utf-8") as handle:
        for label in labels:
            handle.write(json.dumps(label, ensure_ascii=False, sort_keys=True) + "\n")
    protocol = {"status": "course_qa_label_protocol_frozen", "split": split,
                "selection_pair_ids_sha256": hashlib.sha256(json.dumps(selected_ids).encode()).hexdigest(),
                "merge_induced_loss_max": 0.02, "total_loss_vs_fullkv_max": 0.05,
                "quality_definition": "normalized token-F1 against the same request's FullKV greedy output",
                "test_tuning_allowed": False,
                "source_records_sha256": {arm: arms[arm][0]["records_sha256"] for arm in arms}}
    (out / "label_protocol_frozen.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    summary = {"status": "course_qa_aligned_labels_invalid" if invalid else "course_qa_aligned_labels_complete",
               "split": split, "n_labels": len(labels),
               "n_invalid": sum(label["safe"] is None for label in labels),
               "n_safe": sum(label["safe"] is True for label in labels),
               "n_unsafe": sum(label["safe"] is False for label in labels),
               "formal_400_400_gate_satisfied": sum(label["safe"] is True for label in labels) >= 400
                   and sum(label["safe"] is False for label in labels) >= 400,
               "independent_svd_protocol": f"same Cohort, same prompts, greedy {arms['fullkv'][1]['max_new_tokens']}-token natural-EOS outputs",
               "test_tuning_allowed": False}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if invalid:
        raise ValueError("invalid reference labels were written but cannot be calibrated")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require_kivi", action="store_true")
    parser.add_argument("--labels_out", default=None)
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    if args.labels_out:
        if not args.dataset:
            raise SystemExit("label generation requires --dataset")
        create_labels(root, Path(args.dataset), Path(args.labels_out))
        return
    out = Path(args.out) if args.out else root / "comparison.json"
    result = compare(root, out, args.n_boot, args.seed, args.require_kivi)
    print(json.dumps({"status": result["status"], "n_samples": result["n_samples"],
                      "primary": result["primary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
