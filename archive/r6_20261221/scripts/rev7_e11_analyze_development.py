#!/usr/bin/env python
"""分析 rev7 development 试点的标签覆盖与原始判据，不执行阈值调参或 test。"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.criterion_metrics import pr_auc, roc_auc, source_group_clusters


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _mean(values):
    values = [x for x in values if x is not None]
    return sum(values) / len(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_dir", default="results_rev7/e11_development")
    parser.add_argument("--label_dir", default="results_rev7/e11_development_labels")
    parser.add_argument("--out_dir", default="results_rev7/e11_development/analysis")
    args = parser.parse_args()
    feature_dir, label_dir, out = Path(args.feature_dir), Path(args.label_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictions = {r["pair_id"]: r for r in _read_jsonl(feature_dir / "predictions.jsonl")
                   if r["status"] == "features_ok"}
    labels = [r for r in _read_jsonl(label_dir / "labels.jsonl") if r["safe"] is not None]
    label_summary = json.loads((label_dir / "summary.json").read_text())
    feature_summary = json.loads((feature_dir / "summary.json").read_text())
    records = []
    for label in labels:
        pred = predictions[label["pair_id"]]
        records.append({"pair_id": label["pair_id"], "pair_type": label["pair_type"],
                        "source_group_ids": pred["source_group_ids"], "safe": label["safe"],
                        "similarity": pred["similarity"],
                        "negative_projection_residual": -pred["projection_residual"],
                        "aligned_key_cosine": pred["aligned_key_cosine"],
                        "embedding_prompt": pred["embedding_prompt"],
                        "embedding_question": pred["embedding_question"],
                        "merge_induced_loss": label["merge_induced_loss"],
                        "total_loss_vs_fullkv": label["total_loss_vs_fullkv"]})
    if not records:
        raise SystemExit("no valid labeled development records")

    score_names = ["similarity", "negative_projection_residual", "aligned_key_cosine",
                   "embedding_prompt", "embedding_question"]
    diagnostics = {}
    for name in score_names:
        values = [r[name] for r in records if r[name] is not None]
        safe = [r["safe"] for r in records if r[name] is not None]
        diagnostics[name] = {"n": len(values), "pr_auc": pr_auc(values, safe),
                             "roc_auc": roc_auc(values, safe),
                             "safe_mean": _mean([v for v, s in zip(values, safe) if s]),
                             "unsafe_mean": _mean([v for v, s in zip(values, safe) if not s])}

    grouped = defaultdict(list)
    for rec in records:
        grouped[rec["pair_type"]].append(rec)
    rows = []
    for pair_type in sorted(grouped):
        group = grouped[pair_type]
        row = {"pair_type": pair_type, "n": len(group),
               "n_safe": sum(r["safe"] for r in group),
               "n_unsafe": sum(not r["safe"] for r in group),
               "merge_induced_loss_mean": _mean([r["merge_induced_loss"] for r in group]),
               "total_loss_vs_fullkv_mean": _mean([r["total_loss_vs_fullkv"] for r in group])}
        for name in score_names:
            row[f"{name}_safe_mean"] = _mean([r[name] for r in group if r["safe"]])
            row[f"{name}_unsafe_mean"] = _mean([r[name] for r in group if not r["safe"]])
        rows.append(row)
    with (out / "label_coverage_by_type.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    independent = _read_jsonl(label_dir / "independent_outputs.jsonl")
    independent_cohort_path = label_dir / "independent_svd_cohort.jsonl"
    independent_cohort = _read_jsonl(independent_cohort_path) if independent_cohort_path.exists() else []
    independent_cohort_decode = [r for r in independent_cohort if r.get("phase") == "decode"]
    independent_cohort_prefill = [r for r in independent_cohort if r.get("phase") == "prefill"]
    reference = _read_jsonl(label_dir / "reference_merge.jsonl")
    prefill = [r for r in reference if r.get("phase") == "prefill"]
    decode = [r for r in reference if r.get("phase") == "decode"]
    result = {
        "status": "development_diagnostic_only_not_calibrated_not_test",
        "n_labeled": len(records), "n_safe": sum(r["safe"] for r in records),
        "n_unsafe": sum(not r["safe"] for r in records),
        "n_source_components": len(set(source_group_clusters(records).values())),
        "labels_by_type": {row["pair_type"]: {"n_safe": row["n_safe"],
                                               "n_unsafe": row["n_unsafe"]}
                           for row in rows},
        "raw_score_diagnostics": diagnostics,
        "quality_budgets": {"merge_induced": label_summary["quality_budget"],
                            "total_vs_fullkv": label_summary["total_quality_budget"],
                            "status": label_summary["quality_budget_status"]},
        "feature_measured_cost": {**feature_summary["measured_cost"],
            "pair_evaluation_ms_total": sum(
                (r.get("latency_by_stage") or {}).get("pair_evaluation_ms") or 0.0
                for r in predictions.values())},
        "label_component_cost": {
            "n_independent_output_records": len(independent) + len(independent_cohort_decode),
            "fullkv_ttft_ms_total": sum(r["ttft_ms"] for r in independent),
            "independent_svd_prefill_ms_total": sum(
                r["decision_overhead"]["prefill_ms"] for r in independent_cohort_prefill),
            "n_reference_prefill_records": len(prefill),
            "reference_prefill_ms_total": sum(r["decision_overhead"]["prefill_ms"] for r in prefill),
            "n_reference_decode_records": len(decode),
            "reference_reconstruct_ms_total": sum(r.get("reconstruct_overhead_ms") or 0.0 for r in decode),
            "max_label_peak_memory_mib": max(
                [r["peak_mem_mib"] for r in independent + independent_cohort_decode + decode] or [0.0]),
        },
        "formal_test_started": False,
        "formal_400_400_gate_satisfied": bool(sum(r["safe"] for r in records) >= 400
                                               and sum(not r["safe"] for r in records) >= 400),
        "note": "Development AUC is diagnostic only; no threshold is selected here and no test pair is evaluated.",
    }
    (out / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
