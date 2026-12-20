#!/usr/bin/env python
"""rev7 E13：离线风险关联分析，不拟合或修改 test 阈值。"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_e11_calibrate_evaluate import load_records
from submerge.analysis.risk_features import (FEATURES, bin_summaries, cluster_spearman_bootstrap,
                                             correlation_summary, pair_feature_row, quantile_edges)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: row.get(k) for k in fields} for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration_features", default="results_rev7/e11_calibration")
    parser.add_argument("--calibration_labels", default="results_rev7/e11_calibration_labels")
    parser.add_argument("--calibration_split", default="calibration")
    parser.add_argument("--evaluation_features", default="results_rev7/e11_test")
    parser.add_argument("--evaluation_labels", default="results_rev7/e11_test_labels")
    parser.add_argument("--evaluation_split", default="test")
    parser.add_argument("--out_dir", default="results_rev7/e13_risk_analysis")
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    calibration_raw = load_records(Path(args.calibration_features), Path(args.calibration_labels),
                                   args.calibration_split)
    evaluation_raw = load_records(Path(args.evaluation_features), Path(args.evaluation_labels),
                                  args.evaluation_split)
    calibration = [pair_feature_row(r) for r in calibration_raw]
    evaluation = [pair_feature_row(r) for r in evaluation_raw]
    edges = {feature: quantile_edges([r[feature] for r in calibration]) for feature in FEATURES}
    edges["input_length_mean"] = quantile_edges([r["input_length_mean"] for r in calibration])
    bins = {feature: bin_summaries(evaluation, feature, feature_edges)
            for feature, feature_edges in edges.items()}
    correlations = {feature: cluster_spearman_bootstrap(
        evaluation, feature, n_boot=args.n_boot, seed=args.seed) for feature in FEATURES}
    layers = sorted({int(layer) for rec in evaluation_raw for layer in rec["evidence_by_layer"]})
    by_layer = []
    for layer in layers:
        rows = []
        for raw, base in zip(evaluation_raw, evaluation):
            evidence = raw["evidence_by_layer"][str(layer)]
            row = dict(base)
            for feature in FEATURES:
                row[feature] = evidence[feature]
            rows.append(row)
        for feature in FEATURES:
            by_layer.append({"layer": layer, "feature": feature,
                             **correlation_summary(rows, feature)})
    by_type = []
    for pair_type in sorted({r["pair_type"] for r in evaluation}):
        rows = [r for r in evaluation if r["pair_type"] == pair_type]
        for feature in FEATURES:
            by_type.append({"pair_type": pair_type, "feature": feature,
                            "n_unsafe": sum(not r["safe"] for r in rows),
                            **correlation_summary(rows, feature)})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_bins = [row for rows in bins.values() for row in rows]
    _write_csv(out / "feature_bins.csv", all_bins,
               ["feature", "bin", "n", "feature_mean", "unsafe_rate",
                "merge_induced_loss_mean", "total_loss_mean"])
    _write_csv(out / "by_layer.csv", by_layer, ["layer", "feature", "spearman", "pearson", "n"])
    _write_csv(out / "by_pair_type.csv", by_type,
               ["pair_type", "feature", "n_unsafe", "spearman", "pearson", "n"])
    summary = {
        "status": "descriptive_risk_analysis_complete",
        "risk_semantics": "association only; not an attention-error theorem bound or causal risk model",
        "test_tuning_allowed": False,
        "calibration_usage": "quantile edges only; no threshold or model fitted on evaluation data",
        "calibration_split": args.calibration_split, "evaluation_split": args.evaluation_split,
        "n_calibration": len(calibration), "n_evaluation": len(evaluation),
        "n_layers": len(layers), "quantile_edges": edges,
        "pair_correlations": correlations,
        "by_layer_note": "layer rows are descriptive; pair-level bootstrap is the uncertainty unit, not independent layer samples",
        "input_sha256": {
            "calibration_features": hashlib.sha256((Path(args.calibration_features) / "predictions.jsonl").read_bytes()).hexdigest(),
            "calibration_labels": hashlib.sha256((Path(args.calibration_labels) / "labels.jsonl").read_bytes()).hexdigest(),
            "evaluation_features": hashlib.sha256((Path(args.evaluation_features) / "predictions.jsonl").read_bytes()).hexdigest(),
            "evaluation_labels": hashlib.sha256((Path(args.evaluation_labels) / "labels.jsonl").read_bytes()).hexdigest(),
        },
        "n_boot": args.n_boot, "seed": args.seed,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "n_evaluation": len(evaluation),
                      "pair_correlations": correlations}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
