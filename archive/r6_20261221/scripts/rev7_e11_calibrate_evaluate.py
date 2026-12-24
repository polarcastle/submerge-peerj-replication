#!/usr/bin/env python
"""rev7 E11：calibration 冻结阈值，并在指定 held-out 集合统一评估。"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.criterion_metrics import (calibrate_two_min_thresholds, decision_metrics,
                                                 mcnemar_exact, paired_cluster_bootstrap,
                                                 pr_auc, roc_auc)
from submerge.merge.merger import calibrate_tau
from submerge.merge.rc_psm import calibrate_dual_thresholds


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_records(feature_dir: Path, label_dir: Path, expected_split: str) -> list[dict]:
    label_summary = json.loads((label_dir / "summary.json").read_text())
    if "same Cohort" not in label_summary.get("independent_svd_protocol", ""):
        raise ValueError(f"labels are not from the aligned Cohort protocol: {label_dir}")
    features = {r["pair_id"]: r for r in _read_jsonl(feature_dir / "predictions.jsonl")
                if r["status"] == "features_ok"}
    records = []
    for label in _read_jsonl(label_dir / "labels.jsonl"):
        if label["safe"] is None:
            continue
        pred = features[label["pair_id"]]
        if pred.get("split", label["split"]) != expected_split or label["split"] != expected_split:
            raise ValueError("unexpected split")
        records.append({**pred, **label, "source_group_ids": pred["source_group_ids"],
                        "policy_reject": pred["decision"] == "reject_isolation_policy"})
    if not records:
        raise ValueError("no aligned labeled records")
    return records


def calibrate(records: list[dict], max_fmr: float) -> dict:
    configs = {}
    for name, field in (("embedding_prompt", "embedding_prompt"),
                        ("embedding_question", "embedding_question"),
                        ("aligned_key_cosine", "aligned_key_cosine"),
                        ("principal_angle", "similarity"),
                        ("residual_only", "projection_residual"),
                        ("exact_prefix", "common_prefix_fraction")):
            scores = [-r[field] if name == "residual_only" else r[field] for r in records]
            if any(x is None for x in scores):
                raise ValueError(f"missing score for {name}")
            configs[name] = calibrate_tau(scores, [int(r["safe"]) for r in records], max_fmr)
            configs[name]["score_field"] = field
    two = calibrate_two_min_thresholds(records, "embedding_prompt", "similarity", max_fmr)
    configs["rev6_two_stage"] = {"tau_embedding": two["tau_a"], "tau_similarity": two["tau_b"],
                                  "calibration": two}
    samples = [{"similarity": r["similarity"],
                "projection_residual": r["projection_residual"], "safe": r["safe"],
                "quality_loss": r["merge_induced_loss"]} for r in records]
    configs["rc_psm"] = calibrate_dual_thresholds(samples, max_fmr=max_fmr)
    configs["oracle"] = {"deployable": False}
    return configs


def accept(method: str, rec: dict, config: dict) -> bool:
    if rec["policy_reject"]:
        return False
    if method == "oracle":
        return bool(rec["safe"])
    if method == "rev6_two_stage":
        return bool(rec["embedding_prompt"] >= config["tau_embedding"]
                    and rec["similarity"] >= config["tau_similarity"])
    if method == "rc_psm":
        return bool(rec["similarity"] >= config["tau_s"]
                    and rec["projection_residual"] <= config["tau_rho"])
    score = rec[config["score_field"]]
    if method == "residual_only":
        score = -score
    return bool(score >= config["tau"])


def evaluate(records: list[dict], configs: dict) -> tuple[list[dict], list[dict]]:
    decision_rows = []
    for rec in records:
        row = {"pair_id": rec["pair_id"], "pair_type": rec["pair_type"],
               "source_group_ids": rec["source_group_ids"], "safe": rec["safe"],
               "policy_reject": rec["policy_reject"]}
        for method, config in configs.items():
            row[method] = accept(method, rec, config)
        decision_rows.append(row)
    metrics = []
    for method in configs:
        accepted = [r[method] for r in decision_rows]
        result = {"method": method, **decision_metrics([r["safe"] for r in records], accepted)}
        quality = [r["merge_induced_loss"] for r, a in zip(records, accepted) if a]
        total = [r["total_loss_vs_fullkv"] for r, a in zip(records, accepted) if a]
        result["accepted_merge_induced_loss_mean"] = sum(quality) / len(quality) if quality else None
        result["accepted_total_loss_mean"] = sum(total) / len(total) if total else None
        metrics.append(result)
    return decision_rows, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration_features", required=True)
    parser.add_argument("--calibration_labels", required=True)
    parser.add_argument("--evaluation_features", required=True)
    parser.add_argument("--evaluation_labels", required=True)
    parser.add_argument("--calibration_split", default="calibration")
    parser.add_argument("--evaluation_split", default="development")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--frozen_thresholds", default=None)
    parser.add_argument("--max_fmr", type=float, default=0.01)
    parser.add_argument("--allow_test", action="store_true")
    args = parser.parse_args()
    if args.evaluation_split == "test" and (not args.allow_test or not args.frozen_thresholds):
        raise SystemExit("test evaluation requires --allow_test and --frozen_thresholds")
    calibration = load_records(Path(args.calibration_features), Path(args.calibration_labels),
                               args.calibration_split)
    evaluation = load_records(Path(args.evaluation_features), Path(args.evaluation_labels),
                              args.evaluation_split)
    calibration_ids = sorted(r["pair_id"] for r in calibration)
    evaluation_ids = sorted(r["pair_id"] for r in evaluation)
    calibration_hash = hashlib.sha256(json.dumps(calibration_ids).encode()).hexdigest()
    if args.frozen_thresholds:
        frozen_input = json.loads(Path(args.frozen_thresholds).read_text())
        if frozen_input["calibration_pair_ids_sha256"] != calibration_hash:
            raise SystemExit("frozen thresholds were calibrated on a different pair set")
        configs = frozen_input["configs"]
    else:
        configs = calibrate(calibration, args.max_fmr)
    decisions, metrics = evaluate(evaluation, configs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "frozen_from_calibration",
        "source_frozen_thresholds": args.frozen_thresholds,
        "max_fmr": args.max_fmr, "configs": configs,
        "calibration_pair_ids_sha256": hashlib.sha256(
            json.dumps(calibration_ids).encode()).hexdigest(),
        "evaluation_pair_ids_sha256": hashlib.sha256(json.dumps(evaluation_ids).encode()).hexdigest(),
        "evaluation_split": args.evaluation_split,
        "test_tuning_allowed": False,
    }
    (out / "frozen_thresholds.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (out / "decisions.jsonl").open("w", encoding="utf-8") as f:
        for row in decisions:
            f.write(json.dumps(row) + "\n")
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    by_type = defaultdict(list)
    for rec, row in zip(evaluation, decisions):
        by_type[rec["pair_type"]].append((rec, row))
    type_rows = []
    for pair_type in sorted(by_type):
        rows = by_type[pair_type]
        for method in configs:
            type_rows.append({"pair_type": pair_type, "method": method,
                              **decision_metrics([x[0]["safe"] for x in rows],
                                                 [x[1][method] for x in rows])})
    with (out / "metrics_by_type.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(type_rows[0]))
        writer.writeheader()
        writer.writerows(type_rows)

    reference = [r["rev6_two_stage"] for r in decisions]
    candidate = [r["rc_psm"] for r in decisions]
    bootstrap = paired_cluster_bootstrap(evaluation, reference, candidate, n_boot=1000, seed=42)
    bootstrap["mcnemar_rc_psm_vs_rev6_two_stage"] = mcnemar_exact(
        [r["safe"] for r in evaluation], reference, candidate)
    (out / "bootstrap.json").write_text(json.dumps(bootstrap, indent=2) + "\n")
    raw_diagnostics = {}
    for name, field, sign in (("principal_angle", "similarity", 1),
                              ("projection_residual", "projection_residual", -1),
                              ("aligned_key_cosine", "aligned_key_cosine", 1),
                              ("embedding_prompt", "embedding_prompt", 1),
                              ("embedding_question", "embedding_question", 1),
                              ("exact_prefix", "common_prefix_fraction", 1)):
        scores = [sign * r[field] for r in evaluation]
        safe = [r["safe"] for r in evaluation]
        raw_diagnostics[name] = {"pr_auc": pr_auc(scores, safe), "roc_auc": roc_auc(scores, safe)}
    in_sample = calibration_ids == evaluation_ids
    summary = {
        "status": ("in_sample_pipeline_smoke" if in_sample else
                   ("held_out_diagnostic" if args.evaluation_split != "test"
                    else "frozen_test_evaluation")),
        "in_sample_calibration_and_evaluation": in_sample,
        "n_calibration": len(calibration), "n_evaluation": len(evaluation),
        "n_safe_evaluation": sum(r["safe"] for r in evaluation),
        "n_unsafe_evaluation": sum(not r["safe"] for r in evaluation),
        "formal_400_400_gate_satisfied": bool(sum(r["safe"] for r in evaluation) >= 400
                                               and sum(not r["safe"] for r in evaluation) >= 400),
        "metrics": metrics, "raw_score_diagnostics": raw_diagnostics,
        "rc_psm_vs_rev6_two_stage": bootstrap,
        "test_tuning_allowed": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
