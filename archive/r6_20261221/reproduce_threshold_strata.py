#!/usr/bin/env python3
"""Recompute stratified threshold metrics from the released candidate records."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "evidence" / "threshold_transfer" / "samples_20docs.jsonl"
THRESHOLDS = (0.90, 0.997)
Z95 = 1.959963984540054


def document(request_id):
    return request_id.split("__", 1)[0]


def task(request_id):
    return "gov_report" if document(request_id).startswith("gov") else "qasper"


def variant(request_id):
    return request_id.split("__", 1)[1]


def load_pairs(path):
    pairs = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        assert record["input_len"] == 512
        for candidate in record.get("merge_candidates") or []:
            rid = record["request_id"]
            mid = candidate["master_id"]
            pairs.append({
                "document": document(rid),
                "master_document": document(mid),
                "task": task(rid),
                "variant": variant(rid),
                "same_document": document(rid) == document(mid),
                "score": float(candidate["s_bar"]),
            })
    return pairs


def wilson(successes, total):
    if not total:
        return None
    proportion = successes / total
    denominator = 1 + Z95 * Z95 / total
    center = (proportion + Z95 * Z95 / (2 * total)) / denominator
    margin = Z95 * math.sqrt(proportion * (1 - proportion) / total + Z95 * Z95 / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def metrics(pairs, tau):
    tp = sum(p["same_document"] and p["score"] >= tau for p in pairs)
    fn = sum(p["same_document"] and p["score"] < tau for p in pairs)
    fp = sum(not p["same_document"] and p["score"] >= tau for p in pairs)
    tn = sum(not p["same_document"] and p["score"] < tau for p in pairs)
    precision_denominator = tp + fp
    return {
        "n_pairs": len(pairs),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "recall_wilson95": wilson(tp, tp + fn),
        "precision": tp / precision_denominator if precision_denominator else None,
        "precision_wilson95": wilson(tp, precision_denominator),
        "false_merge_rate": fp / (fp + tn) if fp + tn else None,
        "false_merge_rate_wilson95": wilson(fp, fp + tn),
    }


def grouped_metrics(pairs, key, tau):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair[key]].append(pair)
    return {name: metrics(group, tau) for name, group in sorted(groups.items())}


def calibrate_on_training(pairs, max_fmr=0.01):
    feasible = []
    for tau in sorted({p["score"] for p in pairs}):
        row = metrics(pairs, tau)
        if row["false_merge_rate"] is not None and row["false_merge_rate"] <= max_fmr:
            feasible.append((tau, row))
    if not feasible:
        return 1.000001
    return min(tau for tau, _ in feasible)


def leave_one_document_out(pairs):
    folds = []
    pooled = []
    for held_out in sorted({p["document"] for p in pairs}):
        training = [p for p in pairs if held_out not in {p["document"], p["master_document"]}]
        testing = [p for p in pairs if p["document"] == held_out]
        tau = calibrate_on_training(training)
        decisions = [dict(p, accepted=p["score"] >= tau) for p in testing]
        row = metrics(testing, tau)
        pooled.extend(dict(p, score=float(p["accepted"])) for p in decisions)
        folds.append({
            "held_out_document": held_out,
            "tau": tau,
            "n_training_pairs": len(training),
            "n_testing_pairs": len(testing),
            "testing": row,
        })
    overall = metrics(pooled, 0.5)
    assert len(folds) == 20
    assert sum(fold["n_testing_pairs"] for fold in folds) == 900
    return {
        "protocol": "Leave one source document out. Training excludes every pair touching that document at either endpoint. Testing uses each pair exactly once by incoming-request document. The minimum feasible threshold is selected with training FMR <= 0.01.",
        "n_folds": len(folds),
        "overall": overall,
        "folds": folds,
    }


def build(path=RECORDS):
    pairs = load_pairs(path)
    assert len(pairs) == 900
    assert sum(p["same_document"] for p in pairs) == 60
    assert len({p["document"] for p in pairs}) == 20
    result = {
        "source": "evidence/threshold_transfer/samples_20docs.jsonl",
        "n_documents": 20,
        "n_pairs": 900,
        "input_tokens": 512,
        "calibration_separation": "tau=0.997 was inherited from earlier synthetic-workload calibration; the 20-document set is a replay evaluation set",
        "window_selection": "the observed 0.70-0.90 full-recall/zero-cross window is descriptive and post hoc for this set",
        "thresholds": {},
    }
    for tau in THRESHOLDS:
        label = f"{tau:.3f}"
        result["thresholds"][label] = {
            "overall": metrics(pairs, tau),
            "by_task": grouped_metrics(pairs, "task", tau),
            "by_candidate_variant": grouped_metrics(pairs, "variant", tau),
            "by_document": grouped_metrics(pairs, "document", tau),
            "by_input_length": {"512": metrics(pairs, tau)},
        }
    result["document_holdout"] = leave_one_document_out(pairs)
    assert result["thresholds"]["0.900"]["overall"]["TP"] == 60
    assert result["thresholds"]["0.900"]["overall"]["FP"] == 0
    assert result["thresholds"]["0.997"]["overall"]["TP"] == 5
    assert result["thresholds"]["0.997"]["overall"]["FP"] == 0
    result["limitations"] = [
        "All candidates use 512-token inputs; no cross-length stratified estimate is available.",
        "Candidate variants are constructed from LongBench documents and are not natural traffic.",
        "Intervals treat candidate pairs as observations and do not remove dependence within documents.",
        "The candidate records do not provide a counterfactual all-independent byte baseline; no actual storage saving is inferred at either threshold.",
    ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = build()
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    for label, rows in result["thresholds"].items():
        overall = rows["overall"]
        print(f"tau={label}: TP={overall['TP']} FN={overall['FN']} FP={overall['FP']} TN={overall['TN']}")
        for task_name, row in rows["by_task"].items():
            print(f"  {task_name}: recall={row['recall']}, precision={row['precision']}, FMR={row['false_merge_rate']}")
    holdout = result["document_holdout"]["overall"]
    tau_values = [fold["tau"] for fold in result["document_holdout"]["folds"]]
    print(f"leave-one-document-out: recall={holdout['recall']}, FMR={holdout['false_merge_rate']}, "
          f"tau range=[{min(tau_values)}, {max(tau_values)}]")
    print("threshold-stratified and document-holdout reproduction: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
