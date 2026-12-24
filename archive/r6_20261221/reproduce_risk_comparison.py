#!/usr/bin/env python3
"""Recompute the frozen E11 test decisions, clustered intervals, and McNemar test."""
import argparse
import json
from pathlib import Path

from submerge.analysis.criterion_metrics import (decision_metrics, mcnemar_exact,
                                                 paired_cluster_bootstrap)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence" / "risk_comparison"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (DATA / "decisions.jsonl").read_text().splitlines() if line]
    assert len(rows) == 1233
    safe = [row["safe"] for row in rows]
    reference = [row["rev6_two_stage"] for row in rows]
    candidate = [row["rc_psm"] for row in rows]
    bootstrap = paired_cluster_bootstrap(rows, reference, candidate, n_boot=1000, seed=42)
    mcnemar = mcnemar_exact(safe, reference, candidate)
    expected_bootstrap = json.loads((DATA / "bootstrap.json").read_text())
    for key in ("safe_recall", "fmr"):
        assert bootstrap[key] == expected_bootstrap[key], key
    assert mcnemar == expected_bootstrap["mcnemar_rc_psm_vs_rev6_two_stage"]
    summary = json.loads((DATA / "summary.json").read_text())
    assert summary["in_sample_calibration_and_evaluation"] is False
    assert summary["n_safe_evaluation"] == sum(safe) == 298
    assert summary["n_unsafe_evaluation"] == len(safe) - sum(safe) == 935
    assert summary["formal_400_400_gate_satisfied"] is False
    metrics = {row["method"]: row for row in summary["metrics"]}
    for name, decisions in (("rev6_two_stage", reference), ("rc_psm", candidate)):
        actual = decision_metrics(safe, decisions)
        for key, value in actual.items():
            assert metrics[name][key] == value, (name, key)
    labels = json.loads((DATA / "labels_summary.json").read_text())
    assert labels["quality_budget"] == 0.02 and labels["total_quality_budget"] == 0.05
    result = {
        "status": "risk_comparison_reproduction_pass",
        "n_pairs": len(rows),
        "n_safe": sum(safe),
        "n_unsafe": len(safe) - sum(safe),
        "n_clusters": bootstrap["n_clusters"],
        "safety_rule": labels["safety_rule"],
        "formal_gate_satisfied": False,
        "safe_recall_difference": bootstrap["safe_recall"],
        "fmr_difference": bootstrap["fmr"],
        "mcnemar": mcnemar,
        "scope": "Frozen exploratory test comparison; the 400-safe/400-unsafe gate failed and no RC-PSM advantage is claimed",
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"n={len(rows)}, safe/unsafe=298/935, clusters={bootstrap['n_clusters']}")
    print(f"McNemar discordant={mcnemar['n_01_a_correct_only']}/{mcnemar['n_10_b_correct_only']}, "
          f"exact p={mcnemar['p_value_exact']:.9f}, correct difference={mcnemar['correct_difference_b_minus_a']:.9f}")
    print(f"safe-recall difference={bootstrap['safe_recall']['mean_difference']:.9f}, "
          f"cluster CI={bootstrap['safe_recall']['ci95']}")
    print(f"FMR difference={bootstrap['fmr']['mean_difference']:.9f}, cluster CI={bootstrap['fmr']['ci95']}")
    print("risk-comparison reproduction: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
