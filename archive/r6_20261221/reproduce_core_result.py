#!/usr/bin/env python3
"""Recompute the central Qasper task-score difference from released records."""
import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence" / "full_context_qasper_v7_comparison.json"
EXPECTED_DELTA = -0.13195923767136913
EXPECTED_CI95 = [-0.17706318365103793, -0.08929233137193104]
EXPECTED_EXACT_MATCH = 0.435
TRUNCATED_EVIDENCE = EVIDENCE.with_name("full_qasper_v1_comparison.json")


def direction_counts(data):
    rows = data["records"]
    deltas = [r["continuous_task_score_delta"] for r in rows]
    return {
        "down": sum(x < 0 for x in deltas),
        "same": sum(x == 0 for x in deltas),
        "up": sum(x > 0 for x in deltas),
        "double_zero": sum(x == 0 and r["full_task_score"] == 0
                           and r["continuous_task_score"] == 0
                           for x, r in zip(deltas, rows)),
        "exact": sum(bool(r["continuous_exact_token_match"]) for r in rows),
    }


def main() -> int:
    data = json.loads(EVIDENCE.read_text())
    records = data["records"]
    assert data["n_samples"] == len(records) == 200
    delta = sum(r["continuous_task_score_delta"] for r in records) / len(records)
    full = sum(r["full_task_score"] for r in records) / len(records)
    continuous = sum(r["continuous_task_score"] for r in records) / len(records)
    ci = data["paired_bootstrap"]["arms"]["continuous"]["task_score_delta"]["ci95"]
    exact = data["arm_metrics"]["continuous"]["exact_token_match_rate"]
    assert abs(delta - EXPECTED_DELTA) < 1e-12, delta
    assert abs((continuous - full) - delta) < 1e-12
    assert ci == EXPECTED_CI95, ci
    assert abs(exact - EXPECTED_EXACT_MATCH) < 1e-12, exact
    assert data["arm_metrics"]["release"]["mean_task_score_delta"] == delta
    full_counts = direction_counts(data)
    assert full_counts == {"down": 72, "same": 112, "up": 16, "double_zero": 78, "exact": 87}
    truncated = json.loads(TRUNCATED_EVIDENCE.read_text())
    assert truncated["n_samples"] == len(truncated["records"]) == 200
    truncated_counts = direction_counts(truncated)
    assert truncated_counts == {"down": 40, "same": 143, "up": 17, "double_zero": 105, "exact": 107}
    print(f"full-input down/same/up={full_counts['down']}/{full_counts['same']}/{full_counts['up']}; "
          f"double-zero={full_counts['double_zero']}; exact={full_counts['exact']}/200")
    print(f"truncated down/same/up={truncated_counts['down']}/{truncated_counts['same']}/{truncated_counts['up']}; "
          f"double-zero={truncated_counts['double_zero']}; exact={truncated_counts['exact']}/200")
    print(f"n={len(records)}")
    print(f"FullKV mean QA-F1={full:.6f}")
    print(f"continuous SVD mean QA-F1={continuous:.6f}")
    print(f"QA-F1 difference={delta:.6f}")
    print(f"paired-bootstrap 95% CI={ci}")
    print(f"continuous exact token match={exact:.3f}")
    print(f"release mean QA-F1 difference={delta:.6f}")
    print("core result reproduction: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
