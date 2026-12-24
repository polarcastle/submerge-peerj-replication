"""rev7 E11 统计工具测试。"""
import pytest

from submerge.analysis.criterion_metrics import (calibrate_two_min_thresholds,
                                                 decision_metrics, mcnemar_exact,
                                                 paired_cluster_bootstrap, pr_auc,
                                                 roc_auc, source_group_clusters)


def test_decision_metrics_reconciliation():
    result = decision_metrics([True, True, False, False], [True, False, True, False])
    assert result["fmr"] == 0.5
    assert result["safe_recall"] == 0.5
    assert result["fallback_rate"] == 0.5
    assert result["n_accepted_safe"] + result["n_accepted_unsafe"] == result["n_accepted"]


def test_pr_and_roc_auc_handle_perfect_and_reversed_orders():
    safe = [True, True, False, False]
    assert pr_auc([0.9, 0.8, 0.2, 0.1], safe) == 1.0
    assert roc_auc([0.9, 0.8, 0.2, 0.1], safe) == 1.0
    assert roc_auc([0.1, 0.2, 0.8, 0.9], safe) == 0.0
    assert pr_auc([0.5, 0.5, 0.5, 0.5], safe) == 0.5


def test_source_group_clusters_connect_transitive_document_pairs():
    records = [
        {"pair_id": "p1", "source_group_ids": ["a", "b"]},
        {"pair_id": "p2", "source_group_ids": ["b", "c"]},
        {"pair_id": "p3", "source_group_ids": ["d"]},
    ]
    clusters = source_group_clusters(records)
    assert clusters["p1"] == clusters["p2"]
    assert clusters["p1"] != clusters["p3"]


def test_paired_cluster_bootstrap_is_seeded_and_reports_b_minus_a():
    records = []
    for group in ("a", "b", "c", "d"):
        for i in range(4):
            records.append({"pair_id": f"{group}_{i}", "source_group_ids": [group],
                            "safe": i < 2})
    a = [False] * len(records)
    b = [bool(r["safe"]) for r in records]
    first = paired_cluster_bootstrap(records, a, b, n_boot=100, seed=7)
    second = paired_cluster_bootstrap(records, a, b, n_boot=100, seed=7)
    assert first == second
    assert first["n_clusters"] == 4
    assert first["safe_recall"]["mean_difference"] == 1.0
    assert first["safe_recall"]["ci95"] == [1.0, 1.0]


def test_mcnemar_exact_counts_and_effect():
    result = mcnemar_exact([True, False, True, False], [True, True, False, False],
                           [True, False, True, True])
    assert result["n_01_a_correct_only"] == 1
    assert result["n_10_b_correct_only"] == 2
    assert result["p_value_exact"] == 1.0
    assert result["correct_difference_b_minus_a"] == 0.25


def test_two_min_threshold_calibration_matches_joint_decisions():
    samples = [
        {"a": 0.9, "b": 0.9, "safe": True},
        {"a": 0.8, "b": 0.8, "safe": True},
        {"a": 0.95, "b": 0.1, "safe": False},
        {"a": 0.1, "b": 0.95, "safe": False},
    ]
    result = calibrate_two_min_thresholds(samples, "a", "b", max_fmr=0.0)
    accepted = [s for s in samples if s["a"] >= result["tau_a"] and s["b"] >= result["tau_b"]]
    assert len(accepted) == result["n_accepted"] == 2
    assert result["safe_recall"] == 1.0 and result["fmr"] == 0.0


def test_two_min_threshold_calibration_can_reject_everything():
    samples = [{"a": 0.5, "b": 0.5, "safe": True},
               {"a": 0.5, "b": 0.5, "safe": False}]
    result = calibrate_two_min_thresholds(samples, "a", "b", max_fmr=0.0)
    accepted = [s for s in samples if s["a"] >= result["tau_a"] and s["b"] >= result["tau_b"]]
    assert accepted == [] and result["safe_recall"] == 0.0


def test_metrics_allow_empty_safe_or_unsafe_stratum():
    result = decision_metrics([True, True], [True, False])
    assert result["fmr"] is None
    assert result["safe_recall"] == 0.5
    with pytest.raises(ValueError):
        decision_metrics([], [])
