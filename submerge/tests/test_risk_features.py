import pytest

from submerge.analysis.risk_features import (assign_bins, cluster_spearman_bootstrap,
                                             pair_feature_row, quantile_edges)


def _record(index):
    return {
        "pair_id": f"p{index}", "pair_type": "H1", "source_group_ids": [f"g{index % 2}"],
        "merge_induced_loss": index / 10, "total_loss_vs_fullkv": index / 5,
        "safe": index % 2 == 0, "input_lengths": [100, 200],
        "evidence_by_layer": {
            "3": {"similarity": 0.9, "projection_residual": 0.2, "spectral_gap": 0.1},
            "7": {"similarity": 0.8, "projection_residual": 0.4, "spectral_gap": 0.2},
        },
    }


def test_pair_feature_row_computes_pair_means():
    row = pair_feature_row(_record(1))
    assert row["similarity"] == pytest.approx(0.85)
    assert row["projection_residual"] == pytest.approx(0.3)
    assert row["spectral_gap"] == pytest.approx(0.15)
    assert row["input_length_mean"] == 150
    assert row["merge_induced_loss"] == 0.1


def test_quantile_edges_and_bin_assignment():
    edges = quantile_edges([1, 2, 3, 4])
    assert edges == [1.75, 2.5, 3.25]
    assert assign_bins([1, 2, 3, 4, 5], edges) == [0, 1, 2, 3, 3]


def test_cluster_spearman_bootstrap_detects_monotonic_association():
    rows = [_record(i) for i in range(1, 7)]
    result = cluster_spearman_bootstrap(rows, "merge_induced_loss", n_boot=100, seed=1)
    assert result["observed"] == pytest.approx(1.0)
    assert result["n_clusters"] == 2
    assert result["n_valid"] > 0
