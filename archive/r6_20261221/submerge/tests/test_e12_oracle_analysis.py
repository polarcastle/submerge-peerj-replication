from scripts.rev7_e12_oracle_analyze import _gate_attribution


def _row(merge_loss, total_loss, quality_svd):
    return {"status": "e12_single_layer_intervention", "merge_induced_loss": merge_loss,
            "total_loss_vs_fullkv": total_loss, "quality_svd_only": quality_svd}


def test_gate_attribution_separates_merge_error_from_svd_floor():
    rows = [_row(0.0, 0.0, 1.0), _row(0.0, 0.1, 0.9),
            _row(0.1, 0.3, 0.8), _row(0.03, 0.01, 1.0),
            {"status": "policy_rejected", "safe_layer": False}]
    result = _gate_attribution(rows, 0.02, 0.05)
    assert result["n_measured"] == 4
    assert result["n_policy_rejected"] == 1
    assert result["n_merge_ok"] == 2
    assert result["n_total_ok"] == 2
    assert result["n_safe"] == 1
    assert result["n_merge_ok_total_exceeds"] == 1
    assert result["n_merge_exceeds_total_ok"] == 1
    assert result["n_both_exceeds"] == 1
    assert result["n_svd_below_total_floor"] == 2
    assert result["svd_viable_subset"] == {
        "n": 2, "n_safe": 1, "n_merge_exceeds": 1, "n_merge_ok_total_exceeds": 0,
    }
    assert "not joint-layer safety" in result["semantics"]
