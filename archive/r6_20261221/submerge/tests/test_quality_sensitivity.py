import pytest

from scripts.rev7_quality_sensitivity import sensitivity


def _comparison(deltas):
    return {"records": [{"sample_id": f"s{i}", "task": "task",
                         "continuous_task_score_delta": value,
                         "continuous_quality_vs_fullkv": 0.5,
                         "continuous_exact_token_match": value == 0,
                         "release_task_score_delta": value,
                         "release_quality_vs_fullkv": 0.5,
                         "release_exact_token_match": value == 0}
                        for i, value in enumerate(deltas)]}


def test_quality_sensitivity_reports_direction_and_leave_one_out():
    result = sensitivity(_comparison([0.5, 0.25, -0.25, 0.0]))["arms"]["continuous"]
    assert result["improved"] == 2 and result["degraded"] == 1 and result["unchanged"] == 1
    assert result["top_three_positive_delta_share_of_net_delta"] == 1.5
    assert result["top_three_positive_delta_share_of_gross_positive"] == 1.0
    assert result["leave_one_out_task_score_delta_mean_range"] == [0.0, 0.25]


def test_quality_sensitivity_does_not_invert_net_negative_interpretation():
    result = sensitivity(_comparison([-0.5, 0.25]))["arms"]["continuous"]
    assert result["net_task_score_delta"] < 0
    assert result["top_three_positive_delta_share_of_net_delta"] is None
    assert result["top_three_positive_delta_share_of_gross_positive"] == 1.0
    with pytest.raises(ValueError, match="paired records"):
        sensitivity({"records": []})
