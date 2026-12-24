import pytest

from scripts.rev7_vllm_kv_budget_sweep import _parse_budgets, _sweep_summary


def _arm(status, tokens):
    return {"status": status, "error": None if status.endswith("pass") else "insufficient KV budget",
            "cache_metrics": {"gpu_kv_cache_tokens": tokens}}


def _case(budget, retained_status, pooled_status, retained_tokens=100, pooled_tokens=100):
    return {"budget_mib": budget,
            "arms": {"retained": _arm(retained_status, retained_tokens),
                     "pooled": _arm(pooled_status, pooled_tokens)},
            "comparison": {"status": "latent_pool_output_consistency_pass",
                           "raw_view_bytes_pooled_over_retained": 0.4375,
                           "raw_strided_span_bytes_pooled_over_retained": 0.9986}}


def test_budget_parser_is_descending_and_rejects_invalid_values():
    assert _parse_budgets("64,128,32,64") == [128, 64, 32]
    with pytest.raises(ValueError, match="positive"):
        _parse_budgets("64,0")


def test_sweep_preserves_failure_and_limits_capacity_claim():
    result = _sweep_summary([
        _case(64, "production_server_smoke_failed", "production_server_smoke_pass"),
        _case(32, "production_server_smoke_failed", "production_server_smoke_failed"),
    ])
    assert result["pool_only_success_budgets"] == [64]
    assert result["capacity_advantage_observed"] is True
    assert len(result["failure_details"]) == 2
    assert result["capacity_advantage_requires_task_quality_validation"] is True
    assert result["stable_capacity_improvement_claimed"] is False
    assert result["whole_card_memory_saving_claimed"] is False


def test_sweep_does_not_infer_capacity_from_view_ratio_alone():
    result = _sweep_summary([_case(128, "production_server_smoke_pass",
                                    "production_server_smoke_pass")])
    assert result["budgets_with_output_consistency"] == [128]
    assert result["capacity_advantage_observed"] is False
    assert result["capacity_differences"][0]["pooled_over_retained"] == 1.0
    assert result["capacity_differences"][0]["raw_view_bytes_pooled_over_retained"] == 0.4375
    assert result["capacity_differences"][0]["raw_strided_span_bytes_pooled_over_retained"] == 0.9986
