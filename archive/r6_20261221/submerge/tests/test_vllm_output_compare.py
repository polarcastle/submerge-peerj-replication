import pytest

from scripts.rev7_vllm_submerge_output_compare import compare_outputs


def _summaries():
    common = {"prompt_token_counts": [2, 2], "generated_token_counts": [2, 2],
              "registry_manifest": ["same"]}
    independent = {**common, "status": "submerge_multi_independent_smoke_pass",
                   "output_texts": ["alpha beta", "gamma"]}
    cohort = {**common, "status": "submerge_cohort_smoke_pass",
              "output_texts": ["alpha beta", "gamma"]}
    return independent, cohort


def test_output_compare_uses_independent_svd_reference():
    independent, cohort = _summaries()
    result = compare_outputs(independent, cohort)
    assert result["token_f1_mean"] == 1.0
    assert result["exact_match_rate"] == 1.0
    assert result["reference"] == "independent_svd"
    assert result["goodput_evaluated"] is False
    cohort["output_texts"] = ["alpha delta", "gamma"]
    result = compare_outputs(independent, cohort)
    assert result["exact_match_rate"] == 0.5
    assert 0.0 <= result["token_f1_mean"] < 1.0


def test_output_compare_includes_logical_storage_without_physical_claim():
    independent, cohort = _summaries()
    for summary, role in ((independent, "independent_svd"), (cohort, "cohort_member")):
        summary["state_records"] = [{"layer": {
            "layer_idx": 3, "content_hash": "member", "compressed_bytes": 200,
            "role": role, "merge": {"score": 0.95} if role == "cohort_member" else None,
        }}]
    result = compare_outputs(independent, cohort)
    storage = result["storage_comparison"]
    assert storage["logical_cohort_over_independent"] == 1.0
    assert storage["logical_savings_fraction"] == 0.0
    assert storage["physical_memory_saving_claimed"] is False


def test_output_compare_rejects_protocol_mismatch():
    independent, cohort = _summaries()
    cohort["generated_token_counts"] = [2, 1]
    with pytest.raises(ValueError, match="protocol mismatch"):
        compare_outputs(independent, cohort)
