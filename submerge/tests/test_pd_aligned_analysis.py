import pytest

from scripts.rev7_pd_aligned_analysis import (analyze, analyze_native_pair,
                                               analyze_packed, reduction)


def summary(native_bytes, *, dense=None, exact=True):
    return {"n_rounds": 2, "outputs_stable": True,
            "native_output_match_all": exact,
            "total_payload_bytes": {"mean": native_bytes},
            "dense_reference_bytes_all": [dense],
            "latent_transfer_exact_all": True}


def test_aligned_reduction_uses_nixl_plus_control_payload():
    native = summary(1000, dense=None)
    compressed = summary(800, dense=0)
    result = reduction(native, compressed)
    assert result["saved_bytes"] == 200
    assert result["reduction_fraction"] == pytest.approx(0.2)
    output = analyze(native, summary(900, dense=None), compressed)
    assert output["status"] == "pd_aligned_analysis_pass"
    assert output["physical_memory_saving_claimed"] is False
    compressed["native_output_match_all"] = False
    assert analyze(native, summary(900, dense=None), compressed)["status"] == \
        "pd_aligned_analysis_failed"


def test_packed_analysis_uses_same_transport_independent_control():
    cohort = {"status": "packed_cohort_pd_repeat_complete",
              "outputs_stable_and_match_native": True,
              "total_payload_bytes": {"mean": 900},
              "logical_total_bytes": {"mean": 850}}
    independent = {"status": "packed_cohort_pd_repeat_complete",
                   "outputs_stable_and_match_native": True,
                   "total_payload_bytes": {"mean": 1000},
                   "logical_total_bytes": {"mean": 1000}}
    result = analyze_packed(cohort, independent)
    assert result["status"] == "packed_same_transport_analysis_pass"
    assert result["same_transport_incremental_sharing"]["reduction_fraction"] == \
        pytest.approx(0.1)
    native = {"status": "native_pair_pd_repeat_complete",
              "outputs_stable_and_match_native": True,
              "total_payload_bytes": {"mean": 2000}, "n_independent_process_pairs": 10}
    pair_result = analyze_native_pair(native, cohort, independent)
    assert pair_result["status"] == "native_pair_cohort_analysis_pass"
    assert pair_result["cohort_vs_native_full_kv_pair"]["reduction_fraction"] == \
        pytest.approx(0.55)


def test_partial_prefix_reports_positive_transfer_and_local_hits():
    native = summary(1000, dense=None)
    compressed = summary(800, dense=0)
    prefix = summary(700, dense=None)
    prefix["nixl_bytes"] = {"mean": 700}
    prefix["consumer_local_hits"] = {"mean": 1152}
    result = analyze(native, summary(900, dense=None), compressed, prefix)
    assert result["status"] == "pd_aligned_analysis_pass"
    assert result["exact_prefix_zero_transfer_observed"] is False
    assert result["prefix_transfer_comparison"]["reduction_fraction"] == pytest.approx(0.3)
