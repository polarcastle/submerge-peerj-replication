import hashlib
import json
from pathlib import Path

import pytest


EVIDENCE = Path(__file__).resolve().parents[2] / "evidence/course_qa_optimization"


def _load(name):
    return json.loads((EVIDENCE / name).read_text())


def test_packaged_development_improvement_is_paired_and_positive():
    result = _load("development_quality_comparison.json")
    primary = result["primary"]
    assert result["n_samples"] == 8
    assert primary["submerge_minus_svd_qa_f1"]["observed"] == 0.0
    assert primary["exact_token_match_vs_svd"] == 1.0
    assert primary["logical_saving_vs_svd"]["observed"] == pytest.approx(0.04976241558711891)
    assert primary["logical_saving_vs_svd"]["ci95"][0] > 0
    assert result["arms"]["svd_only"]["logical_bytes"] == 378785792
    assert result["arms"]["submerge"]["logical_bytes"] == 359936496


def test_packaged_vllm_evidence_preserves_storage_and_latency_directions():
    result = _load("vllm_comparison.json")
    storage = result["storage_comparison"]
    assert storage["independent_bytes"] == 103419904
    assert storage["cohort_bytes"] == 98134504
    assert storage["logical_savings_fraction"] == pytest.approx(0.051106216459067655)
    assert sum(storage["bytes_breakdown"].values()) == storage["cohort_bytes"]
    assert result["output_comparison"]["cohort_vs_independent"]["exact_match_rate"] == 1.0
    assert result["ratios"]["cohort_over_independent_throughput"] < 1.0
    assert result["dense_reference_retained"] is True
    assert result["slo_goodput_evaluated"] is False


def test_packaged_external_failures_and_corrected_controls_remain_visible():
    first = _load("external_v1_comparison.json")["primary"]
    assert first["logical_saving_vs_svd"]["observed"] > 0
    assert first["logical_saving_vs_svd"]["ci95"][0] == 0.0
    assert first["logical_saving_pass"] is False
    second = _load("external_v2_audit.json")
    assert second["n_merged_member_layers"] == 0
    assert second["primary"]["logical_saving_vs_svd"]["observed"] == 0.0
    assert second["gates"]["negative_controls"] is True
    assert second["improvement_gate_pass"] is False
    assert second["formal_claim_allowed"] is False
    frozen = _load("calibration_thresholds.json")
    assert frozen["status"] == "frozen_from_calibration"
    assert frozen["external_outputs_used"] is False
    assert frozen["test_tuning_allowed"] is False


def test_multisource_selection_is_exhaustive_and_pre_output_frozen():
    selection = _load("multisource_selection.json")
    assert selection["status"] == "multisource_selection_frozen_before_features_and_generation"
    assert selection["n_source_document_clusters"] == 12
    assert selection["eligible_pair_count"] == selection["included_pair_count"] == 24
    assert selection["candidate_pair_count"] == 408
    assert selection["excluded_pair_count"] == 384
    assert len(selection["selected_group4_ids"]) == 12
    included = [row for row in selection["candidate_pairs"] if row["included"]]
    assert {row["pair_id"] for row in included} == set(selection["selected_pair_ids"])
    assert all(row["exclusion_reason"] is None for row in included)
    question_ids = [question_id for row in selection["question_to_pair_mapping"]
                    for question_id in row["question_ids"]]
    assert len(question_ids) == len(set(question_ids)) == 48
    assert selection["formal"] is False
    assert selection["human_answer_correctness_evaluated"] is False
    assert selection["population_or_natural_course_inference_allowed"] is False
    for name in ("documents", "questions", "reviews"):
        payload = (EVIDENCE / f"multisource_{name}.jsonl").read_bytes()
        assert hashlib.sha256(payload).hexdigest() == selection["source_files_sha256"][f"{name}.jsonl"]
    dataset_audit = _load("multisource_dataset_audit.json")
    assert dataset_audit["status"] == "course_qa_dataset_audit_pass"
    assert dataset_audit["n_documents"] == 12
    assert dataset_audit["n_questions"] == 48
    assert dataset_audit["formal_claim_allowed"] is False


def test_multisource_measured_outcomes_and_cohort_scope_are_preserved():
    audit = _load("multisource_audit.json")
    assert audit["status"] == "course_qa_multisource_audit_pass"
    assert audit["selection_integrity_pass"] is True
    assert audit["primary_within_generator_gate_pass"] is True
    pairs = audit["results"]["pairs"]
    group4 = audit["results"]["group4"]
    expected = {
        "pairs": (1568071680, 1519855504, 0.030748706589739605, 74, 192, 24),
        "group4": (1568071680, 1480851652, 0.05562247511542329, 134, 288, 12),
    }
    for design, result in (("pairs", pairs), ("group4", group4)):
        svd, merged, saving, merged_layers, eligible_layers, cohorts = expected[design]
        primary = result["comparison"]["primary"]
        assert result["comparison"]["n_samples"] == 48
        assert result["comparison"]["arms"]["svd_only"]["logical_bytes"] == svd
        assert result["comparison"]["arms"]["submerge"]["logical_bytes"] == merged
        assert primary["logical_saving_vs_svd"]["observed"] == pytest.approx(saving)
        assert primary["logical_saving_vs_svd"]["ci95"][0] > 0
        assert primary["logical_saving_vs_svd"]["n_clusters"] == 12
        assert primary["submerge_minus_svd_qa_f1"]["observed"] == 0.0
        assert primary["exact_token_match_vs_svd"] == 1.0
        assert result["cohorts"]["merged_member_layers"] == merged_layers
        assert result["cohorts"]["eligible_member_layers"] == eligible_layers
        assert result["cohorts"]["n_cohorts"] == cohorts
        assert len(result["per_source_document"]) == 12
        assert all(row["logical_saving_vs_svd"] > 0 for row in result["per_source_document"])
    assert audit["formal"] is False
    assert audit["natural_course_material"] is False
    assert audit["human_answer_reviewed"] is False
    assert audit["external_or_physical_memory_claim_allowed"] is False


def test_third_review_auxiliary_variants_controls_and_matched_kivi():
    audit = _load("auxiliary_audit.json")
    assert audit["status"] == "course_qa_auxiliary_audit_pass"
    assert audit["negative_controls"] == {
        "n_records": 60, "n_cross_tenant_members": 24,
        "n_unrelated_document_records": 12,
        "all_cross_tenant_members_policy_rejected": True,
        "all_unrelated_document_records_fallback": True, "pass": True}
    c2 = audit["results"]["C2_same_document_lead"]
    c3 = audit["results"]["C3_same_document_shift"]
    assert c2["cohorts"]["fallback_members"] == 24
    assert c2["cohorts"]["merged_member_layers"] == 0
    assert c2["arms"]["submerge"]["logical_bytes"] == 1576329216
    assert c2["arms"]["submerge"]["qa_f1"] == pytest.approx(0.8569340016708438)
    assert c3["cohorts"]["merged_member_layers"] == 74
    assert c3["comparison"]["primary"]["logical_saving_vs_svd"]["observed"] == pytest.approx(0.030751055972135122)
    assert c3["comparison"]["primary"]["logical_saving_vs_svd"]["ci95"] == pytest.approx(
        [0.028249155038626794, 0.0340798757362929])
    for name in ("D4_C1_prefix_prefix", "D5_same_request_group4"):
        arms = audit["results"][name]["arms"]
        assert arms["kivi2"]["logical_bytes"] == 621293568
        assert arms["kivi4"]["logical_bytes"] == 1015173120
        assert arms["kivi2"]["logical_bytes"] < arms["submerge"]["logical_bytes"]
        assert arms["kivi4"]["logical_bytes"] < arms["submerge"]["logical_bytes"]
        assert arms["kivi4"]["qa_f1"] == pytest.approx(0.8456035923141186)
        assert arms["kivi4"]["qa_f1"] > arms["submerge"]["qa_f1"]
        assert audit["results"][name]["comparison"]["primary"]["exact_token_match_vs_svd"] == 1.0
    assert audit["external_validity_claim_allowed"] is False
