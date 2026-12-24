import pytest

from submerge.analysis.course_qa import (build_paired_rows, holm_adjust, optimization_gates,
                                         paired_summary, stratified_summary, wilson_interval)


def _record(sample_id, group, score, tokens, text, prompt="prompt"):
    return {"sample_id": sample_id, "question_id": sample_id, "course_id": "course_test",
            "split": "test", "question_type": "fact", "difficulty": "basic",
            "length_target": 2048, "source_group_ids": [group], "task_score": score,
            "req_bytes": 100, "output_token_ids": tokens, "output_text": text,
            "prompt_sha256": prompt, "prompt_tokens": 10}


def test_build_rows_and_paired_summary_have_frozen_directions():
    records = {"fullkv": [], "svd_only": [], "submerge": [], "kivi2": []}
    for index in range(8):
        sample = f"q{index}"
        group = f"doc{index // 2}"
        records["fullkv"].append(_record(sample, group, 0.8, [1, 2], "answer"))
        records["svd_only"].append(_record(sample, group, 0.7, [1, 2], "answer"))
        merged = _record(sample, group, 0.69, [1, 2], "answer")
        merged["req_bytes"] = 80
        records["submerge"].append(merged)
        kivi = _record(sample, group, 0.65, [1, 3], "other")
        kivi["req_bytes"] = 40
        records["kivi2"].append(kivi)
    rows = build_paired_rows(records)
    result = paired_summary(rows, n_boot=100, seed=42)
    assert result["submerge_minus_svd_qa_f1"]["observed"] == pytest.approx(-0.01)
    assert result["submerge_minus_fullkv_qa_f1"]["observed"] == pytest.approx(-0.11)
    assert result["logical_saving_vs_svd"]["observed"] == pytest.approx(0.2)
    assert result["logical_saving_pass"] is True
    assert result["noninferiority_pass"] is True
    assert result["output_agreement_gate_pass"] is True
    assert result["mean_scores"]["kivi2"] == pytest.approx(0.65)
    strata = stratified_summary(rows)
    assert strata["question_type"]["fact"]["n"] == 8
    assert strata["length_target"]["2048"]["logical_saving_vs_svd"] == pytest.approx(0.2)


def test_noninferiority_failure_and_prompt_mismatch_are_visible():
    records = {"fullkv": [_record("q", "doc", 0.8, [1], "answer")],
               "svd_only": [_record("q", "doc", 0.7, [1], "answer")],
               "submerge": [_record("q", "doc", 0.5, [2], "other")]}
    rows = build_paired_rows(records)
    result = paired_summary(rows, n_boot=20)
    assert result["noninferiority_pass"] is False
    assert result["output_agreement_gate_pass"] is False
    records["submerge"][0]["prompt_sha256"] = "different"
    with pytest.raises(ValueError, match="prompt protocol"):
        build_paired_rows(records)


def test_wilson_and_holm_reference_values():
    interval = wilson_interval(0, 96)
    assert interval["rate"] == 0.0
    assert interval["wilson95"][1] == pytest.approx(0.038501, abs=1e-4)
    assert wilson_interval(0, 0)["rate"] is None
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    with pytest.raises(ValueError):
        holm_adjust([float("nan")])


def test_optimization_gates_require_real_saving_and_safe_controls():
    comparison = {"n_samples": 1, "primary": {"logical_saving_pass": True,
                                              "noninferiority_pass": True,
                                              "output_agreement_gate_pass": True}}
    summaries = {arm: {"status": "course_qa_quality_arm_complete", "n_samples": 1,
                       "test_tuning_allowed": False, "gpu_memory_used_mib_max": 1000}
                 for arm in ("fullkv", "svd_only", "submerge", "merge_reference", "kivi2", "kivi4")}
    controls = [{"pair_type": "C8_unrelated_document", "merge_hit": False, "policy_reject": False},
                {"pair_type": "C6_cross_tenant", "merge_hit": False, "policy_reject": False,
                 "is_master": True},
                {"pair_type": "C6_cross_tenant", "merge_hit": False, "policy_reject": True,
                 "is_master": False}]
    result = optimization_gates(comparison, controls, summaries)
    assert result["improvement_gate_pass"] is True
    assert result["formal_claim_allowed"] is False
    comparison["primary"]["logical_saving_pass"] = False
    assert optimization_gates(comparison, controls, summaries)["improvement_gate_pass"] is False
    comparison["primary"]["logical_saving_pass"] = True
    controls[0]["merge_hit"] = True
    assert optimization_gates(comparison, controls, summaries)["gates"]["negative_controls"] is False
    controls[0]["merge_hit"] = False
    summaries["submerge"]["gpu_memory_used_mib_max"] = 14337
    assert optimization_gates(comparison, controls, summaries)["gates"]["whole_card_memory"] is False
