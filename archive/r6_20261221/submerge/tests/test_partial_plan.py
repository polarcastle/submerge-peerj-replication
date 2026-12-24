import pytest

from submerge.merge.partial_plan import (ARM_NAMES, MEASURED_ARMS, build_arm_masks, mask_summary,
                                         oracle_mask_from_interventions)


def _record():
    return {
        "decision": None,
        "embedding_prompt": 0.90,
        "similarity": 0.96,
        "projection_residual": 0.25,
        "evidence_by_layer": {
            "3": {"similarity": 0.99, "projection_residual": 0.10},
            "7": {"similarity": 0.80, "projection_residual": 0.05},
        },
    }


def _configs():
    return {
        "rev6_two_stage": {"tau_embedding": 0.80, "tau_similarity": 0.95},
        "rc_psm": {"tau_s": 0.90, "tau_rho": 0.20},
    }


def test_six_arm_masks_follow_frozen_global_and_layer_criteria():
    masks = build_arm_masks(_record(), _configs(), arms=ARM_NAMES,
                            oracle_mask={3: False, 7: True})
    assert masks["rev6_global"] == {3: True, 7: True}
    assert masks["layer_angle"] == {3: True, 7: False}
    assert masks["layer_residual"] == {3: True, 7: True}
    assert masks["dual_full"] == {3: False, 7: False}
    assert masks["dual_partial"] == {3: True, 7: False}
    assert masks["oracle_partial"] == {3: False, 7: True}
    assert set(masks) == set(ARM_NAMES)
    assert set(MEASURED_ARMS) == set(ARM_NAMES) - {"oracle_partial"}
    assert mask_summary(masks["dual_partial"]) == {
        "n_layers": 2, "n_merged_layers": 1, "merged_layers": [3], "merge_fraction": 0.5}


def test_isolation_policy_rejects_every_arm_including_oracle():
    record = {**_record(), "decision": "reject_isolation_policy"}
    masks = build_arm_masks(record, _configs(), arms=ARM_NAMES,
                            oracle_mask={3: True, 7: True})
    assert all(not any(mask.values()) for mask in masks.values())


def test_oracle_arm_requires_real_mask_and_complete_coverage():
    with pytest.raises(ValueError, match="measured per-layer oracle"):
        build_arm_masks(_record(), _configs(), arms=["oracle_partial"])
    with pytest.raises(ValueError, match="cover every evidence layer"):
        build_arm_masks(_record(), _configs(), arms=["oracle_partial"], oracle_mask={3: True})


def test_default_measured_arms_do_not_synthesize_oracle():
    masks = build_arm_masks(_record(), _configs())
    assert set(masks) == set(MEASURED_ARMS)
    assert "oracle_partial" not in masks


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="unknown E12 arms"):
        build_arm_masks(_record(), _configs(), arms=["not_an_arm"])


def test_oracle_mask_recomputes_both_frozen_quality_budgets():
    rows = [
        {"layer": 3, "status": "e12_single_layer_intervention",
         "quality_svd_only": 0.90, "quality_vs_fullkv": 0.96, "safe_layer": True},
        {"layer": 7, "status": "e12_single_layer_intervention",
         "quality_svd_only": 0.90, "quality_vs_fullkv": 0.90, "safe_layer": False},
    ]
    assert oracle_mask_from_interventions(rows, [3, 7]) == {3: True, 7: False}
    rows[0]["quality_vs_fullkv"] = 0.949
    rows[0]["safe_layer"] = False
    assert oracle_mask_from_interventions(rows, [3, 7]) == {3: False, 7: False}


def test_oracle_mask_policy_rejection_does_not_need_quality_values():
    rows = [{"layer": 3, "status": "policy_rejected"},
            {"layer": 7, "status": "policy_rejected"}]
    assert oracle_mask_from_interventions(rows, [3, 7]) == {3: False, 7: False}


def test_oracle_mask_requires_complete_consistent_interventions():
    with pytest.raises(ValueError, match="cover every layer"):
        oracle_mask_from_interventions([], [3, 7])
    row = {"layer": 3, "status": "e12_single_layer_intervention",
           "quality_svd_only": 1.0, "quality_vs_fullkv": 1.0, "safe_layer": False}
    with pytest.raises(ValueError, match="disagrees"):
        oracle_mask_from_interventions([row], [3])
