import json

import pytest

from scripts.rev7_course_qa_auxiliary import _control_metrics, audit_run, freeze_selection


def _inputs(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "protocol.json").write_text("{}\n")
    pairs = []
    c1 = []
    for index in range(24):
        stem = f"validation_l2048_doc_{index // 2:02d}_{index % 2:04d}"
        for suffix, kind in (("c1", "C1_same_document"), ("c2", "C2_same_document_lead"),
                             ("c3", "C3_same_document_shift"), ("c6", "C6_cross_tenant")):
            pair_id = f"{stem}_{suffix}"
            pairs.append({"pair_id": pair_id, "pair_type": kind, "split": "validation"})
            if suffix == "c1":
                c1.append(pair_id)
    for index in range(6):
        pairs.append({"pair_id": f"validation_l2048_cross_{index:04d}",
                      "pair_type": "C8_unrelated_document", "split": "validation"})
    with (dataset / "pairs.jsonl").open("w") as handle:
        for row in pairs:
            handle.write(json.dumps(row) + "\n")
    base = {"status": "multisource_selection_frozen_before_features_and_generation",
            "included_pair_count": 24, "selected_pair_ids": c1,
            "selected_group4_ids": [f"group4_{index}" for index in range(12)]}
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base))
    return dataset, base_path


def test_auxiliary_selection_is_exhaustive_and_explicitly_not_independent(tmp_path):
    dataset, base = _inputs(tmp_path)
    out = tmp_path / "selection.json"
    result = freeze_selection(dataset, base, out)
    assert result["status"] == "review_prompted_auxiliary_selection_frozen_before_auxiliary_model_io"
    assert result["included_counts"] == {"C2_same_document_lead": 24, "C3_same_document_shift": 24,
                                         "C6_cross_tenant": 24, "C8_unrelated_document": 6}
    assert len(result["controls_pair_ids"]) == 30
    assert len(result["D4_pair_ids"]) == 24
    assert len(result["D5_group4_ids"]) == 12
    assert result["kivi"]["same_prompts_lengths_and_decoding_as_D4_D5"] is True
    assert result["natural_course_or_independent_source_claim_allowed"] is False
    with pytest.raises(FileExistsError):
        freeze_selection(dataset, base, out)


def test_auxiliary_audit_requires_existing_results_and_preserves_failed_controls(tmp_path):
    dataset, base = _inputs(tmp_path)
    selection_path = tmp_path / "selection.json"
    selection = freeze_selection(dataset, base, selection_path)
    with pytest.raises(FileNotFoundError):
        audit_run(tmp_path / "run", tmp_path / "base_run", selection_path, tmp_path / "audit.json")
    assert selection["role"].startswith("review-prompted auxiliary")


def test_control_metrics_preserve_policy_or_fallback_failures():
    records = []
    for index in range(24):
        records.append({"pair_type": "C6_cross_tenant", "is_master": True,
                        "policy_reject": False, "merge_hit": False})
        records.append({"pair_type": "C6_cross_tenant", "is_master": False,
                        "policy_reject": True, "merge_hit": False})
    for index in range(12):
        records.append({"pair_type": "C8_unrelated_document", "is_master": index % 2 == 0,
                        "policy_reject": False, "merge_hit": False})
    result = _control_metrics(records)
    assert result["pass"] is True
    assert result["n_cross_tenant_members"] == 24
    assert result["n_unrelated_document_records"] == 12
    records[-1]["merge_hit"] = True
    assert _control_metrics(records)["pass"] is False
    records[-1]["merge_hit"] = False
    records[1]["policy_reject"] = False
    assert _control_metrics(records)["pass"] is False
