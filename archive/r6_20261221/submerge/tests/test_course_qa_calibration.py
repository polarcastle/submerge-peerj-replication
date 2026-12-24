import hashlib
import json

import pytest

from scripts.rev7_course_qa_calibrate import freeze_rc_psm
from scripts.rev7_course_qa_optimization_audit import audit_optimization


def _record(index, safe, similarity, residual, pair_type="C1_same_document"):
    return {"pair_id": f"pair_{index}", "split": "calibration", "safe": safe,
            "pair_type": pair_type, "similarity": similarity,
            "projection_residual": residual, "merge_induced_loss": 0.0 if safe else 0.5}


def test_course_calibration_freezes_rc_psm_without_embedding_scores():
    records = [_record(index, True, 0.99, 0.1) for index in range(4)]
    records += [_record(index + 4, False, 0.1, 0.5, "C8_unrelated_document")
                for index in range(4)]
    frozen = freeze_rc_psm(records)
    selected = frozen["configs"]["rc_psm"]
    assert selected["safe_recall"] == 1.0 and selected["fmr"] == 0.0
    assert frozen["n_safe"] == 4 and frozen["n_unsafe"] == 4
    assert frozen["pair_type_counts"] == {"C1_same_document": 4, "C8_unrelated_document": 4}
    assert frozen["formal_400_400_gate_satisfied"] is False
    assert frozen["test_tuning_allowed"] is False
    assert frozen["external_outputs_used"] is False


def test_course_calibration_rejects_non_calibration_records():
    records = [_record(0, True, 0.99, 0.1)]
    records[0]["split"] = "test"
    with pytest.raises(ValueError, match="calibration"):
        freeze_rc_psm(records)


def test_optimization_audit_checks_frozen_policy_and_complete_files(tmp_path):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".jsonl":
            path.write_text("".join(json.dumps(row) + "\n" for row in value))
        else:
            path.write_text(json.dumps(value))

    control_ids = ["cross_document", "cross_tenant"]
    write(tmp_path / "protocol.json", {"scope": "draft test",
        "acceptance_gates_before_new_external_inference": {"external_control_pair_ids": control_ids}})
    write(tmp_path / "dataset_tqa_unseen_audit.json", {"status": "course_qa_dataset_audit_pass",
                                                       "formal_claim_allowed": False, "config_hash": "dataset"})
    frozen = {"status": "frozen_from_calibration", "test_tuning_allowed": False,
              "external_outputs_used": False, "n_calibration": 2, "n_safe": 1, "n_unsafe": 1,
              "formal_400_400_gate_satisfied": False, "configs": {"rc_psm": {"tau_s": 0.9, "tau_rho": 0.1}}}
    write(tmp_path / "calibration/frozen/frozen_thresholds.json", frozen)
    threshold_hash = hashlib.sha256((tmp_path / "calibration/frozen/frozen_thresholds.json").read_bytes()).hexdigest()
    plan = {"frozen_thresholds_sha256": threshold_hash, "labels_used": False, "test_tuning_allowed": False}
    write(tmp_path / "external_unseen/plan_primary/plan_manifest.json", plan)
    write(tmp_path / "external_unseen/plan_controls/plan_manifest.json", plan)
    primary = {"logical_saving_pass": True, "noninferiority_pass": True, "output_agreement_gate_pass": True}
    write(tmp_path / "external_unseen/quality_primary/comparison.json", {
        "n_samples": 1, "split": "external", "selection": "primary", "primary": primary})
    for arm in ("fullkv", "svd_only", "submerge", "merge_reference", "kivi2", "kivi4"):
        write(tmp_path / f"external_unseen/quality_primary/{arm}/summary.json", {
            "status": "course_qa_quality_arm_complete", "n_samples": 1, "test_tuning_allowed": False,
            "mean_task_score": 1.0, "logical_bytes": 100, "records_sha256": arm,
            "gpu_memory_used_mib_max": 1000})
    write(tmp_path / "external_unseen/quality_primary/submerge/records.jsonl", [
        {"layer_mask": {"3": True, "7": False}}])
    controls = [{"cohort_id": control_ids[0], "pair_type": "C8_unrelated_document",
                 "merge_hit": False, "policy_reject": False},
                {"cohort_id": control_ids[1], "pair_type": "C6_cross_tenant",
                 "merge_hit": False, "policy_reject": True}]
    write(tmp_path / "external_unseen/quality_controls/submerge/records.jsonl", controls)
    write(tmp_path / "external_unseen/quality_controls/submerge/summary.json", {
        "status": "course_qa_quality_arm_complete", "n_samples": 2})
    result = audit_optimization(tmp_path, tmp_path / "audit.json")
    assert result["status"] == "course_qa_optimization_audit_pass"
    assert result["n_merged_member_layers"] == 1
    assert result["frozen_thresholds_sha256"] == threshold_hash
    with pytest.raises(FileExistsError):
        audit_optimization(tmp_path, tmp_path / "audit.json")
