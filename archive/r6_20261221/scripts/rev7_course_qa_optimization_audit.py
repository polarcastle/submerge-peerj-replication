#!/usr/bin/env python
"""Audit a frozen CourseQA optimization run without changing data or thresholds."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.course_qa import optimization_gates
from submerge.workloads.course_qa import read_jsonl


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def audit_optimization(root: Path, out: Path) -> dict:
    protocol_bytes = (root / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    dataset_audit = _json(root / "dataset_tqa_unseen_audit.json")
    comparison = _json(root / "external_unseen/quality_primary/comparison.json")
    plan = _json(root / "external_unseen/plan_primary/plan_manifest.json")
    frozen_path = root / "calibration/frozen/frozen_thresholds.json"
    frozen_bytes = frozen_path.read_bytes()
    frozen = json.loads(frozen_bytes)
    threshold_hash = hashlib.sha256(frozen_bytes).hexdigest()
    if frozen.get("status") != "frozen_from_calibration" \
            or frozen.get("test_tuning_allowed") is not False \
            or frozen.get("external_outputs_used") is not False:
        raise ValueError("invalid calibration-only threshold evidence")
    if plan.get("frozen_thresholds_sha256") != threshold_hash \
            or plan.get("labels_used") is not False or plan.get("test_tuning_allowed") is not False:
        raise ValueError("external plan is not bound to the frozen calibration")
    if dataset_audit.get("status") != "course_qa_dataset_audit_pass" \
            or dataset_audit.get("formal_claim_allowed") is not False:
        raise ValueError("external dataset audit failed or was mislabeled formal")
    quality_root = root / "external_unseen/quality_primary"
    arm_summaries = {path.name: _json(path / "summary.json") for path in quality_root.iterdir()
                     if path.is_dir() and (path / "summary.json").is_file()}
    control_root = root / "external_unseen/quality_controls/submerge"
    controls = read_jsonl(control_root / "records.jsonl")
    control_summary = _json(control_root / "summary.json")
    control_plan = _json(root / "external_unseen/plan_controls/plan_manifest.json")
    expected_controls = set(protocol["acceptance_gates_before_new_external_inference"]["external_control_pair_ids"])
    if control_summary.get("status") != "course_qa_quality_arm_complete" \
            or control_summary.get("n_samples") != len(controls) \
            or {row["cohort_id"] for row in controls} != expected_controls \
            or control_plan.get("frozen_thresholds_sha256") != threshold_hash \
            or control_plan.get("labels_used") is not False:
        raise ValueError("negative controls are incomplete or use a different policy")
    gates = optimization_gates(comparison, controls, arm_summaries)
    n_merged_layers = sum(sum(row["layer_mask"].values()) for row in read_jsonl(
        root / "external_unseen/quality_primary/submerge/records.jsonl")
        if row.get("layer_mask") is not None)
    result = {
        "status": "course_qa_optimization_audit_pass" if gates["improvement_gate_pass"]
            else "course_qa_optimization_audit_failed",
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "frozen_thresholds_sha256": threshold_hash,
        "dataset_config_hash": dataset_audit["config_hash"],
        "split": comparison["split"], "selection": comparison["selection"],
        "n_samples": comparison["n_samples"], "primary": comparison["primary"],
        "calibration": {"n": frozen["n_calibration"], "n_safe": frozen["n_safe"],
                        "n_unsafe": frozen["n_unsafe"],
                        "formal_400_400_gate_satisfied": frozen["formal_400_400_gate_satisfied"],
                        "rc_psm": frozen["configs"]["rc_psm"]},
        "n_merged_member_layers": n_merged_layers,
        "arms": {arm: {"mean_qa_f1": values["mean_task_score"],
                       "logical_bytes": values["logical_bytes"],
                       "records_sha256": values["records_sha256"],
                       "gpu_memory_used_mib_max": values["gpu_memory_used_mib_max"]}
                 for arm, values in sorted(arm_summaries.items())},
        **gates,
        "test_tuning_allowed": False,
        "scope": protocol["scope"],
    }
    if out.exists():
        raise FileExistsError("refuse to overwrite a CourseQA optimization audit")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    result = audit_optimization(root, Path(args.out) if args.out else root / "audit.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["improvement_gate_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
