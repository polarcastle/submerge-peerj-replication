#!/usr/bin/env python
"""Freeze CourseQA RC-PSM thresholds from aligned calibration pairs only."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.merge.rc_psm import calibrate_dual_thresholds
from scripts.rev7_e11_calibrate_evaluate import load_records
from submerge.workloads.course_qa import read_jsonl


def freeze_rc_psm(records: list[dict], *, max_fmr: float = 0.01) -> dict:
    if not records or any(record["split"] != "calibration" for record in records):
        raise ValueError("RC-PSM calibration requires non-empty calibration records")
    if any(record.get("safe") is None for record in records):
        raise ValueError("all calibration reference labels must be valid")
    samples = [{"similarity": record["similarity"],
                "projection_residual": record["projection_residual"],
                "safe": record["safe"], "quality_loss": record["merge_induced_loss"]}
               for record in records]
    selected = calibrate_dual_thresholds(samples, max_fmr=max_fmr)
    pair_ids = sorted(record["pair_id"] for record in records)
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("duplicate calibration pair IDs")
    return {
        "status": "frozen_from_calibration",
        "scope": "course_qa_calibration_only_rc_psm",
        "max_fmr": max_fmr,
        "configs": {"rc_psm": selected},
        "calibration_pair_ids_sha256": hashlib.sha256(json.dumps(pair_ids).encode()).hexdigest(),
        "n_calibration": len(records),
        "n_safe": sum(record["safe"] is True for record in records),
        "n_unsafe": sum(record["safe"] is False for record in records),
        "pair_type_counts": dict(Counter(record["pair_type"] for record in records)),
        "formal_400_400_gate_satisfied": sum(record["safe"] is True for record in records) >= 400
            and sum(record["safe"] is False for record in records) >= 400,
        "test_tuning_allowed": False,
        "external_outputs_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration_features", required=True)
    parser.add_argument("--calibration_labels", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_fmr", type=float, default=0.01)
    args = parser.parse_args()
    feature_path = Path(args.calibration_features) / "predictions.jsonl"
    label_path = Path(args.calibration_labels) / "labels.jsonl"
    records = load_records(Path(args.calibration_features), Path(args.calibration_labels), "calibration")
    frozen = freeze_rc_psm(records, max_fmr=args.max_fmr)
    label_protocol = json.loads((Path(args.calibration_labels) / "label_protocol_frozen.json").read_text())
    frozen["source_records_sha256"] = label_protocol["source_records_sha256"]
    frozen["calibration_predictions_sha256"] = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    frozen["calibration_labels_sha256"] = hashlib.sha256(label_path.read_bytes()).hexdigest()
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite a non-empty CourseQA calibration directory")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "frozen_thresholds.json"
    path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "status": "course_qa_calibration_frozen", "n_calibration": frozen["n_calibration"],
        "n_safe": frozen["n_safe"], "n_unsafe": frozen["n_unsafe"],
        "rc_psm": frozen["configs"]["rc_psm"],
        "formal_400_400_gate_satisfied": frozen["formal_400_400_gate_satisfied"],
        "frozen_thresholds_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "test_tuning_allowed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
