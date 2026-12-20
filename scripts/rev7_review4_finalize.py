#!/usr/bin/env python
"""Attach actual test/document verification records without upgrading a partial runtime."""
import hashlib
import json
import re
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_counts(path: Path) -> dict:
    match = re.search(r"(\d+) passed, (\d+) skipped", path.read_text())
    if not match:
        raise ValueError(f"missing actual pytest summary: {path}")
    return {"passed": int(match.group(1)), "skipped": int(match.group(2))}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    evidence = root / "evidence/review4_closure"
    index_path = evidence / "index.json"
    index = json.loads(index_path.read_text())
    reproduction = json.loads((evidence / "reproduction.json").read_text())
    paper = json.loads((evidence / "paper_revision_verification.json").read_text())
    runtime = reproduction["runtime"]
    if reproduction["status"] != "review4_closure_reproduction_partial_memory_blocked" \
            or runtime["full_protocol_complete"] or runtime["full_memory_warning_gate_pass"] \
            or paper["status"] != "review4_revision_memory_blocked":
        raise ValueError("a partial runtime must retain the memory-blocked status")
    names = ["paper_revision_verification.json", "pytest_local.txt", "pytest_remote.txt",
             "pytest_local_failed_schedule_v1.txt", "pytest_remote_failed_schedule_v1.txt"]
    verification = []
    for name in names:
        path = evidence / name
        if not path.is_file():
            raise FileNotFoundError(path)
        verification.append({"path": name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    index["verification_files"] = verification
    index["n_verification_files"] = len(verification)
    index["current_tests"] = {"local": test_counts(evidence / "pytest_local.txt"),
                              "remote": test_counts(evidence / "pytest_remote.txt")}
    index["document_status"] = paper["status"]
    index["runtime"] = {"n_complete_rounds": runtime["n_complete_rounds"],
                        "required_rounds": runtime["required_rounds"],
                        "full_protocol_complete": False,
                        "failed_arm": runtime["failed_arm"],
                        "failed_arm_peak_mib": runtime["failed_arm_peak_mib"]}
    index["status"] = "review4_closure_package_partial_memory_blocked"
    index["physical_memory_saving_claimed"] = False
    index["production_performance_claim_allowed"] = False
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": index["status"], "n_evidence_files": index["n_files"],
                      "verification_files": verification,
                      "current_tests": index["current_tests"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
