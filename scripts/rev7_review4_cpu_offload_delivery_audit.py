#!/usr/bin/env python
"""Verify the r6 memory-only supplement without upgrading the incomplete runtime."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_hybrid_delivery_audit import document_info
from scripts.rev7_review4_cpu_offload_audit import audit_cpu_offload, audit_memory_only
from scripts.rev7_review4_delivery_audit import check_similarity_range
from scripts.rev7_reader_revision_audit import audit as audit_reader_revision
from scripts.rev7_reader_revision_audit import review_root


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_counts(path: Path) -> dict:
    match = re.search(r"(\d+) passed, (\d+) skipped", path.read_text())
    if not match:
        raise ValueError(f"missing test summary: {path}")
    return {"passed": int(match.group(1)), "skipped": int(match.group(2))}


def mandatory_closure(text: str) -> dict:
    requirements = {
        "single_generator_and_c1_scope": (
            "deterministic synthetic-template", "one generator", "identical-context", "controlled eviction"),
        "closed_set_retrieval": ("closed-set", "not an open-set recall"),
        "frozen_policy_screening": ("frozen policy screen", "400-safe/400-unsafe gate failed"),
        "logical_not_physical_memory": ("logical KV", "Dense references remain allocated"),
        "direct_fullkv_quality": ("direct FullKV", "0/12 exact FullKV matches"),
        "matched_kivi": ("Matched KIVI", "fewer prefill-state bytes"),
        "closed_similarity_interval": ("0.383310",),
        "within_generator_bootstrap": ("within-generator", "percentile bootstrap"),
    }
    rows = {}
    for name, phrases in requirements.items():
        missing = [phrase for phrase in phrases if phrase not in text]
        rows[name] = {"status": "fully_addressed" if not missing else "not_addressed",
                      "missing_text_evidence": missing}
    rows["repeated_runtime_statistics"] = {
        "status": "partially_addressed",
        "reason": "Two original sliced rounds and targeted memory controls are reported; five rounds remain incomplete by protocol and user-directed scope.",
    }
    rows["immutable_release_or_doi"] = {
        "status": "current_state_accepted",
        "reason": "The user has decided to proceed with the current r6 working set; no new immutable tag, release or DOI is claimed.",
    }
    return rows


def main() -> None:
    dist = review_root(ROOT)
    evidence = ROOT / "evidence/review4_cpu_offload"
    main_path = dist / "SubMerge_PeerJ_Computer_Science_revised_r6.docx"
    supplement_path = dist / "SubMerge_PeerJ_Computer_Science_Supplementary_Information_revised_r6.docx"
    response_path = dist / "SubMerge_PeerJ_SCI_response_round6.md"
    main = document_info(main_path)
    supplement = document_info(supplement_path)
    check_similarity_range(main_path)
    if main["math_objects"] != 315 or supplement["math_objects"] != 0:
        raise ValueError("mathematical object counts changed; expected 315/0 after the Fig. 3 correction")
    for expected in ("14,208 MiB", "14,258 MiB", "14,280 MiB", "45/45", "2.04 GiB"):
        if expected not in main["text"]:
            raise ValueError(f"main memory-only result is missing: {expected}")
    for expected in ("CPU-offload memory-only controls", "146-MiB", "3.25 hours",
                     "scripts/rev7_review4_cpu_offload_audit.py"):
        if expected not in supplement["text"]:
            raise ValueError(f"supplement memory-only detail is missing: {expected}")
    response = response_path.read_text()
    for expected in ("r6 memory-only supplement", "Memory-only CPU-offload supplement",
                     "memory_only_audit_v2.json", "cpu_offload_partial_audit_v2.json",
                     "it is not evaluated because five rounds did not complete",
                     "Mandatory-item closure status", "current r6 working set is the intended review state",
                     "tqa_license_audit.json",
                     "1c7c761d7d382b4e37eef4073eb8b47c42b7686e9b99a4682f7aaffa105e73e6",
                     "465 passed, 3 skipped", "467 passed, 1 skipped",
                     "Figure-layout correction", "figure_visual_audit.json"):
        if expected not in response:
            raise ValueError(f"response detail is missing: {expected}")
    smoke = audit_cpu_offload(ROOT / "evidence/hybrid_native_eviction/full", evidence / "smoke")
    partial = audit_cpu_offload(ROOT / "evidence/hybrid_native_eviction/full", evidence / "full_partial")
    memory = audit_memory_only(evidence / "memory_only", evidence / "memory_only/original_failed_arm")
    if smoke["status"] != "review4_cpu_offload_smoke_pass" \
            or partial["status"] != "review4_cpu_offload_runtime_repeats_partial" \
            or memory["status"] != "review4_cpu_offload_memory_only_pass":
        raise ValueError("CPU-offload raw-evidence reproduction failed")
    if not partial["all_original_path_token_match"] \
            or not partial["completed_processes_memory_warning_gate_pass"] \
            or partial["complete"] or partial["all_required_original_path_token_match"]:
        raise ValueError("partial diagnostics are not distinguished from the full protocol")
    closure = mandatory_closure(main["text"] + "\n" + supplement["text"])
    failed_closure = [name for name, row in closure.items() if row["status"] == "not_addressed"]
    if failed_closure:
        raise ValueError(f"mandatory review items lack textual evidence: {failed_closure}")
    license_path = ROOT / "evidence/course_qa_optimization/tqa_license_audit.json"
    license_audit = json.loads(license_path.read_text())
    if license_audit["status"] != "tqa_license_conflict_verified_noncommercial_use_only" \
            or license_audit["conflict_resolved"] is not False \
            or license_audit["archive"]["readme_sha256"] != "1c7c761d7d382b4e37eef4073eb8b47c42b7686e9b99a4682f7aaffa105e73e6":
        raise ValueError("TQA license evidence is incomplete or overclaims conflict resolution")
    tests = {"local": test_counts(evidence / "pytest_local.txt"),
             "remote": test_counts(evidence / "pytest_remote.txt")}
    if tests != {"local": {"passed": 465, "skipped": 3},
                 "remote": {"passed": 467, "skipped": 1}}:
        raise ValueError(f"unexpected final test counts: {tests}")
    pdfs = {}
    for path in (main_path.with_suffix(".pdf"), supplement_path.with_suffix(".pdf")):
        info = subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True, text=True).stdout
        pages = next(int(line.split(":", 1)[1]) for line in info.splitlines() if line.startswith("Pages:"))
        pdfs[path.name] = {"sha256": sha256(path), "pages": pages}
    reader_revision = audit_reader_revision(main_path, main_path.with_suffix(".pdf"))
    if reader_revision["status"] != "reader_revision_format_pass":
        raise ValueError("reader-focused manuscript or publication-length audit failed")
    result = {
        "status": "review4_cpu_offload_reader_revision_pass",
        "main": {key: value for key, value in main.items() if key != "text"},
        "supplement": {key: value for key, value in supplement.items() if key != "text"},
        "pdf": pdfs,
        "response_sha256": sha256(response_path),
        "reader_revision": reader_revision,
        "tests": tests,
        "smoke_audit_sha256": sha256(evidence / "smoke/cpu_offload_smoke_audit_v2.json"),
        "partial_audit_sha256": sha256(evidence / "full_partial/cpu_offload_partial_audit_v2.json"),
        "memory_only_audit_sha256": sha256(evidence / "memory_only/memory_only_audit_v2.json"),
        "smoke_status": smoke["status"],
        "partial_status": partial["status"],
        "memory_only_status": memory["status"],
        "original_failed_arm_peak_mib": memory["original_peak_mib"],
        "offload_failed_arm_peak_mib": memory["offload_peak_mib"],
        "mandatory_review_closure": closure,
        "mandatory_review_summary": {
            "fully_addressed": sum(row["status"] == "fully_addressed" for row in closure.values()),
            "partially_addressed": sum(row["status"] == "partially_addressed" for row in closure.values()),
            "current_state_accepted": sum(row["status"] == "current_state_accepted" for row in closure.values()),
        },
        "five_round_protocol_complete": False,
        "offload_timing_included_in_runtime_statistics": False,
        "dense_reference_retained": True,
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "immutable_release_or_doi_created": False,
        "tqa_license_audit_sha256": sha256(license_path),
        "tqa_license_conflict_resolved": False,
    }
    out = evidence / "paper_revision_verification.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
