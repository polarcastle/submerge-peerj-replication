#!/usr/bin/env python
"""Audit the r5 manuscript against the review-4 closure evidence."""
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce_review4_result import run as reproduce
from scripts.rev7_hybrid_delivery_audit import document_info


def check_similarity_range(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    namespace = {"m": "http://schemas.openxmlformats.org/officeDocument/2006/math"}
    matches = []
    for node in root.findall(".//m:d", namespace):
        text = "".join(item.text or "" for item in node.findall(".//m:t", namespace))
        begin = node.find("./m:dPr/m:begChr", namespace)
        end = node.find("./m:dPr/m:endChr", namespace)
        if text == "0,1" and begin is not None and begin.get(
                "{http://schemas.openxmlformats.org/officeDocument/2006/math}val") == "[":
            matches.append(end.get("{http://schemas.openxmlformats.org/officeDocument/2006/math}val")
                           if end is not None else None)
    if matches != ["]"]:
        raise ValueError(f"principal-angle similarity must have exactly one closed [0,1] interval: {matches}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--dist", default=str(ROOT.parent))
    args = parser.parse_args()
    root, dist = Path(args.root), Path(args.dist)
    main_path = dist / "SubMerge_PeerJ_Computer_Science_revised_r5.docx"
    supplement_path = dist / "SubMerge_PeerJ_Computer_Science_Supplementary_Information_revised_r5.docx"
    response_path = dist / "SubMerge_PeerJ_SCI_response_round5.md"
    main = document_info(main_path)
    supplement = document_info(supplement_path)
    check_similarity_range(main_path)
    if main["math_objects"] != 316 or supplement["math_objects"] != 0:
        raise ValueError("mathematical object counts changed")
    evidence = reproduce(root)
    if evidence["status"] not in ("review4_closure_reproduction_pass",
                                  "review4_closure_reproduction_partial_memory_blocked"):
        raise ValueError("review-4 evidence reproduction failed")
    for text in (
        "SubMerge: Prefix-first logical KV accounting with policy-screened cohorts",
        "controlled synthetic workloads", "closed-set", "Table 7", "Table 8",
        "direct FullKV", "400-safe/400-unsafe", "0.383310", "S13.",
    ):
        if text not in main["text"] and text not in supplement["text"]:
            raise ValueError(f"missing revision element: {text}")
    for forbidden in ("certified low-rank", "RC-PSM certification", "shared-course question answering",
                      "current r4", "Current r4"):
        if forbidden in main["text"]:
            raise ValueError(f"overclaim remains in the manuscript: {forbidden}")
    for arm, values in evidence["quality"].items():
        expected = f"{values['all']['token_f1_mean']:.6f}"
        if expected not in main["text"]:
            raise ValueError(f"missing direct token-F1 result for {arm}: {expected}")
        qa = f"{values['all']['synthetic_reference_answer_qa_f1']:.6f}"
        if qa not in main["text"]:
            raise ValueError(f"missing direct QA diagnostic for {arm}: {qa}")
    for field in ("native_prefix_independent_fuzzy_svd_actual", "native_prefix_plus_hybrid_fuzzy",
                  "native_prefix_plus_kivi2_fuzzy", "native_prefix_plus_kivi4_fuzzy"):
        expected = f"{evidence['prefill_logical_bytes']['whole_workload'][field]:,}"
        if expected not in main["text"]:
            raise ValueError(f"missing matched prefill ledger: {expected}")
    for field in ("hybrid_saving_vs_prefix_only", "hybrid_saving_vs_independent_fuzzy_svd"):
        expected = f"{100 * evidence['original_hybrid_logical_bytes'][field]:.6f}%"
        if expected not in main["text"]:
            raise ValueError(f"untraceable original hybrid saving: {expected}")
    for arm, values in evidence["runtime"]["arms"].items():
        for expected in (f"{values['wall_ms']['mean'] / 1000:.3f}", f"{values['wall_ms']['sample_standard_deviation'] / 1000:.3f}",
                         f"{values['request_latency']['tpot_ms']['median']:.3f}",
                         f"{values['request_latency']['tpot_ms']['p95']:.3f}",
                         f"{values['request_latency']['tpot_ms']['p99']:.3f}",
                         f"{int(values['whole_card_peak_mib']['max']):,}"):
            if expected not in main["text"]:
                raise ValueError(f"missing repeated runtime result for {arm}: {expected}")
    layer = evidence["layer_screening"]
    for expected in ("48", "23", "25"):
        if expected not in main["text"]:
            raise ValueError(f"missing layer-audit count: {expected}")
    retrieval = evidence["retrieval"]
    for expected in (str(retrieval["lodo_queries_with_any_returned_candidate"]),
                     str(retrieval["lodo_final_eligible_candidates"])):
        if expected not in supplement["text"]:
            raise ValueError(f"missing document-excluded retrieval result: {expected}")
    conversion = json.loads((root / "evidence/review4_closure/model_conversion_audit.json").read_text())
    if conversion["status"] != "model_conversion_audit_pass" \
            or conversion["converted_model_sha256"] not in response_path.read_text():
        raise ValueError("model conversion evidence is missing from the response")
    for identifier in ("2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "2.7", "2.8", "2.9", "2.10",
                       "3.1", "3.2", "3.3", "4.1", "4.2", "4.3"):
        if identifier not in response_path.read_text():
            raise ValueError(f"reviewer response omits issue {identifier}")
    pdfs = {}
    for path in (main_path.with_suffix(".pdf"), supplement_path.with_suffix(".pdf")):
        info = subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True, text=True).stdout
        pages = next(int(line.split(":", 1)[1]) for line in info.splitlines() if line.startswith("Pages:"))
        pdfs[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "pages": pages}
    result = {
        "status": "review4_revision_verification_pass"
            if evidence["runtime"]["full_protocol_complete"] else "review4_revision_memory_blocked",
        "main": {key: value for key, value in main.items() if key != "text"},
        "supplement": {key: value for key, value in supplement.items() if key != "text"},
        "pdf": pdfs,
        "response_sha256": hashlib.sha256(response_path.read_bytes()).hexdigest(),
        "evidence_status": evidence["status"],
        "quality": evidence["quality"],
        "runtime": evidence["runtime"],
        "retrieval": evidence["retrieval"],
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "quality_preservation_or_noninferiority_claim_allowed": False,
        "immutable_release_or_doi_created": False,
    }
    out = root / "evidence/review4_closure/paper_revision_verification.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
