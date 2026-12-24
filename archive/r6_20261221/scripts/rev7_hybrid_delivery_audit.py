#!/usr/bin/env python
"""Audit the hybrid manuscript, supplement and their packaged evidence links."""
import argparse
import hashlib
import json
import subprocess
import zipfile
import xml.etree.ElementTree as ET
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce_hybrid_result import run as reproduce


def document_info(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ET.fromstring(xml)
    namespaces = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                  "m": "http://schemas.openxmlformats.org/officeDocument/2006/math"}
    text = "\n".join(node.text or "" for node in root.findall(".//w:t", namespaces))
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "paragraphs": len(root.findall(".//w:p", namespaces)),
            "math_objects": len(root.findall(".//m:oMath", namespaces)),
            "text": text}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dist", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args()
    root, dist = Path(args.root), Path(args.dist)
    main_path = dist / "SubMerge_PeerJ_Computer_Science_revised_r4.docx"
    si_path = dist / "SubMerge_PeerJ_Computer_Science_Supplementary_Information_revised_r4.docx"
    main = document_info(main_path)
    supplement = document_info(si_path)
    evidence = reproduce(root)
    logical = evidence["logical_bytes"]
    required_main = ["SubMerge: Prefix-first KV reuse", "3.5 Prefix-first coordination",
                     "4.10 Hybrid reuse after native-prefix eviction",
                     "The r4 hybrid records in evidence/hybrid_native_eviction/",
                     "Current r4 verification is 438 passed and 3 skipped locally and 440 passed and 1 skipped remotely"]
    for text in required_main:
        if text not in main["text"]:
            raise ValueError(f"missing main manuscript section: {text}")
    for field in ("hybrid_saving_vs_prefix_only", "hybrid_saving_vs_independent_fuzzy_svd"):
        expected = f"{100 * logical[field]:.6f}%"
        if expected not in main["text"]:
            raise ValueError(f"untraceable hybrid percentage: {expected}")
    if "S12." not in supplement["text"] or "native-prefix eviction" not in supplement["text"]:
        raise ValueError("supplement lacks the native-eviction protocol")
    if main["math_objects"] != 316 or supplement["math_objects"] != 0:
        raise ValueError("mathematical object count changed unexpectedly")
    pdfs = {}
    for path in (main_path.with_suffix(".pdf"), si_path.with_suffix(".pdf")):
        info = subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True, text=True).stdout
        pages = next(int(line.split(":", 1)[1]) for line in info.splitlines()
                     if line.startswith("Pages:"))
        pdfs[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "pages": pages}
    result = {"status": "hybrid_revision_verification_pass",
                  "main": {key: value for key, value in main.items() if key != "text"},
                  "supplement": {key: value for key, value in supplement.items() if key != "text"},
                  "pdf": pdfs, "evidence": evidence,
                  "physical_memory_saving_claimed": False,
                  "production_performance_claim_allowed": False}
    out = root / "evidence/hybrid_native_eviction/paper_revision_verification.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
