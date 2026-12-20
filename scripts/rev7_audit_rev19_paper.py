#!/usr/bin/env python
"""Audit the rev19 manuscript against frozen rev7 artifacts.

Checks structure invariants, the presence of every untruncated full-context
number, the absence of fabricated numbers, and that the v7 result files agree.
"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCX = ROOT / "paper/SubMerge_SCI_Journal_Paper_EN_rev19.docx"
DEFAULT_OUT = ROOT / "results_rev7/paper_fill/rev19_paper_audit.json"
FULL_CONTEXT = "results_rev7/e17_dense_qwen25_3b/full_context_qasper_v7"
TRUNCATED = "results_rev7/e17_dense_qwen25_3b/full_qasper_v1"


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def _extract_text(docx_path: Path) -> tuple[str, list[str], dict]:
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    m = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    with zipfile.ZipFile(docx_path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
        media = [n for n in zf.namelist() if n.startswith("word/media/")]
    paras = ["".join(t.text or "" for t in p.iter(f"{w}t")) for p in root.iter(f"{w}p")]
    stats = {
        "tables": len(list(root.iter(f"{w}tbl"))),
        "drawings": len(list(root.iter(f"{w}drawing"))),
        "omath": len(list(root.iter(f"{m}oMath"))),
        "media": len(media),
    }
    return "\n".join(paras), paras, stats


def _require(cond: bool, msg: str, errors: list[str]) -> None:
    if not cond:
        errors.append(msg)


def audit(docx_path: Path = DEFAULT_DOCX) -> dict:
    text, paras, stats = _extract_text(docx_path)
    errors: list[str] = []
    _require(stats["tables"] == 13, f"expected 13 tables, got {stats['tables']}", errors)
    _require(stats["drawings"] == 11, f"expected 11 figures, got {stats['drawings']}", errors)
    _require(stats["omath"] == 545, f"expected 545 oMath objects, got {stats['omath']}", errors)
    _require(stats["media"] == 11, f"expected 11 media files, got {stats['media']}", errors)

    abs_idx = next((i for i, p in enumerate(paras) if p.strip() == "Abstract"), None)
    _require(abs_idx is not None, "Abstract heading not found", errors)
    abs_words = len(paras[abs_idx + 1].split()) if abs_idx is not None else 0
    _require(150 <= abs_words <= 250, f"Abstract word count {abs_words} outside [150, 250]", errors)

    full_ctx = _load_json(f"{FULL_CONTEXT}/comparison.json")
    audit_json = _load_json(f"{FULL_CONTEXT}/protocol_audit.json")
    sensitivity = _load_json(f"{FULL_CONTEXT}/quality_sensitivity.json")
    truncated = _load_json(f"{TRUNCATED}/comparison.json")
    truncated_sensitivity = _load_json(f"{TRUNCATED}/sensitivity_analysis.json")
    truncated_audit = _load_json(f"{TRUNCATED}/protocol_audit.json")

    cont = full_ctx["arm_metrics"]["continuous"]
    rel = full_ctx["arm_metrics"]["release"]
    bootstrap = full_ctx["paired_bootstrap"]["arms"]["continuous"]
    delta_mean = cont["mean_task_score_delta"]
    delta_ci = bootstrap["task_score_delta"]["ci95"]
    quality_ci = bootstrap["quality_vs_fullkv"]["ci95"]

    _require(abs(delta_mean - (-0.13195923767136913)) < 1e-9, "full-context delta mismatch", errors)
    _require(abs(bootstrap["task_score_delta"]["mean"] - (-0.13218995104784564)) < 1e-9,
             "full-context bootstrap delta mean mismatch", errors)
    _require(abs(delta_ci[0] - (-0.17706318365103793)) < 1e-9, "full-context CI lower mismatch", errors)
    _require(abs(delta_ci[1] - (-0.08929233137193104)) < 1e-9, "full-context CI upper mismatch", errors)
    _require(rel["mean_task_score"] == cont["mean_task_score"], "release differs from continuous", errors)
    _require(full_ctx["release_vs_continuous"]["all_outputs_identical"] is True,
             "release/continuous outputs differ", errors)
    _require(audit_json["status"] == "quality_protocol_audit_pass", "full-context audit not pass", errors)
    _require(audit_json["memory_gate_pass"] is True, "full-context memory gate not passed", errors)
    _require(audit_json["native_exact_token_match_rate"] == 1.0, "native identity broken", errors)
    peaks = audit_json["whole_card_memory_observation_mib"]
    _require(max(peaks.values()) <= 14336, f"peak above warning line: {peaks}", errors)
    _require(sensitivity["arms"]["continuous"]["improved"] == 16
             and sensitivity["arms"]["continuous"]["degraded"] == 72
             and sensitivity["arms"]["continuous"]["unchanged"] == 112,
             "full-context sensitivity counts mismatch", errors)
    _require(abs(truncated["arm_metrics"]["continuous"]["mean_task_score_delta"]
                 - (-0.031275)) < 1e-5, "truncated delta mismatch", errors)
    _require(abs(truncated["arm_metrics"]["full"]["mean_task_score"] - 0.242514) < 1e-5,
             "truncated full QA-F1 mismatch", errors)
    _require(abs(truncated["arm_metrics"]["continuous"]["mean_quality_vs_fullkv"]
                 - 0.737872) < 1e-5, "truncated token-F1 mismatch", errors)
    _require(truncated["arm_metrics"]["continuous"]["exact_token_match_rate"] == 0.535,
             "truncated exact-match mismatch", errors)
    counts = truncated_sensitivity["arms"]["continuous"]
    _require((counts["improved"], counts["degraded"], counts["unchanged"]) == (17, 40, 143),
             "truncated sensitivity counts mismatch", errors)
    _require(truncated_audit["status"] == "quality_protocol_audit_pass",
             "truncated protocol audit not pass", errors)

    required = [
        "0.370308", "0.238349", "0.131959", "0.177063", "0.089292", "0.573214",
        "0.896418", "0.435", "22,074", "0.242514", "0.211238", "0.031275", "0.929469",
    ]
    for sub in required:
        _require(sub in text, f"missing manuscript substring: {sub}", errors)

    forbidden = [
        "0.369455", "0.000854", "0.015648", "0.013712", "0.818091",
        "untruncated full-context quality is unchanged",
    ]
    for sub in forbidden:
        _require(sub not in text, f"fabricated or stale substring present: {sub}", errors)

    return {
        "status": "rev19_paper_audit_pass" if not errors else "rev19_paper_audit_fail",
        "docx": str(docx_path),
        "docx_sha256": hashlib.sha256(docx_path.read_bytes()).hexdigest(),
        "stats": {**stats, "abstract_words": abs_words},
        "full_context": {
            "delta": delta_mean,
            "delta_ci95": delta_ci,
            "quality_vs_fullkv": cont["mean_quality_vs_fullkv"],
            "quality_ci95": quality_ci,
            "exact_token_match_rate": cont["exact_token_match_rate"],
            "whole_card_peaks_mib": peaks,
        },
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", type=Path, default=DEFAULT_DOCX)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = audit(args.docx)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
