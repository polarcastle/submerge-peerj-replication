#!/usr/bin/env python
"""Audit corrected serving and bounded memory numbers in the English manuscript."""
import argparse
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

from docx import Document


def _close(actual, expected):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=5.1e-7):
        raise ValueError(f"paper value {actual} differs from source {expected}")


def audit_paper(docx_path: Path, slo_root: Path, memory_path: Path) -> dict:
    summary = json.loads((slo_root / "slo_summary.json").read_text())
    memory = json.loads(memory_path.read_text())
    doc = Document(docx_path)
    table_index, table = next((index, table) for index, table in enumerate(doc.tables)
                              if "Independent SVD" in [cell.text for cell in table.rows[0].cells])
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    comparisons = [json.loads((slo_root / f"round_{index}" / "comparison.json").read_text())
                   for index in range(3)]
    if len(rows) != 7 or any(len(row) != 5 for row in rows):
        raise ValueError("unexpected corrected serving table shape")
    for column, name in ((1, "native"), (2, "independent_svd"), (3, "cohort")):
        _close(rows[1][column], statistics.median(
            comparison["metrics"][name]["throughput_completion_tokens_per_s"]
            for comparison in comparisons))
        _close(rows[2][column], summary["arms"][name]["median_ttft_ms_p50"])
        _close(rows[3][column], summary["arms"][name]["median_tpot_ms_p50"])
        _close(rows[5][column], summary["arms"][name]["min_token_f1_vs_independent"])
        _close(rows[6][column], summary["arms"][name]["median_round_slo_goodput_requests_per_s"])
    ratios = [comparison["storage_comparison"]["logical_cohort_over_independent"]
              for comparison in comparisons]
    for actual, expected in zip(rows[4][3].split("–"), (min(ratios), max(ratios))):
        _close(actual, expected)
    cohort_throughput = statistics.median(
        comparison["metrics"]["cohort"]["throughput_completion_tokens_per_s"]
        for comparison in comparisons)
    independent_throughput = statistics.median(
        comparison["metrics"]["independent_svd"]["throughput_completion_tokens_per_s"]
        for comparison in comparisons)
    _close(rows[1][4].split(";")[1].split("×")[0].strip(),
           cohort_throughput / independent_throughput)
    paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs]
    text = "\n".join(paragraphs)
    for required in ("single-row prefill/decode", "33,325,056 B", "35,991,552/56,623,104 B",
                     "0.4375", "not an isolated ablation", "not production capacity"):
        if required not in text:
            raise ValueError(f"missing corrected-evidence statement: {required}")
    if "17.48–20.03%" in text:
        raise ValueError("stale mixed-path storage range remains in the manuscript")
    abstract = next(text for text in paragraphs[paragraphs.index("Abstract") + 1:] if text)
    with zipfile.ZipFile(docx_path) as archive:
        math_objects = archive.read("word/document.xml").count(b"<m:oMath>")
    if memory["allocated_bytes_reduction_observed"] != 35991552 \
            or memory["reserved_bytes_reduction_observed"] != 56623104 \
            or memory["dense_reference_bytes_released"] != 33325056 \
            or memory["physical_memory_saving_claimed"]:
        raise ValueError("memory source does not match the bounded observation")
    return {
        "status": "pass",
        "docx": str(docx_path),
        "docx_sha256": hashlib.sha256(docx_path.read_bytes()).hexdigest(),
        "abstract_words": len(abstract.split()),
        "n_tables": len(doc.tables),
        "n_figures": len(doc.inline_shapes),
        "n_math_objects": math_objects,
        "table_index": table_index,
        "table_rows": rows,
        "storage_ratio_range": [min(ratios), max(ratios)],
        "cohort_over_independent_throughput": cohort_throughput / independent_throughput,
        "memory_observation": memory,
        "source_sha256": {
            "slo_summary": hashlib.sha256((slo_root / "slo_summary.json").read_bytes()).hexdigest(),
            "memory_analysis": hashlib.sha256(memory_path.read_bytes()).hexdigest(),
        },
        "task_quality_evaluated": False,
        "production_slo_guarantee_claimed": False,
        "publication_readiness_evaluated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev19.docx")
    parser.add_argument("--slo_root", default="results_rev7/e15_submerge_serving_slo_corrected")
    parser.add_argument("--memory_analysis", default="results_rev7/e15_submerge_latent_binding/release_memory_analysis.json")
    parser.add_argument("--out", default="results_rev7/env/rev19_slo_trace_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite paper audit: {out}")
    result = audit_paper(Path(args.docx), Path(args.slo_root), Path(args.memory_analysis))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "abstract_words", "n_tables", "n_figures", "n_math_objects",
                       "storage_ratio_range", "cohort_over_independent_throughput")}, indent=2))


if __name__ == "__main__":
    main()
