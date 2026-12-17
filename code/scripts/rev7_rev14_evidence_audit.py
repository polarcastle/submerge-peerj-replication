#!/usr/bin/env python
"""Audit rev14 bounded QA and cache evidence against measured JSON outputs."""
import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

from docx import Document


def _close(actual, expected, tolerance=5.1e-7):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"paper value {actual} differs from measured value {expected}")


def audit_paper(docx_path: Path, root: Path, expected_table_count: int = 12,
                expected_figure_count: int = 11, expected_math_objects: int = 545) -> dict:
    sources = {
        "quality_2b": root / "e15_vllm_quality_2b_expanded_v1/comparison.json",
        "quality_4b": root / "e15_vllm_quality_4b_expanded_v1/comparison.json",
        "memory_2b": root / "e15_submerge_latent_binding/release_memory_observation_2b_offline_v4.json",
        "stride_4b": root / "e15_submerge_latent_binding/retained_128_vs_release_stride_audit.json",
    }
    measurements = {name: json.loads(path.read_text()) for name, path in sources.items()}
    document = Document(docx_path)
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    text = "\n".join(paragraphs)
    table = next(table for table in document.tables
                 if table.rows[0].cells[0].text == "Model")
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    if len(rows) != 3 or any(len(row) != 5 for row in rows):
        raise ValueError("rev14 QA table must have a header and two model rows")
    for row, model, key in zip(rows[1:], ("Qwen3.5-2B", "Qwen3.5-4B"), ("quality_2b", "quality_4b")):
        source = measurements[key]
        if row[0] != model or source["n_samples"] != 24 \
                or not source["same_prefill_schedule"] or not source["protocol_preregistered"]:
            raise ValueError(f"invalid model or QA protocol: {model}")
        arms = source["arm_metrics"]
        if arms["continuous"] != arms["release"]:
            raise ValueError(f"continuous and release metrics differ: {model}")
        _close(row[1], arms["full"]["mean_task_score"])
        _close(row[2], arms["continuous"]["mean_task_score"])
        mean, minimum = row[3].split("/")
        _close(mean, arms["continuous"]["mean_quality_vs_fullkv"])
        _close(minimum, arms["continuous"]["min_quality_vs_fullkv"])
        if arms["continuous"]["output_agreement_gate_pass"]:
            raise ValueError("the negative QA gate was changed to a pass")
        interval = source["paired_bootstrap"]["arms"]["continuous"]["task_score_delta"]["ci95"]
        expected_interval = f"[{interval[0]:.6f}, {interval[1]:.6f}]".replace("-", "−")
        if row[4] != expected_interval or not interval[0] < 0 < interval[1]:
            raise ValueError(f"invalid QA-F1 interval for {model}: {row[4]}")
        release = source["release_vs_continuous"]
        if not release["all_outputs_identical"] or release["exact_token_match_rate"] != 1.0 \
                or release["mean_task_score_delta"] != 0.0:
            raise ValueError(f"release/continuous mismatch: {model}")
        protocol_path = sources[key].parent / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        if protocol["ignore_eos"] or protocol["max_input_tokens"] != 512 \
                or protocol["max_new_tokens"] != 64 or protocol["n_per_task"] != 8:
            raise ValueError(f"QA protocol changed for {model}")
    memory = measurements["memory_2b"]
    for value in (memory["release_vs_retained"]["max_allocated_bytes"],
                  memory["release_vs_retained"]["max_reserved_bytes"],
                  memory["release_vs_retained"]["dense_reference_bytes"]):
        if f"{value:,}" not in text:
            raise ValueError(f"missing bounded 2B memory observation: {value}")
    for value in (memory["raw_strided_span_ratio_release_vs_retained"],
                  measurements["stride_4b"]["raw_strided_span_bytes_pooled_over_retained"]):
        if str(value) not in text:
            raise ValueError(f"missing stride-aware address-span ratio: {value}")
    for required in ("logical view-element ratio", "not an isolated ablation",
                     "not production capacity", "24 paired samples", "zero minimum F1"):
        if required not in text:
            raise ValueError(f"missing evidence-boundary statement: {required}")
    for stale in ("actual view-byte ratio", "without quality loss, and achieves",
                  "one open-weight model"):
        if stale in text:
            raise ValueError(f"stale claim remains: {stale}")
    abstract = next(value for value in paragraphs[paragraphs.index("Abstract") + 1:] if value)
    with zipfile.ZipFile(docx_path) as archive:
        math_objects = archive.read("word/document.xml").count(b"<m:oMath>")
    if len(abstract.split()) > 250 or len(document.tables) != expected_table_count \
            or len(document.inline_shapes) != expected_figure_count \
            or math_objects != expected_math_objects:
        raise ValueError("paper structure changed unexpectedly")
    return {
        "status": "pass", "docx": str(docx_path),
        "docx_sha256": hashlib.sha256(docx_path.read_bytes()).hexdigest(),
        "abstract_words": len(abstract.split()),
        "n_tables": len(document.tables), "n_figures": len(document.inline_shapes),
        "n_math_objects": math_objects, "table_rows": rows,
        "negative_qa_result_preserved": True,
        "task_quality_evaluated": True,
        "task_quality_scope": "24 paired samples per model over three tasks; bounded LongBench-derived QA",
        "full_task_quality_certified": False,
        "physical_memory_saving_claimed": False,
        "production_slo_guarantee_claimed": False,
        "publication_readiness_evaluated": False,
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in sources.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev14.docx")
    parser.add_argument("--root", default="results_rev7")
    parser.add_argument("--out", default="results_rev7/env/rev14_evidence_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite evidence audit: {out}")
    result = audit_paper(Path(args.docx), Path(args.root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "abstract_words", "n_tables", "n_figures", "n_math_objects",
                       "negative_qa_result_preserved", "task_quality_scope")}, indent=2))


if __name__ == "__main__":
    main()
