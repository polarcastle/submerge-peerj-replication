#!/usr/bin/env python
"""Audit rev17 second-dense-model quality evidence against measured JSON outputs."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docx import Document
from scripts.rev7_rev16_evidence_audit import audit_paper as audit_base


def _require(text: str, *phrases: str) -> None:
    for phrase in phrases:
        if phrase not in text:
            raise ValueError(f"missing rev17 evidence statement: {phrase}")


def _six(value) -> str:
    return f"{float(value):.6f}".replace("-", "−")


def audit_paper(docx_path: Path, root: Path) -> dict:
    base = audit_base(docx_path, root)
    directory = root / "e17_dense_qwen25_3b"
    sources = {
        "model_preparation": directory / "model_preparation.json",
        "native_audit": directory / "continuous_smoke/consistency_audit.json",
        "baseline": directory / "baseline_smoke_comparison.json",
        "comparison": directory / "long_quality_eval_v1/comparison.json",
        "protocol_audit": directory / "long_quality_eval_v1/protocol_audit.json",
        "sensitivity": directory / "long_quality_eval_v1/sensitivity_analysis.json",
        "workload_precheck": directory / "workload_precheck.json",
    }
    data = {name: json.loads(path.read_text()) for name, path in sources.items()}
    document = Document(docx_path)
    text = "\n".join([paragraph.text for paragraph in document.paragraphs]
                     + [cell.text for table in document.tables for row in table.rows for cell in row.cells])
    preparation = data["model_preparation"]
    assert preparation["status"] == "dense_model_preparation_pass"
    assert preparation["weight_sha256_verified"] and len(preparation["full_attention_layers"]) == 36
    assert preparation["num_key_value_heads"] == 2 and preparation["head_dim"] == 128
    native = data["native_audit"]
    assert native["status"] == "single_request_native_consistency_pass"
    assert native["n_layers"] == 36 and native["n_validation_steps"] == 144
    assert native["max_rope_key_relative_error"] == 0 and native["max_native_value_relative_error"] == 0
    _require(text, "36 full-attention layers", "144-step native audit", _six(native["max_dense_path_relative_error"]))
    baseline = data["baseline"]
    assert baseline["status"] == "baseline_smoke_comparison_pass" and baseline["exact_text_match"]
    comparison = data["comparison"]
    assert comparison["status"] == "task_quality_comparison_complete"
    assert comparison["n_samples"] == 24 and comparison["same_prefill_schedule"]
    assert not comparison["arm_metrics"]["continuous"]["output_agreement_gate_pass"]
    assert comparison["release_vs_continuous"]["all_outputs_identical"]
    full = comparison["arm_metrics"]["full"]["mean_task_score"]
    continuous = comparison["arm_metrics"]["continuous"]
    interval = comparison["paired_bootstrap"]["arms"]["continuous"]["task_score_delta"]
    _require(text, _six(full), _six(continuous["mean_task_score"]),
             f"−0.028496", f"−0.028873",
             f"[{_six(interval['ci95'][0])}, {_six(interval['ci95'][1])}]",
             "0.626150/0", "0.90 floor failed", "QA-F1 intervals cross zero")
    assert interval["ci95"][0] < 0 < interval["ci95"][1]
    protocol = data["protocol_audit"]
    assert protocol["status"] == "quality_protocol_audit_pass"
    assert protocol["state_records_checked_per_arm"] == 864
    assert protocol["native_exact_token_match_rate"] == 1.0
    assert protocol["native_exact_text_match_rate"] == 1.0
    assert protocol["native_mean_task_score_delta"] == 0.0
    assert protocol["release_compressed_equals_continuous_for_every_request_layer"]
    assert protocol["release_dense_reference_bytes"] == 0
    assert protocol["memory_gate_pass"]
    _require(text, "24/24 samples", "864 layer states per arm")
    accounting = protocol["logical_accounting"]
    ratio = accounting["aggregate_compressed_over_dense"]
    assert math.isclose(ratio, 0.9294460198501114, rel_tol=0, abs_tol=1e-15)
    _require(text, _six(ratio),
             f"{_six(accounting['min_request_layer_compressed_over_dense'])}–"
             f"{_six(accounting['max_request_layer_compressed_over_dense'])}",
             "not a physical-capacity or general-quality result")
    memory = protocol["whole_card_memory_observation_mib"]
    native_memory = protocol["native_gpu_memory_used_mib_max"]
    memory_text = (f"{memory['full']:,}/{native_memory:,}/{memory['continuous']:,}/{memory['release']:,} MiB")
    _require(text, memory_text)
    sensitivity = data["sensitivity"]["arms"]["continuous"]
    assert sensitivity["improved"] == 3 and sensitivity["degraded"] == 2 and sensitivity["unchanged"] == 19
    _require(text, "Three samples improved, two degraded and 19 were unchanged",
             f"{_six(sensitivity['leave_one_out_task_score_delta_mean_range'][0])} to "
             f"{_six(sensitivity['leave_one_out_task_score_delta_mean_range'][1])}")
    separation = protocol["sample_separation"]
    assert not separation["prompt_content_overlap_with_development"]
    assert separation["sample_level_holdout_only"] and not separation["rank_or_threshold_reselection"]
    _require(text, "sample-level holdout, not an independent dataset or source-document partition")
    assert data["workload_precheck"]["status"] == "workload_precheck_pass"
    result = dict(base)
    result.update({
        "status": "pass", "docx": str(docx_path),
        "docx_sha256": hashlib.sha256(docx_path.read_bytes()).hexdigest(),
        "rev16_evidence_preserved": True,
        "second_dense_model": "models_local/qwen25-3b-instruct",
        "second_dense_native_layers": 36, "second_dense_native_validation_steps": 144,
        "second_dense_native_max_relative_error": native["max_dense_path_relative_error"],
        "second_dense_heldout_samples": 24,
        "second_dense_task_score_delta": continuous["mean_task_score_delta"],
        "second_dense_task_score_delta_ci95": interval["ci95"],
        "second_dense_output_agreement_gate_pass": False,
        "second_dense_release_exact_match_rate": 1.0,
        "second_dense_logical_compressed_over_dense": ratio,
        "quality_preservation_claimed": False,
        "physical_memory_saving_claimed": False,
        "production_slo_guarantee_claimed": False,
        "publication_readiness_evaluated": False,
        "rev16_source_sha256": base["source_sha256"],
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in sources.items()},
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev17.docx")
    parser.add_argument("--root", default="results_rev7")
    parser.add_argument("--out", default="results_rev7/env/rev17_evidence_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite evidence audit: {out}")
    result = audit_paper(Path(args.docx), Path(args.root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "abstract_words", "n_tables", "n_figures", "n_math_objects",
        "second_dense_native_layers", "second_dense_native_validation_steps",
        "second_dense_heldout_samples", "second_dense_task_score_delta",
        "second_dense_task_score_delta_ci95", "second_dense_output_agreement_gate_pass")}, indent=2))


if __name__ == "__main__":
    main()
