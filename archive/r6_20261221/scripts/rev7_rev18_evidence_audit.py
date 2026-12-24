#!/usr/bin/env python
"""Audit rev18 complete-qasper evidence against measured JSON outputs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docx import Document
from scripts.rev7_rev17_evidence_audit import audit_paper as audit_base


def _require(text: str, *phrases: str) -> None:
    for phrase in phrases:
        if phrase not in text:
            raise ValueError(f"missing rev18 evidence statement: {phrase}")


def _six(value) -> str:
    return f"{float(value):.6f}".replace("-", "−")


def _compact(value) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".").replace("-", "−")


def audit_paper(docx_path: Path, root: Path) -> dict:
    base = audit_base(docx_path, root)
    directory = root / "e17_dense_qwen25_3b/full_qasper_v1"
    sources = {
        "protocol": directory / "protocol.json",
        "comparison": directory / "comparison.json",
        "protocol_audit": directory / "protocol_audit.json",
        "sensitivity": directory / "sensitivity_analysis.json",
    }
    data = {name: json.loads(path.read_text()) for name, path in sources.items()}
    document = Document(docx_path)
    text = "\n".join([paragraph.text for paragraph in document.paragraphs]
                     + [cell.text for table in document.tables for row in table.rows for cell in row.cells])
    protocol = data["protocol"]
    assert protocol["tasks"] == ["qasper"] and protocol["n_per_task"] == 200
    assert protocol["max_input_tokens"] == 2048 and protocol["max_new_tokens"] == 64
    assert protocol["rK"] == 96 and protocol["rV"] == 128
    assert protocol["max_num_seqs"] == 1 and protocol["ignore_eos"] is False
    assert protocol["absolute_task_metric_gate"] is None
    comparison = data["comparison"]
    assert comparison["status"] == "task_quality_comparison_complete"
    assert comparison["n_samples"] == 200 and comparison["same_prefill_schedule"]
    assert comparison["protocol_preregistered"] and comparison["tasks"] == ["qasper"]
    assert comparison["release_vs_continuous"]["all_outputs_identical"]
    continuous = comparison["arm_metrics"]["continuous"]
    release = comparison["arm_metrics"]["release"]
    assert continuous["mean_task_score"] == release["mean_task_score"]
    interval = comparison["paired_bootstrap"]["arms"]["continuous"]["task_score_delta"]
    assert comparison["paired_bootstrap"]["evaluated"]
    assert comparison["paired_bootstrap"]["n_boot"] == 2000
    gate_text = "passed" if continuous["output_agreement_gate_pass"] else "failed"
    _require(text, "Qwen2.5-1.5B/3B-Instruct")
    _require(text, "200-sample qasper", "2048-token truncation",
             _six(comparison["arm_metrics"]["full"]["mean_task_score"]),
             _six(continuous["mean_task_score"]), _six(continuous["mean_task_score_delta"]),
             _six(interval["mean"]),
             f"[{_six(interval['ci95'][0])}, {_six(interval['ci95'][1])}]",
             f"{_six(continuous['mean_quality_vs_fullkv'])}/{_compact(continuous['min_quality_vs_fullkv'])}",
             f"exact token match was {_compact(continuous['exact_token_match_rate'])}",
             f"the 0.90 floor {gate_text}")
    protocol_audit = data["protocol_audit"]
    assert protocol_audit["status"] == "quality_protocol_audit_pass"
    assert protocol_audit["n_samples"] == 200
    assert protocol_audit["state_records_checked_per_arm"] == 7200
    assert protocol_audit["native_exact_token_match_rate"] == 1.0
    assert protocol_audit["native_exact_text_match_rate"] == 1.0
    assert protocol_audit["native_mean_task_score_delta"] == 0.0
    assert protocol_audit["release_compressed_equals_continuous_for_every_request_layer"]
    assert protocol_audit["release_dense_reference_bytes"] == 0
    assert protocol_audit["memory_gate_pass"]
    _require(text, "200/200 samples", "7200 layer states per arm")
    accounting = protocol_audit["logical_accounting"]
    ratio = accounting["aggregate_compressed_over_dense"]
    _require(text, _six(ratio),
             f"{_six(accounting['min_request_layer_compressed_over_dense'])}–"
             f"{_six(accounting['max_request_layer_compressed_over_dense'])}",
             "not a physical-capacity or general-quality result",
             "not the full official LongBench protocol")
    memory = protocol_audit["whole_card_memory_observation_mib"]
    native_memory = protocol_audit["native_gpu_memory_used_mib_max"]
    memory_text = (f"{memory['full']:,}/{native_memory:,}/{memory['continuous']:,}/{memory['release']:,} MiB")
    _require(text, memory_text)
    sensitivity = data["sensitivity"]["arms"]["continuous"]
    assert sensitivity["improved"] + sensitivity["degraded"] + sensitivity["unchanged"] == 200
    _require(text,
             f"{sensitivity['improved']} samples improved, {sensitivity['degraded']} degraded "
             f"and {sensitivity['unchanged']} were unchanged",
             f"{_six(sensitivity['leave_one_out_task_score_delta_mean_range'][0])} to "
             f"{_six(sensitivity['leave_one_out_task_score_delta_mean_range'][1])}")
    result = dict(base)
    result.update({
        "status": "pass", "docx": str(docx_path),
        "docx_sha256": hashlib.sha256(docx_path.read_bytes()).hexdigest(),
        "rev17_evidence_preserved": True,
        "full_qasper_samples": 200,
        "full_qasper_task_score_delta": continuous["mean_task_score_delta"],
        "full_qasper_task_score_delta_ci95": interval["ci95"],
        "full_qasper_output_agreement_gate_pass": continuous["output_agreement_gate_pass"],
        "full_qasper_release_exact_match_rate": comparison["release_vs_continuous"]["exact_token_match_rate"],
        "full_qasper_layer_states_per_arm": 7200,
        "full_qasper_logical_compressed_over_dense": ratio,
        "quality_preservation_claimed": False,
        "physical_memory_saving_claimed": False,
        "production_slo_guarantee_claimed": False,
        "publication_readiness_evaluated": False,
        "rev17_source_sha256": base["source_sha256"],
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in sources.items()},
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev18.docx")
    parser.add_argument("--root", default="results_rev7")
    parser.add_argument("--out", default="results_rev7/env/rev18_evidence_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite evidence audit: {out}")
    result = audit_paper(Path(args.docx), Path(args.root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "abstract_words", "n_tables", "n_figures", "n_math_objects",
        "full_qasper_samples", "full_qasper_task_score_delta",
        "full_qasper_task_score_delta_ci95", "full_qasper_output_agreement_gate_pass",
        "full_qasper_layer_states_per_arm")}, indent=2))


if __name__ == "__main__":
    main()
