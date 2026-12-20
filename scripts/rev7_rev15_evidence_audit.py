#!/usr/bin/env python
"""Audit rev15 dense, summary, rank and memory evidence against measured JSON outputs."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docx import Document
from scripts.rev7_rev14_evidence_audit import audit_paper as audit_base


def _require(text: str, *phrases: str) -> None:
    for phrase in phrases:
        if phrase not in text:
            raise ValueError(f"missing rev15 evidence statement: {phrase}")


def _six(value) -> str:
    return f"{float(value):.6f}"


def _f1(mean, minimum) -> str:
    return f"{_six(mean)}/{_six(minimum) if float(minimum) != 0 else '0'}"


def audit_paper(docx_path: Path, root: Path, expected_table_count: int = 12) -> dict:
    base = audit_base(docx_path, root, expected_table_count=expected_table_count)
    sources = {
        "gov_2b": root / "e15_vllm_quality_2b_gov_report_v1/comparison.json",
        "gov_4b": root / "e15_vllm_quality_4b_gov_report_v1/comparison.json",
        "rank_selection": root / "e15_rank_quality_4b_dev_v1/selection.json",
        "rank_heldout": root / "e15_rank_quality_4b_eval_v1/evaluation_audit.json",
        "dense_native": root / "e16_dense_qwen25_instruct/continuous_smoke/consistency_audit.json",
        "native_reference": root / "e16_dense_qwen25_instruct/long_quality_eval_v1/native_reference/comparison.json",
        "dense_development": root / "e16_dense_qwen25_instruct/long_quality_serial_dev/comparison.json",
        "dense_evaluation": root / "e16_dense_qwen25_instruct/long_quality_eval_v1/comparison.json",
        "dense_audit": root / "e16_dense_qwen25_instruct/long_quality_eval_v1/protocol_audit.json",
        "dense_precheck": root / "e16_dense_qwen25_instruct/evaluation_precheck.json",
        "base_diagnostic": root / "e16_dense_qwen25/baseline_diagnostic.json",
    }
    data = {name: json.loads(path.read_text()) for name, path in sources.items()}
    text = "\n".join(paragraph.text for paragraph in Document(docx_path).paragraphs)

    for key in ("gov_2b", "gov_4b"):
        source = data[key]
        assert source["n_samples"] == 4 and source["same_prefill_schedule"]
        assert source["protocol_preregistered"] and not source["paired_bootstrap"]["evaluated"]
        assert not source["arm_metrics"]["continuous"]["output_agreement_gate_pass"]
        assert source["release_vs_continuous"]["all_outputs_identical"]
        protocol = json.loads((sources[key].parent / "protocol.json").read_text())
        assert protocol["max_input_tokens"] == 2048 and protocol["max_new_tokens"] == 128
        assert not protocol["ignore_eos"]
        for arm in ("full", "continuous"):
            _require(text, _six(source["arm_metrics"][arm]["mean_task_score"]))
        metrics = source["arm_metrics"]["continuous"]
        _require(text, _f1(metrics['mean_quality_vs_fullkv'], metrics['min_quality_vs_fullkv']))

    selection = data["rank_selection"]
    assert selection["status"] == "rank_selection_frozen" and not selection["heldout_reselection_allowed"]
    expected_candidates = {
        "rank_096_128": "0.687500/0",
        "rank_128_192": "0.821429/0.285714",
        "rank_160_224": "0.865385/0.461538",
    }
    for candidate in selection["candidate_metrics"]:
        expected = expected_candidates[candidate["tag"]]
        actual = _f1(candidate['mean_quality_vs_fullkv'], candidate['min_quality_vs_fullkv'])
        if actual != expected:
            raise ValueError(f"rank candidate differs from the manuscript: {candidate['tag']}")
        _require(text, actual)
        assert not candidate["output_agreement_gate_pass"]
    assert selection["selected"]["rK"] == 160 and selection["selected"]["rV"] == 224
    heldout = data["rank_heldout"]
    assert heldout["status"] == "rank_evaluation_audit_pass" and not heldout["reselection_performed"]
    heldout_metrics = heldout["heldout_metrics"]["continuous"]
    assert heldout_metrics["mean_quality_vs_fullkv"] == 0.8214285714285714
    assert heldout_metrics["min_quality_vs_fullkv"] == 0.2857142857142857
    assert not heldout_metrics["output_agreement_gate_pass"]
    _require(text, "160/224", "0.821429/0.285714", "Each summary and rank group has only four samples")

    native = data["dense_native"]
    assert native["status"] == "single_request_native_consistency_pass"
    assert native["n_layers"] == 28 and native["n_validation_steps"] == 112
    assert native["max_rope_key_relative_error"] == 0 and native["max_native_value_relative_error"] == 0
    _require(text, "28 full-attention layers", _six(native["max_dense_path_relative_error"]))
    reference = data["native_reference"]
    assert reference["n_samples"] == 16 and reference["exact_token_match_rate"] == 1.0
    assert reference["exact_text_match_rate"] == 1.0 and reference["mean_task_score_delta"] == 0.0
    _require(text, "16 held-out inputs")

    development = data["dense_development"]
    dev_metrics = development["arm_metrics"]["continuous"]
    assert development["n_samples"] == 8 and development["same_prefill_schedule"]
    assert not dev_metrics["output_agreement_gate_pass"]
    _require(text, _f1(dev_metrics['mean_quality_vs_fullkv'], dev_metrics['min_quality_vs_fullkv']))

    evaluation = data["dense_evaluation"]
    metrics = evaluation["arm_metrics"]["continuous"]
    assert evaluation["n_samples"] == 16 and evaluation["same_prefill_schedule"]
    assert evaluation["paired_bootstrap"]["evaluated"]
    assert not metrics["output_agreement_gate_pass"]
    assert evaluation["release_vs_continuous"]["all_outputs_identical"]
    _require(text, _six(evaluation["arm_metrics"]["full"]["mean_task_score"]),
             _six(metrics["mean_task_score"]), f"+{_six(metrics['mean_task_score_delta'])}",
             _f1(metrics['mean_quality_vs_fullkv'], metrics['min_quality_vs_fullkv']))
    interval = evaluation["paired_bootstrap"]["arms"]["continuous"]
    _require(text, _six(interval["task_score_delta"]["mean"]),
             f"[{interval['task_score_delta']['ci95'][0]}, {interval['task_score_delta']['ci95'][1]}]",
             "not evidence of general quality preservation or an SVD denoising mechanism")

    audit = data["dense_audit"]
    assert audit["status"] == "instruct_heldout_evaluation_protocol_audit_pass"
    assert audit["state_records_checked_per_arm"] == 448 and audit["natural_eos_decode_counts_checked"]
    separation = audit["sample_separation"]
    assert not separation["prompt_content_overlap_with_development"]
    assert separation["sample_level_holdout_only"] and not separation["rank_or_threshold_reselection"]
    sensitivity = audit["quality"]["leave_one_out_task_score_delta_sensitivity"]
    _require(text, _six(sensitivity["top_three_positive_delta_share_of_net_delta"]),
             "5 improved, 1 degraded and 10 unchanged",
             "not an independent dataset or source-document partition")
    assert data["dense_precheck"]["status"] == "evaluation_protocol_precheck_pass"

    accounting = audit["logical_accounting"]
    ratio = accounting["aggregate_continuous_compressed_bytes"] / accounting["aggregate_continuous_dense_reference_bytes"]
    assert math.isclose(ratio, accounting["aggregate_compressed_over_dense"], rel_tol=0, abs_tol=1e-12)
    assert accounting["latent_bytes_per_token"] / accounting["dense_bytes_per_token"] == 0.875
    assert accounting["basis_bytes_per_layer"] == 114688
    assert accounting["logical_break_even_tokens"] == 896
    assert accounting["release_dense_reference_bytes"] == 0
    assert accounting["release_compressed_equals_continuous_for_every_request_layer"]
    _require(text, _six(ratio), f"{_six(accounting['min_request_layer_compressed_over_dense'])}–"
             f"{_six(accounting['max_request_layer_compressed_over_dense'])}",
             "114,688", "896 tokens", "0.875", "0.929× basis-inclusive logical bytes")
    memory = audit["whole_card_memory_observation_mib"]
    assert audit["memory_gate_pass"] and all(value <= 14336 for value in memory.values())
    for value in memory.values():
        _require(text, f"{value:,}")
    _require(text, "not physical-cache, stable-capacity, throughput or production-quality gains")

    diagnostic = data["base_diagnostic"]
    assert diagnostic["status"] == "base_model_diagnostic_complete"
    assert diagnostic["weight_sha256_matches_mirror_metadata"]
    assert diagnostic["native_vllm_exact_match_rate"] == 1.0 and diagnostic["hf_sdpa_exact_match_rate"] == 1.0
    assert not diagnostic["instruction_task_quality_claim_allowed_for_base_pilot"]
    _require(text, "base Qwen2.5-1.5B", "mechanism diagnostics", "task-score/fidelity divergence")
    for stale in ("dense-model transfer remains analytic", "All measurements use the Qwen3.5-2B/4B",
                  "End-to-end validation on a dense standard architecture"):
        if stale in text:
            raise ValueError(f"stale rev14 statement remains: {stale}")

    return {
        "status": "pass", "docx": str(docx_path),
        "docx_sha256": hashlib.sha256(docx_path.read_bytes()).hexdigest(),
        "abstract_words": base["abstract_words"], "n_tables": base["n_tables"],
        "n_figures": base["n_figures"], "n_math_objects": base["n_math_objects"],
        "rev14_evidence_preserved": True,
        "dense_native_layers": native["n_layers"],
        "dense_native_validation_steps": native["n_validation_steps"],
        "native_reference_exact_token_match_rate": reference["exact_token_match_rate"],
        "dense_evaluation_samples": evaluation["n_samples"],
        "dense_task_score_delta": metrics["mean_task_score_delta"],
        "dense_task_score_delta_ci95": interval["task_score_delta"]["ci95"],
        "dense_output_agreement_gate_pass": metrics["output_agreement_gate_pass"],
        "summary_and_rank_gates_pass": False,
        "task_score_improvement_generalized": False,
        "logical_compressed_over_dense": ratio,
        "physical_memory_saving_claimed": False,
        "production_slo_guarantee_claimed": False,
        "publication_readiness_evaluated": False,
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in sources.items()},
        "rev14_source_sha256": base["source_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev15.docx")
    parser.add_argument("--root", default="results_rev7")
    parser.add_argument("--out", default="results_rev7/env/rev15_evidence_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite evidence audit: {out}")
    result = audit_paper(Path(args.docx), Path(args.root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "abstract_words", "n_tables", "n_figures", "n_math_objects",
        "dense_evaluation_samples", "dense_task_score_delta", "dense_task_score_delta_ci95",
        "dense_output_agreement_gate_pass", "logical_compressed_over_dense")}, indent=2))


if __name__ == "__main__":
    main()
