import json
from types import SimpleNamespace

import pytest

import scripts.rev7_rev18_evidence_audit as audit


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _fixture(root, gate=False):
    directory = root / "e17_dense_qwen25_3b/full_qasper_v1"
    _write(directory / "protocol.json", {
        "tasks": ["qasper"], "n_per_task": 200, "max_input_tokens": 2048,
        "max_new_tokens": 64, "rK": 96, "rV": 128, "max_num_seqs": 1,
        "ignore_eos": False, "absolute_task_metric_gate": None})
    _write(directory / "comparison.json", {
        "status": "task_quality_comparison_complete", "n_samples": 200,
        "same_prefill_schedule": True, "protocol_preregistered": True, "tasks": ["qasper"],
        "release_vs_continuous": {"all_outputs_identical": True, "exact_token_match_rate": 1.0},
        "paired_bootstrap": {"evaluated": True, "n_boot": 2000, "arms": {"continuous": {
            "task_score_delta": {"mean": -0.051, "ci95": [-0.1, 0.01]}}}},
        "arm_metrics": {
            "full": {"mean_task_score": 0.25},
            "continuous": {"mean_task_score": 0.2, "mean_task_score_delta": -0.05,
                           "mean_quality_vs_fullkv": 0.75, "min_quality_vs_fullkv": 0.0,
                           "exact_token_match_rate": 0.25, "output_agreement_gate_pass": gate},
            "release": {"mean_task_score": 0.2}}})
    _write(directory / "protocol_audit.json", {
        "status": "quality_protocol_audit_pass", "n_samples": 200,
        "state_records_checked_per_arm": 7200, "native_exact_token_match_rate": 1.0,
        "native_exact_text_match_rate": 1.0, "native_mean_task_score_delta": 0.0,
        "release_compressed_equals_continuous_for_every_request_layer": True,
        "release_dense_reference_bytes": 0, "memory_gate_pass": True,
        "native_gpu_memory_used_mib_max": 13368,
        "whole_card_memory_observation_mib": {
            "full": 13862, "continuous": 13860, "release": 13450},
        "logical_accounting": {"aggregate_compressed_over_dense": 0.9,
                               "min_request_layer_compressed_over_dense": 0.89,
                               "max_request_layer_compressed_over_dense": 0.91}})
    _write(directory / "sensitivity_analysis.json", {"arms": {"continuous": {
        "improved": 10, "degraded": 20, "unchanged": 170,
        "leave_one_out_task_score_delta_mean_range": [-0.06, 0.02]}}})
    gate_text = "passed" if gate else "failed"
    text = (
        "Qwen2.5-1.5B/3B-Instruct. 200-sample qasper with 2048-token truncation. FullKV 0.250000, continuous 0.200000, "
        "difference −0.050000, bootstrap −0.051000, CI [−0.100000, 0.010000]. "
        f"Mean/min 0.750000/0, exact token match was 0.25 and the 0.90 floor {gate_text}. "
        "Release reproduced continuous outputs on 200/200 samples; 7200 layer states per arm. "
        "Ratio 0.900000 (0.890000–0.910000); not a physical-capacity or general-quality result; "
        "not the full official LongBench protocol. Peaks 13,862/13,368/13,860/13,450 MiB. "
        "10 samples improved, 20 degraded and 170 were unchanged; −0.060000 to 0.020000.")
    docx = root / "rev18.docx"
    docx.write_bytes(b"synthetic docx")
    return docx, text


def _run(monkeypatch, docx, root, text):
    monkeypatch.setattr(audit, "audit_base",
                        lambda *_: {"status": "pass", "source_sha256": {"rev17": "preserved"}})
    document = SimpleNamespace(paragraphs=[SimpleNamespace(text=text)], tables=[])
    monkeypatch.setattr(audit, "Document", lambda _: document)
    return audit.audit_paper(docx, root)


def test_rev18_audit_traces_complete_qasper(monkeypatch, tmp_path):
    docx, text = _fixture(tmp_path)
    result = _run(monkeypatch, docx, tmp_path, text)
    assert result["status"] == "pass"
    assert result["full_qasper_samples"] == 200
    assert result["full_qasper_output_agreement_gate_pass"] is False
    assert result["rev17_evidence_preserved"] is True
    assert result["rev17_source_sha256"] == {"rev17": "preserved"}


def test_rev18_audit_rejects_stale_gate_statement(monkeypatch, tmp_path):
    docx, _ = _fixture(tmp_path)
    stale_text = _fixture(tmp_path, gate=True)[1].replace("the 0.90 floor passed", "the 0.90 floor failed")
    with pytest.raises(ValueError, match="the 0.90 floor passed"):
        _run(monkeypatch, docx, tmp_path, stale_text)
