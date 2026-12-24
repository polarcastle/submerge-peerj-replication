import json

import pytest

from scripts import rev7_review4_cpu_offload_audit as module
from scripts import rev7_reader_revision_audit as reader_module
from scripts import rev7_peerj_reference_format_audit as reference_module
from scripts import rev7_hybrid_manifest as manifest_module


def _run(tmp_path, peak=14258, confirm_offload=True):
    run = tmp_path / "run"
    output = run / "repeats/round_00/micro_00_prefix/prefix_only"
    output.mkdir(parents=True)
    protocol = {
        "experiment_id": "review4_cpu_offload_smoke_v1",
        "unchanged_fixed_inference": {
            "cpu_offload_gb": 2.0,
            "cpu_offload_backend": "auto",
            "whole_card_peak_warning_mib": 14336,
        },
        "component_protocol": {"arm_processes": 1, "measured_outputs_expected": 1},
    }
    (run / "protocol.json").write_text(json.dumps(protocol))
    (output / "summary.json").write_text(json.dumps({
        "cpu_offload_gb": 2.0, "offload_backend": "auto",
        "gpu_memory_used_mib_max": peak, "wall_ms": 1000.0, "n_ok": 1,
    }))
    (output / "server.log").write_text(
        "Total CPU offloaded parameters: 2.04\n" if confirm_offload else "no offload confirmation\n")
    (run / "execution_repeat_sliced.jsonl").write_text(json.dumps({
        "arm": "prefix_only",
        "output": "/remote/results/repeats/round_00/micro_00_prefix/prefix_only",
        "summary_sha256": "summary-hash",
    }) + "\n")
    return run


def _preflight():
    return {"all_original_path_token_match": True, "n_matching_original_paths": 1}


def test_cpu_offload_audit_checks_actual_configuration_and_output(monkeypatch, tmp_path):
    run = _run(tmp_path)
    monkeypatch.setattr(module, "audit_sliced", lambda source, run: (_preflight(), [{}]))
    result = module.audit_cpu_offload(tmp_path / "source", run)
    assert result["status"] == "review4_cpu_offload_smoke_pass"
    assert result["max_peak_mib"] == 14258
    assert result["offload_confirmed_in_every_server_log"] is True
    assert result["five_round_protocol_complete"] is False


def test_cpu_offload_audit_preserves_memory_warning_failure(monkeypatch, tmp_path):
    run = _run(tmp_path, peak=14354)
    monkeypatch.setattr(module, "audit_sliced", lambda source, run: (_preflight(), [{}]))
    result = module.audit_cpu_offload(tmp_path / "source", run)
    assert result["status"] == "review4_cpu_offload_smoke_failed"
    assert result["memory_warning_gate_pass"] is False


def test_cpu_offload_audit_requires_engine_confirmation(monkeypatch, tmp_path):
    run = _run(tmp_path, confirm_offload=False)
    monkeypatch.setattr(module, "audit_sliced", lambda source, run: (_preflight(), [{}]))
    with pytest.raises(ValueError, match="did not confirm actual CPU"):
        module.audit_cpu_offload(tmp_path / "source", run)


def _memory_run(tmp_path, token_mismatch=False):
    import hashlib

    run = tmp_path / "memory"
    original = tmp_path / "original"
    output = run / "original_micro03_hybrid"
    output.mkdir(parents=True)
    original.mkdir()
    records = []
    for index in range(3):
        records.append({
            "phase": "measurement", "status": "ok", "completion_tokens": 128,
            "output_token_ids": [index] * 128, "text": "output", "prompt_tokens": 10,
            "workload": {"request_id": f"r{index}", "prompt_sha256": f"hash{index}"},
        })
    (original / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    original_summary = {
        "status": "production_server_smoke_pass", "max_tokens": 128, "ignore_eos": True,
        "n_ok": 3, "n_failed": 0, "gpu_memory_used_mib_max": 14354,
        "submerge_multi_audit": {"merged_layer_ids": [19, 23]},
    }
    (original / "summary.json").write_text(json.dumps(original_summary))
    new_records = list(records)
    if token_mismatch:
        new_records[0] = dict(records[0], output_token_ids=[99] * 128)
    (output / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in new_records))
    (output / "summary.json").write_text(json.dumps({
        **original_summary, "gpu_memory_used_mib_max": 14208,
        "cpu_offload_gb": 2.0, "offload_backend": "auto",
        "native_prefix": {"n_cache_hit_events": 1},
        "rounds": [{"native_prefix_resets": [{"success": True}, {"success": True}]}],
    }))
    (output / "server.log").write_text("Total CPU offloaded parameters: 2.04\n")
    protocol = {
        "status": "frozen_before_cpu_offload_memory_check",
        "experiment_id": "review4_cpu_offload_memory_only_v1",
        "source": {"original_summary_sha256": hashlib.sha256(
            (original / "summary.json").read_bytes()).hexdigest()},
        "intervention": {"cpu_offload_gb": 2.0, "cpu_offload_backend": "auto"},
        "acceptance": {
            "required_n_ok": 3, "required_original_path_token_matches": 3,
            "required_native_prefix_hits": 1, "required_successful_fuzzy_resets": 2,
            "whole_card_peak_warning_mib": 14336,
        },
    }
    (run / "protocol.json").write_text(json.dumps(protocol))
    return run, original


def test_memory_only_audit_rechecks_original_failed_arm(tmp_path):
    run, original = _memory_run(tmp_path)
    result = module.audit_memory_only(run, original)
    assert result["status"] == "review4_cpu_offload_memory_only_pass"
    assert result["observed_peak_delta_mib"] == -146
    assert all(result["original_path_token_matches"].values())


def test_memory_only_audit_rejects_token_regression(tmp_path):
    run, original = _memory_run(tmp_path, token_mismatch=True)
    result = module.audit_memory_only(run, original)
    assert result["status"] == "review4_cpu_offload_memory_only_failed"
    assert result["checks"]["token_match"] is False


def test_partial_audit_separates_completed_checks_from_full_completion(monkeypatch, tmp_path):
    run = _run(tmp_path)
    protocol = json.loads((run / "protocol.json").read_text())
    protocol["component_protocol"]["arm_processes"] = 2
    protocol["component_protocol"]["measured_outputs_expected"] = 2
    (run / "protocol.json").write_text(json.dumps(protocol))
    monkeypatch.setattr(module, "audit_sliced", lambda source, run: (_preflight(), [{}]))
    result = module.audit_cpu_offload(tmp_path / "source", run)
    assert result["status"] == "review4_cpu_offload_smoke_partial"
    assert result["all_original_path_token_match"] is True
    assert result["all_required_original_path_token_match"] is False
    assert result["completed_processes_memory_warning_gate_pass"] is True
    assert result["memory_warning_gate_pass"] is False


def test_reader_revision_current_manuscript_constraints():
    dist = reader_module.review_root()
    result = reader_module.audit(
        dist / "SubMerge_PeerJ_Computer_Science.docx",
        dist / "SubMerge_PeerJ_Computer_Science.pdf",
    )
    assert result["status"] == "reader_revision_format_pass"
    assert result["checks"]["algorithm1_native_subscripts"] is True
    assert result["checks"]["algorithm1_native_superscripts"] is True
    assert result["checks"]["algorithm1_no_literal_subscript_markup"] is True
    assert result["main_body_with_tables_words"] <= 10000
    assert result["uncited_references"] == []

    reference_dist = reference_module.review_root()
    assert reference_dist == dist
    assert reference_module.DOCX_NAME == "SubMerge_PeerJ_Computer_Science.docx"
    assert not list(dist.glob("SubMerge_PeerJ_Computer_Science_正式发表参考文献*.docx"))
    reference_result = reference_module.audit(
        reference_dist / reference_module.DOCX_NAME,
        reference_dist / reference_module.PDF_NAME,
    )
    assert reference_result["status"] == "peerj_reference_format_pass"
    assert reference_result["n_references"] == 50
    assert reference_result["n_dois"] == 23
    assert reference_result["pdf_pages"] <= 28


def test_reader_revision_reference_tokens_and_whitespace(tmp_path):
    assert reader_module.reference_token("Dao T, Fu DY, Ermon S (2022) FlashAttention") == "Dao et al. 2022"
    assert reader_module.reference_token("Björck Å, Golub GH (1973) Angles") == "Björck and Golub 1973"
    references = ["Yan X, Li Z, Zhang T, et al (2025) ReCalKV"]
    assert reader_module.uncited_references(references, "Yan et al.\u00a02025") == []

    expected = reference_module.expected_references()
    tokens = reference_module.citation_tokens(expected)
    assert "Regmi and Pun 2024" in tokens
    assert "Johnson, Douze & Jégou 2021" in tokens
    assert "Lesens, Rakhshan & Rabusseau 2026" in tokens
    assert "Liu A et al. 2024" in tokens and "Liu Z et al. 2024" in tokens
    invalid = list(expected)
    invalid[0] = invalid[0].replace("Ainslie J,", "Ainslie J et al.,")
    invalid_checks = reference_module.reference_list_checks(invalid)
    assert invalid_checks["full_author_lists"] is False
    assert invalid_checks["verified_reference_text_exact"] is False

    for name in ("paper.docx", "~$paper.docx", "paper.docx:Zone.Identifier"):
        (tmp_path / name).write_bytes(b"test")
    for directory in ("demo.egg-info", "build", ".venv"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "generated.txt").write_text("generated")
    _, count = manifest_module.write_manifest(tmp_path, "manifest.sha256")
    assert count == 1
    manifest_text = (tmp_path / "manifest.sha256").read_text()
    assert "paper.docx" in manifest_text
    assert "~$" not in manifest_text
    assert "Zone.Identifier" not in manifest_text
    assert "egg-info" not in manifest_text
    assert "generated.txt" not in manifest_text
