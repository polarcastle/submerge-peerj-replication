from collections import Counter
from pathlib import Path

import pytest

from scripts.rev7_review4_layer_audit import audit_layers
from scripts.rev7_review4_quality import token_id_f1
from scripts.rev7_review4_runtime import expected_execution_order, run_statistics
from scripts.rev7_review4_sliced_runtime import expected_sliced_order


ROOT = Path(__file__).resolve().parents[2]


def test_every_original_layer_decision_has_thresholds_and_actual_bytes():
    summary, rows = audit_layers(ROOT / "evidence/hybrid_native_eviction/full")
    assert summary["n_member_layer_decisions"] == 48
    assert summary["admitted_layers"] == 23
    assert summary["formal_gate"]["formal_400_400_gate_satisfied"] is False
    assert summary["formal_gate"]["mcnemar_p"] == pytest.approx(0.38331031799316406)
    assert len(rows) == 48
    for row in rows:
        expected = row["similarity"] >= row["tau_s"] and row["projection_residual"] <= row["tau_rho"]
        assert row["frozen_mask"] == expected
        assert row["runtime_role"] == ("cohort_member" if expected else "independent_svd")
        assert row["actual_prefill_bytes"] > 0
        if not expected:
            assert row["rejection_reasons"]


def test_runtime_statistics_and_raw_token_overlap():
    result = run_statistics([1.0, 2.0, 3.0, 4.0, 5.0])
    assert result["mean"] == 3.0
    assert result["median"] == 3.0
    assert result["sample_standard_deviation"] == pytest.approx(1.5811388300841898)
    assert token_id_f1([1, 2, 2, 3], [2, 2, 4, 3]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        run_statistics([1.0, 2.0])


def test_original_master_and_member_prefill_ledgers_are_separated():
    import json
    from submerge.eval.vllm_request_registry import load_prompt_registry
    from submerge.workloads.course_qa import read_jsonl
    from scripts.rev7_review4_quality import _fuzzy_prefill_states
    for index in range(6):
        root = ROOT / "evidence/hybrid_native_eviction/full" / f"micro_{index:02d}"
        workload = {row["request_id"]: row for row in read_jsonl(root / "workload.jsonl")}
        registrations = load_prompt_registry(root / "registry_final.json").registrations
        by_hash = {row.content_hash: workload[row.envelope.request_id] for row in registrations}
        summary = json.loads((root / "hybrid/summary.json").read_text())
        actual, independent = _fuzzy_prefill_states(summary, by_hash)
        assert 0 < actual < independent


def test_interleaved_runtime_schedule_is_complete_and_balanced():
    order = expected_execution_order()
    assert len(order) == 90
    assert len(set(order)) == 90
    assert Counter(path.name for path in order) == {"prefix_only": 30, "submerge_only": 30, "hybrid": 30}
    for round_index in range(5):
        round_paths = [path for path in order if path.parts[1] == f"round_{round_index:02d}"]
        assert Counter(path.name for path in round_paths) == {"prefix_only": 6, "submerge_only": 6, "hybrid": 6}


def test_sliced_schedule_is_complete_and_balanced():
    order = expected_sliced_order()
    assert len(order) == 180
    assert len(set(order)) == 180
    assert Counter(Path(path).name for path in order) == {"prefix_only": 60, "submerge_only": 60, "hybrid": 60}
    for round_index in range(5):
        selected = [path for path in order if path.split("/")[1] == f"round_{round_index:02d}"]
        assert len(selected) == 36
        assert Counter(Path(path).name for path in selected) == {"prefix_only": 12, "submerge_only": 12, "hybrid": 12}
