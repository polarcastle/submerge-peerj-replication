from pathlib import Path

from reproduce_review4_result import run


ROOT = Path(__file__).resolve().parents[2]


def test_packaged_review4_evidence_recomputes_without_hiding_memory_failure():
    result = run(ROOT)
    assert result["status"] == "review4_closure_reproduction_partial_memory_blocked"
    assert result["quality_path_checks"]["full_kv_matches_native_prefix_all_18"] is True
    assert result["quality_path_checks"]["hybrid_fuzzy_matches_submerge_only"] is True
    assert result["runtime"]["n_complete_rounds"] == 2
    assert result["runtime"]["full_protocol_complete"] is False
    assert result["runtime"]["full_memory_warning_gate_pass"] is False
    assert result["runtime"]["failed_arm_peak_mib"] == 14354
    assert result["layer_screening"]["admitted_layers"] == 23
    assert result["retrieval"]["closed_set_target_top1"] == 1.0
    assert result["retrieval"]["lodo_final_eligible_candidates"] == 0
    assert result["physical_memory_saving_claimed"] is False
