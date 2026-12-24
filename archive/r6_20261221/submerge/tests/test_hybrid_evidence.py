import json
from pathlib import Path

import pytest

from reproduce_hybrid_result import run
from scripts.rev7_hybrid_evidence import run as package_evidence


ROOT = Path(__file__).resolve().parents[2]


def test_native_eviction_micro_evidence_recomputes_from_raw_records():
    result = run(ROOT)
    assert result["status"] == "hybrid_native_eviction_micro_reproduction_pass"
    assert result["n_documents"] == 12
    assert result["n_fuzzy_cohorts"] == 6
    assert result["n_merged_member_layers"] > 0
    assert all(result["output_path_gates"].values())
    assert result["native_prefix_reused_tokens"] == 11520
    assert result["native_prefix_resets_per_arm"] == 12
    assert result["logical_bytes"]["hybrid_saving_vs_prefix_only"] > 0
    assert result["logical_bytes"]["hybrid_saving_vs_independent_fuzzy_svd"] > 0
    assert result["vector_retrieval"]["recall_at_8"] == 1.0
    assert result["vector_retrieval"]["top1"] == 1.0
    assert result["vector_retrieval"]["candidate_fields"] == "context"
    assert result["vector_retrieval"]["canonicalize_instruction"] is True
    assert result["vector_retrieval"]["baseline_comparison"]["coarse_member_recall_at_8"] == pytest.approx(4 / 6)
    assert result["quality_reference_answer_scorer"]["hybrid"]["n"] == 12
    index = json.loads((ROOT / "evidence/hybrid_native_eviction/full/index.json").read_text())
    assert index["feature_cache_included"] is False
    assert index["vector_input_prompt_sha256_match"] is True
    assert all(row["whole_card_peak_mib"] <= 14336 for row in result["runtime"].values())
    assert result["physical_memory_saving_claimed"] is False
    assert result["production_performance_claim_allowed"] is False


def test_evidence_packager_rejects_failed_memory_gate(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "comparison.json").write_text(json.dumps(
        {"path_output_gate_pass": True, "memory_warning_gate_pass": False}))
    with pytest.raises(ValueError, match="fully audited"):
        package_evidence(source, tmp_path / "out", tmp_path / "protocol.json")
