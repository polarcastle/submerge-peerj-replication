from copy import deepcopy

import pytest

from scripts.rev7_vllm_submerge_audit import consistency_audit
from submerge.constants import FULL_ATTN_LAYERS


def _summary():
    records = []
    for layer in FULL_ATTN_LAYERS:
        step = {"decode_step": 0, "cached_tokens": 8, "dense_path_relative_error": 0.001,
                "active_relative_error": 0.1, "rope_key_relative_error": 0.0,
                "native_value_relative_error": 0.0}
        records.append({
            "production_compression_enabled": True,
            "attention_uses_compressed_reconstruction": True,
            "native_paged_attention_bypassed": True,
            "reference_storage_not_freed": True,
            "active_merge_enabled": False,
            "layer": {"layer_idx": layer, "decode_steps": 0, "tokens": 8, "prefill_count": 1,
                      "active_relative_error": 0.1, "validation_history": [step],
                      "compressed_bytes": 1000, "dense_reference_bytes": 2000},
        })
    return {"status": "submerge_active_smoke_pass", "shadow_records": records}


def test_consistency_audit_checks_all_layers_and_retained_reference():
    result = consistency_audit(_summary())
    assert result["status"] == "single_request_native_consistency_pass"
    assert result["n_layers"] == 8
    assert result["n_validation_steps"] == 8
    assert result["max_dense_path_relative_error"] == 0.001
    assert result["logical_compressed_over_dense"] == 0.5
    assert result["dense_reference_retained"] is True
    assert result["memory_saving_claim_allowed"] is False
    assert result["task_quality_claim_allowed"] is False


@pytest.mark.parametrize("field,value", [
    ("dense_path_relative_error", 0.03),
    ("rope_key_relative_error", 1e-5),
    ("native_value_relative_error", 1e-5),
])
def test_consistency_audit_rejects_implementation_errors(field, value):
    summary = _summary()
    summary["shadow_records"][0]["layer"]["validation_history"][0][field] = value
    with pytest.raises(ValueError, match="native consistency failed"):
        consistency_audit(summary)


def test_consistency_audit_rejects_missing_steps_or_failed_smoke():
    summary = _summary()
    summary["shadow_records"][0]["layer"]["validation_history"] = []
    with pytest.raises(ValueError, match="incomplete validation history"):
        consistency_audit(summary)
    summary = _summary()
    summary["status"] = "submerge_active_smoke_failed"
    with pytest.raises(ValueError, match="has not passed"):
        consistency_audit(summary)


def test_consistency_audit_accepts_model_specific_layer_set():
    summary = _summary()
    layers = [3, 7, 11, 15, 19, 23]
    summary["shadow_records"] = [row for row in summary["shadow_records"]
                                if row["layer"]["layer_idx"] in layers]
    result = consistency_audit(summary, full_attention_layers=layers)
    assert result["status"] == "single_request_native_consistency_pass"
    assert result["n_layers"] == 6
    assert result["n_validation_steps"] == 6
