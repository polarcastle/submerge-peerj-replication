from copy import deepcopy
from types import SimpleNamespace

import json
import pytest

from scripts.rev7_vllm_submerge_multi_smoke import _prompts, audit_multi_records
from scripts.rev7_vllm_server_bench import _submerge_capture_summary_multi
from submerge.constants import FULL_ATTN_LAYERS
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.serving.schema import PromptEnvelope


def _registry():
    registrations = []
    for request_id, token_ids in (("master", [1, 2, 3]), ("member", [4, 5])):
        envelope = PromptEnvelope(
            request_id=request_id, tenant_id="tenant-a", system_scope_id="system-a",
            model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
            prompt_token_ids=tuple(token_ids), rope_config_hash="rope", dtype="bf16")
        registrations.append(RequestRegistration(envelope, "cohort_demo", "master"))
    return PromptRegistry(registrations)


def _records(registry):
    records = []
    for registration in registry.registrations:
        for layer_idx in FULL_ATTN_LAYERS:
            history = [{"decode_step": step, "dense_path_relative_error": 0.0001,
                        "active_relative_error": 0.1, "rope_key_relative_error": 0.0,
                        "native_value_relative_error": 0.0} for step in range(2)]
            records.append({
                "multi_request_independent": True,
                "active_merge_enabled": False,
                "reference_storage_not_freed": True,
                "layer": {
                    "layer_idx": layer_idx, "block_id": 17 if registration.envelope.request_id == "master" else 23,
                    "generation": 1, "prefill_count": 2,
                    "prefill_index": 1 if registration.envelope.request_id == "master" else 2,
                    "cohort_eligible": True,
                    "tokens": len(registration.envelope.prompt_token_ids) + 1,
                    "decode_steps": 1, "native_batch_calls": 2, "batch_size": 2,
                    "batch_size_max": 2,
                    "compressed_bytes": 1000, "dense_reference_bytes": 2000,
                    "content_hash": registration.content_hash, "registered": True,
                    "role": "independent_svd", "tenant_id": "tenant-a",
                    "system_scope_id": "system-a", "cohort_id": "cohort_demo",
                    "master_request_id": "master", "validation_history": history,
                },
            })
    return records


@pytest.mark.parametrize("nested", [False, True])
def test_prompts_normalize_batch_encoding(nested):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            assert kwargs["tokenize"] is True
            ids = [[1, 2, 3]] if nested else [1, 2, 3]
            return SimpleNamespace(input_ids=ids)

    assert _prompts(Tokenizer()) == [[1, 2, 3], [1, 2, 3]]


def test_multi_audit_accepts_two_independent_requests():
    registry = _registry()
    result = audit_multi_records(_records(registry), registry, 2)
    assert result["n_request_states"] == 2
    assert result["n_full_attention_layers"] == 8
    assert result["batch_size_min"] == 2
    assert result["native_batch_calls_per_layer"] == 2
    assert result["active_merge_enabled"] is False
    assert result["task_quality_evaluated"] is False


def test_multi_audit_rejects_native_repetition_and_scope_mismatch():
    registry = _registry()
    records = _records(registry)
    records[0]["layer"]["native_batch_calls"] = 0
    with pytest.raises(ValueError, match="lifecycle"):
        audit_multi_records(records, registry, 2)
    records = _records(registry)
    records[0]["layer"]["tenant_id"] = "tenant-b"
    with pytest.raises(ValueError, match="lifecycle"):
        audit_multi_records(records, registry, 2)
    records = _records(registry)
    records[0]["layer"]["content_hash"] = None
    with pytest.raises(ValueError, match="unregistered"):
        audit_multi_records(records, registry, 2)


def test_multi_audit_allows_separate_prefill_native_accounting():
    registry = _registry()
    records = _records(registry)
    records[0]["layer"]["native_batch_calls"] = 1
    result = audit_multi_records(records, registry, 2)
    assert result["native_batch_calls_per_layer"] == [1, 2]
    assert result["native_batch_calls_allowed_range"] == [1, 3]


def test_multi_audit_supports_warmup_and_disabled_native_validation():
    registry = _registry()
    records = _records(registry)
    for record in records:
        record["layer"]["prefill_count"] = 3
        record["layer"]["prefill_index"] = 2 if record["layer"]["block_id"] == 17 else 3
        record["layer"].pop("validation_history")
    warmup = deepcopy(records[:len(FULL_ATTN_LAYERS)])
    for record in warmup:
        record["layer"]["block_id"] = 4
        record["layer"]["generation"] = 2
        record["layer"]["native_batch_calls"] = 0
        record["layer"]["prefill_index"] = 1
        record["layer"]["cohort_eligible"] = False
        record["layer"]["batch_size"] = 1
        record["layer"]["batch_size_max"] = 1
    records.extend(warmup)
    result = audit_multi_records(records, registry, 2, expected_states=3,
                                 expected_prefill_count=3, expected_warmup_states=1,
                                 validate_native=False)
    assert result["n_request_states"] == 3
    assert result["expected_prefill_count"] == 3
    assert result["native_consistency_evaluated"] is False
    assert result["native_batch_calls_per_layer"] == 0
    assert result["batch_size_min"] == 1
    released = deepcopy(records)
    for record in released:
        record["reference_storage_not_freed"] = False
        record["layer"]["dense_reference_bytes"] = 0
    released_result = audit_multi_records(
        released, registry, 2, expected_states=3, expected_prefill_count=3,
        expected_warmup_states=1, validate_native=False, allow_released_reference=True)
    assert released_result["reference_storage_not_freed"] is False
    with pytest.raises(ValueError, match="forbid native"):
        audit_multi_records(released, registry, 2, expected_states=3,
                            expected_prefill_count=3, expected_warmup_states=1,
                            validate_native=True, allow_released_reference=True)
    records[0]["layer"]["batch_size_max"] = 1
    with pytest.raises(ValueError, match="lifecycle"):
        audit_multi_records(records, registry, 2, expected_states=3,
                            expected_prefill_count=3, expected_warmup_states=1,
                            validate_native=False)
    records[0]["layer"]["batch_size_max"] = 2
    records[0]["layer"]["tokens"] += 1
    with pytest.raises(ValueError, match="token count mismatch"):
        audit_multi_records(records, registry, 2, expected_states=3,
                            expected_prefill_count=3, expected_warmup_states=1,
                            validate_native=False)


def test_multi_capture_summary_supports_performance_mode(tmp_path):
    registry = _registry()
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps({"registrations": [{
        "envelope": registration.envelope.to_dict(),
        "cohort_id": registration.cohort_id,
        "master_request_id": registration.master_request_id,
    } for registration in registry.registrations]}))
    for record in _records(registry):
        layer = record["layer"]
        path = tmp_path / "shadow" / f"block_{layer['block_id']}_generation_1" / f"layer_{layer['layer_idx']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
    result = _submerge_capture_summary_multi(
        tmp_path, str(registry_path), expected_states=2,
        expected_prefill_count=2, max_tokens=2, cohort=False)
    assert result["submerge_multi_audit"]["n_request_states"] == 2
    assert result["submerge_logical_bytes_ratio"] == 0.5
    assert result["active_merge_enabled"] is False
    assert result["native_consistency_evaluated"] is False


def test_multi_audit_accepts_registered_cohort_with_basis_transition():
    registry = _registry()
    records = _records(registry)
    for record in records:
        layer = record["layer"]
        is_master = layer["block_id"] == 17
        record["active_merge_enabled"] = True
        layer["role"] = "cohort_master" if is_master else "cohort_member"
        layer["compressed_bytes"] = 99
        layer["merge"] = {"merged": True, "basis_transition": True,
                          "member_bytes": 99, "score": 0.99, "tau": 0.90,
                          "eta": 0.15, "requires_output_quality_evaluation": True}
    result = audit_multi_records(records, registry, 2, cohort=True)
    assert result["active_merge_enabled"] is True
    assert result["cohort_merge_evaluated"] is True
    records[0]["layer"]["merge"]["basis_transition"] = False
    with pytest.raises(ValueError, match="not certified"):
        audit_multi_records(records, registry, 2, cohort=True)

    partial = _records(registry)
    for record in partial:
        layer = record["layer"]
        is_merged = layer["layer_idx"] < 19
        is_master = layer["block_id"] == 17
        layer["role"] = ("cohort_master" if is_master else "cohort_member") \
            if is_merged else "independent_svd"
        record["active_merge_enabled"] = is_merged
        layer["compressed_bytes"] = 99
        layer["merge"] = {"merged": True, "basis_transition": True,
                          "member_bytes": 99, "score": 0.99, "tau": 0.90,
                          "eta": 0.15, "requires_output_quality_evaluation": True} \
            if is_merged else None
    result = audit_multi_records(partial, registry, 2, cohort=True)
    assert result["n_merged_layers"] == 4
    assert result["merged_layer_ids"] == [3, 7, 11, 15]
    assert result["partial_layer_merge"] is True
    warmed = deepcopy(partial)
    for record in warmed:
        record["layer"]["prefill_count"] = 3
        record["layer"]["prefill_index"] = 2 if record["layer"]["block_id"] == 17 else 3
    warmup = deepcopy(_records(registry)[:len(FULL_ATTN_LAYERS)])
    for record in warmup:
        record["layer"].update({"block_id": 4, "generation": 2, "prefill_count": 3,
                                "prefill_index": 1, "cohort_eligible": False,
                                "batch_size": 1, "batch_size_max": 1})
    result = audit_multi_records(warmed + warmup, registry, 2, cohort=True,
                                 expected_states=3, expected_prefill_count=3,
                                 expected_warmup_states=1, validate_native=False)
    assert result["n_merged_layers"] == 4
    assert result["batch_size_min"] == 1
    for record in partial:
        record["active_merge_enabled"] = False
        record["layer"]["role"] = "independent_svd"
        record["layer"]["merge"] = None
    with pytest.raises(ValueError, match="no cohort layer"):
        audit_multi_records(partial, registry, 2, cohort=True)


def test_multi_audit_accepts_model_specific_layer_set():
    registry = _registry()
    layers = [3, 7, 11, 15, 19, 23]
    records = [record for record in _records(registry)
               if record["layer"]["layer_idx"] in layers]
    result = audit_multi_records(records, registry, 2, full_attention_layers=layers)
    assert result["n_full_attention_layers"] == 6
    assert result["n_request_states"] == 2


def test_multi_audit_allows_two_separate_prefill_calls_without_duplicate_steps():
    registry = _registry()
    records = _records(registry)
    for record in records:
        layer = record["layer"]
        prompt_tokens = len(registry.lookup([1, 2, 3] if layer["block_id"] == 17 else [4, 5]
                                            ).envelope.prompt_token_ids)
        layer["decode_steps"] = 3
        layer["tokens"] = prompt_tokens + 3
        layer["native_batch_calls"] = 5
        layer["validation_history"] = [{
            "decode_step": step, "dense_path_relative_error": 0.0001,
            "active_relative_error": 0.1, "rope_key_relative_error": 0.0,
            "native_value_relative_error": 0.0} for step in range(4)]
    result = audit_multi_records(records, registry, 4)
    assert result["native_batch_calls_allowed_range"] == [3, 5]
    records[0]["layer"]["native_batch_calls"] = 6
    with pytest.raises(ValueError, match="native batch count"):
        audit_multi_records(records, registry, 4)


def test_multi_audit_retired_snapshots_are_explicit_and_still_bounded():
    registry = _registry()
    records = _records(registry)
    records[0]["layer"]["prefill_count"] = 1
    with pytest.raises(ValueError, match="prefill count"):
        audit_multi_records(records, registry, 2, validate_native=False)
    result = audit_multi_records(records, registry, 2, validate_native=False,
                                 allow_retired_snapshots=True)
    assert result["allow_retired_snapshots"] is True
    assert result["n_request_states"] == 2
