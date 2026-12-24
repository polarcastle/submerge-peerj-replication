import pytest

from submerge.eval.hybrid_prefix import summarize_prefix_events
from scripts.rev7_hybrid_prefix_experiment import _fuzzy_prompt


def test_vector_prompt_canonicalization_is_explicit_and_scoped():
    from submerge.workloads.course_qa import canonical_instruction_text
    assert canonical_instruction_text("a shared material\nQuestion: q") == \
        "Read shared material\nQuestion: q"
    assert canonical_instruction_text("Read shared material") == "Read shared material"
    with pytest.raises(ValueError, match="recognized"):
        canonical_instruction_text("Unknown prompt")


def test_nonprefix_instruction_substitution_changes_only_the_first_word():
    original = {"request_id": "request-a", "question_text": "question",
                "prompt_text": "Read the course material\n\nQuestion: question\nAnswer:"}
    first, meta_a = _fuzzy_prompt(original, "a", "aligned_substitution")
    second, meta_b = _fuzzy_prompt(original, "b", "aligned_substitution", ordinal=1)
    assert first == "a the course material\n\nQuestion: question\nAnswer:"
    assert second == "b the course material\n\nQuestion: question\nAnswer:"
    assert meta_a["hybrid_equal_length_substitution"] is True
    assert meta_b["hybrid_nonprefix_instruction"] == "b"
    with pytest.raises(ValueError, match="Read-initial"):
        _fuzzy_prompt({**original, "prompt_text": "Other prompt"}, "a", "aligned_substitution")


def _events():
    rows = []
    for layer in (3, 7):
        rows.append({"layer_idx": layer, "block_id": 1, "reason": "prefix_only_prefill",
                     "request_id": "prefix_a", "sequence_tokens": 100, "query_tokens": 100,
                     "reused_prefix_tokens": 0})
        rows.append({"layer_idx": layer, "block_id": 2, "reason": "prefix_cache_hit",
                     "request_id": None, "sequence_tokens": 100, "query_tokens": 20,
                     "reused_prefix_tokens": 80})
    return rows


def test_cold_prefix_audit_registry_and_empty_native_ledger():
    from scripts.rev7_hybrid_cold_experiment import _prefix_audit_rows
    from scripts.rev7_vllm_submerge_multi_smoke import audit_multi_records
    from submerge.eval.vllm_request_registry import PromptRegistry

    rows = _prefix_audit_rows([{"envelope": {"request_id": "fuzzy-a"},
                                "merge_policy": "frozen_rc_psm", "layer_mask": [[3, True]],
                                "plan_sha256": "old-plan"}])
    assert rows[0]["merge_policy"] == "prefix_only"
    assert rows[0]["layer_mask"] is None and rows[0]["plan_sha256"] is None
    result = audit_multi_records([], PromptRegistry(), 128, cohort=True, expected_states=0,
                                 expected_prefill_count=0, full_attention_layers=[3, 7],
                                 require_merge=False, validate_native=False)
    assert result["n_request_states"] == 0
    assert result["n_merged_layers"] == 0


def test_eviction_order_puts_planned_master_first():
    from scripts.rev7_hybrid_cold_experiment import _master_first_order
    workload = [{"request_id": "warm", "expected_path": "prefix_only"},
                {"request_id": "prefix", "expected_path": "prefix_only"},
                {"request_id": "member", "expected_path": "submerge", "cohort_id": "hybrid_c"},
                {"request_id": "master", "expected_path": "submerge", "cohort_id": "hybrid_c"}]
    plans = [{"cohort_id": "c_hybrid", "master_request_id": "master"}]
    assert [row["request_id"] for row in _master_first_order(workload, plans)] == [
        "warm", "prefix", "master", "member"]


def test_hybrid_prefix_event_audit_separates_prefill_hits_and_reused_tokens():
    result = summarize_prefix_events(_events(), [3, 7], expected_prefill=1, expected_hits=1)
    assert result["native_prefix_path_validated"] is True
    assert result["n_prefill_events"] == 1
    assert result["n_cache_hit_events"] == 1
    assert result["reused_prefix_tokens"] == 80
    with pytest.raises(ValueError, match="every full-attention layer"):
        summarize_prefix_events(_events()[:-1], [3, 7], expected_prefill=1, expected_hits=1)
    with pytest.raises(ValueError, match="counts differ"):
        summarize_prefix_events(_events(), [3, 7], expected_prefill=1, expected_hits=2)
