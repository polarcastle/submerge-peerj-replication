from types import SimpleNamespace

import json
import pytest
import torch

from submerge.eval.vllm_request_registry import (
    BlockRequestTracker, PromptRegistry, RequestRegistration,
    load_prompt_registry, parse_request_batch)
from submerge.serving.schema import PromptEnvelope


def _registration(request_id, token_ids, *, tenant="tenant-a", scope="system-a",
                  cohort="cohort-a", master=None, model="qwen"):
    master = master or request_id
    envelope = PromptEnvelope(
        request_id=request_id, tenant_id=tenant, system_scope_id=scope,
        model_key=model, tokenizer_hash="tokenizer", chat_template_hash="template",
        prompt_token_ids=tuple(token_ids), rope_config_hash="rope", dtype="bf16")
    return RequestRegistration(envelope, cohort, master)


def test_registry_allows_only_registered_compatible_cohort_pairs():
    master = _registration("master", [1, 2, 3], master="master")
    member = _registration("member", [4, 5], master="master")
    registry = PromptRegistry([master, member])
    decision = registry.evaluate_pair([4, 5], [1, 2, 3])
    assert decision["allow_merge"] is True
    assert decision["requires_risk_certification"] is True
    assert decision["master_request_id"] == "master"
    assert registry.evaluate_pair([4, 5], [1, 2, 3, 9])["reason"] == "unregistered_prompt"


def test_registry_rejects_tenant_scope_cohort_and_master_mismatch():
    master = _registration("master", [1], master="master")
    member = _registration("member", [2], master="master")
    other_tenant = _registration("other", [3], tenant="tenant-b", master="master")
    other_scope = _registration("scope", [4], scope="system-b", master="master")
    other_cohort = _registration("cohort", [5], cohort="cohort-b", master="master")
    wrong_master = _registration("wrong", [6], master="other-master")
    registry = PromptRegistry([master, member, other_tenant, other_scope, other_cohort, wrong_master])
    assert registry.evaluate_pair([2], [3])["reason"] == "compatibility_mismatch"
    assert registry.evaluate_pair([2], [4])["reason"] == "compatibility_mismatch"
    assert registry.evaluate_pair([2], [5])["reason"] == "cohort_mismatch"
    assert registry.evaluate_pair([2], [6])["reason"] == "master_mismatch"


def test_registry_allows_same_prompt_with_different_request_ids_but_not_different_scopes():
    first = _registration("warmup", [1, 2], master="master")
    second = _registration("measurement", [1, 2], master="master")
    registry = PromptRegistry([first, second])
    assert registry.lookup([1, 2]).envelope.request_id == "warmup"
    assert registry.manifest()[0]["request_ids"] == ["measurement", "warmup"]
    conflicting = _registration("other", [1, 2], tenant="tenant-b", master="master")
    with pytest.raises(ValueError, match="incompatible request scopes"):
        PromptRegistry([first, conflicting])
    with pytest.raises(ValueError, match="duplicate request_id"):
        PromptRegistry([first, first])


def test_registry_loads_scopes_from_local_json(tmp_path):
    registration = _registration("master", [1, 2, 3], master="master")
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"registrations": [{
        "envelope": registration.envelope.to_dict(),
        "cohort_id": registration.cohort_id,
        "master_request_id": registration.master_request_id,
    }]}))
    registry = load_prompt_registry(path)
    assert registry.lookup([1, 2, 3]).envelope.request_id == "master"
    assert registry.evaluate_pair([1, 2, 3], [1, 2, 3])["allow_merge"] is True


def test_parse_request_batch_slices_tokens_and_tracks_full_prefill():
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 5]),
        seq_lens=torch.tensor([3, 2]),
        block_table=torch.tensor([[17, 0], [23, 0]]))
    rows = parse_request_batch(metadata, 5, request_ids=["first", "second"])
    assert [(row.start, row.end, row.block_id, row.is_prefill) for row in rows] == [
        (0, 3, 17, True), (3, 5, 23, True)]
    assert [row.request_key for row in rows] == ["first", "second"]
    with pytest.raises(ValueError, match="uniquely match"):
        parse_request_batch(metadata, 5, request_ids=["first", "first"])
    with pytest.raises(ValueError, match="uniquely match"):
        parse_request_batch(metadata, 5, request_ids=["first"])
    metadata.query_start_loc = torch.tensor([0, 1, 2])
    metadata.seq_lens = torch.tensor([4, 6])
    rows = parse_request_batch(metadata, 2)
    assert all(not row.is_prefill and row.query_tokens == 1 for row in rows)


def test_parse_request_batch_rejects_shared_blocks_and_cached_chunks():
    metadata = SimpleNamespace(query_start_loc=[0, 2, 4], seq_lens=[2, 2],
                               block_table=[[7], [7]])
    with pytest.raises(ValueError, match="shared by concurrent"):
        parse_request_batch(metadata, 4)
    metadata = SimpleNamespace(query_start_loc=[0, 2], seq_lens=[8], block_table=[[7]])
    with pytest.raises(NotImplementedError, match="cached prefixes"):
        parse_request_batch(metadata, 2)


def test_block_tracker_increments_generation_and_rejects_stale_decode():
    registration = _registration("request", [1, 2], master="request")
    tracker = BlockRequestTracker(PromptRegistry([registration]))
    first = tracker.begin_prefill(17, [1, 2])
    assert first.generation == 1 and first.content_hash == registration.content_hash
    second = tracker.begin_prefill(17, [1, 2])
    assert second.generation == 2 and first is not second
    assert tracker.get(17).generation == 2
    tracker.retire(17)
    with pytest.raises(KeyError, match="retired"):
        tracker.get(17)
    with pytest.raises(KeyError):
        tracker.get(99)


def test_block_tracker_marks_unregistered_prompt_as_independent_only():
    tracker = BlockRequestTracker()
    identity = tracker.begin_prefill(4, [9, 9])
    assert identity.registration is None
    assert identity.content_hash is None
    assert identity.compatibility_key is None
    assert tracker.manifest()[0]["active"] is True


def test_cached_prefix_and_prefix_only_policy_require_explicit_hybrid_mode():
    metadata = SimpleNamespace(query_start_loc=[0, 2], seq_lens=[8], block_table=[[7]])
    with pytest.raises(NotImplementedError, match="cached prefixes"):
        parse_request_batch(metadata, 2)
    row = parse_request_batch(metadata, 2, allow_cached_prefix=True)[0]
    assert row.cached_prefix is True
    assert row.sequence_tokens - row.query_tokens == 6

    prefix = _registration("prefix", [2])
    prefix = RequestRegistration(prefix.envelope, "prefix-cohort", "prefix",
                                 merge_policy="prefix_only")
    master = _registration("master", [1])
    registry = PromptRegistry([prefix, master])
    decision = registry.evaluate_pair([2], [1])
    assert decision["allow_merge"] is False
    assert decision["reason"] == "prefix_only_path"
    assert decision["fallback"] == "native_prefix"


def test_prefix_shared_blocks_get_distinct_logical_state_ids_only_in_hybrid_mode():
    metadata = SimpleNamespace(query_start_loc=[0, 2, 4], seq_lens=[2, 2],
                               block_table=[[7, 11], [7, 12]])
    with pytest.raises(ValueError, match="shared by concurrent"):
        parse_request_batch(metadata, 4)
    rows = parse_request_batch(metadata, 4, allow_cached_prefix=True)
    assert [row.block_id for row in rows] == [11, 12]
    assert [row.block_ids for row in rows] == [(7, 11), (7, 12)]
