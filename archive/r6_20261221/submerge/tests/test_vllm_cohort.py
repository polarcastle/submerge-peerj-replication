import pytest
import torch

from submerge.eval.vllm_cohort import merge_cohort_member, merge_registered_cohort
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.eval.vllm_request_state import RequestStateStore
from submerge.serving.schema import PromptEnvelope


def _registration(request_id, token_ids, master, tenant="tenant-a"):
    envelope = PromptEnvelope(
        request_id=request_id, tenant_id=tenant, system_scope_id="system-a",
        model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
        prompt_token_ids=tuple(token_ids), rope_config_hash="rope", dtype="bf16")
    return RequestRegistration(envelope, "cohort-a", master)


def _store(member_tenant="tenant-a"):
    master = _registration("master", [1, 2], "master")
    member = _registration("member", [3, 4], "master", tenant=member_tenant)
    store = RequestStateStore(3, 2, 8, rK=8, rV=8,
                              registry=PromptRegistry([master, member]))
    key = torch.randn(8, 2, 8)
    store.begin_prefill(17, [1, 2], key, torch.randn(8, 2, 8), torch.arange(8).repeat(3, 1))
    store.begin_prefill(23, [3, 4], key.clone(), torch.randn(8, 2, 8), torch.arange(8).repeat(3, 1))
    return store, key


def test_registered_cohort_uses_basis_transition_and_accounting_bytes():
    store, key = _store()
    report = merge_registered_cohort(store, tau=0.90, eta=0.15)
    member = store.get(23)
    master = store.get(17)
    assert report["merged"] is True
    assert report["basis_transition"] is True
    assert report["requires_output_quality_evaluation"] is True
    assert member.role == "cohort_member"
    assert master.role == "cohort_master"
    assert member.accounting_bytes == report["member_bytes"]
    assert sum(report["bytes_breakdown"].values()) == report["member_bytes"]
    assert report["bytes_breakdown"]["residual_index"] > 0
    assert report["merge_induced_key_relative_error"] < 1e-3
    assert report["merge_induced_value_relative_error"] == 0.0
    merged_k, _ = member.compressor.reconstruct()
    torch.testing.assert_close(merged_k, key.transpose(0, 1), rtol=0.02, atol=0.02)
    manifest = store.manifest()
    member_record = next(row for row in manifest if row["block_id"] == 23)
    assert member_record["compressed_bytes"] == member.accounting_bytes
    assert member_record["merge_report"]["basis_transition"] is True
    repeated = merge_registered_cohort(store, tau=0.90, eta=0.15)
    assert repeated["reason"] == "already_merged"
    assert member.accounting_bytes == report["member_bytes"]


def test_cross_tenant_pair_falls_back_without_mutating_member():
    store, _ = _store(member_tenant="tenant-b")
    member = store.get(23)
    basis = member.compressor.key_basis
    report = merge_cohort_member(store, 23, 17, tau=0.90, eta=0.15)
    assert report["merged"] is False
    assert report["reason"] == "compatibility_mismatch"
    assert report["policy_reject"] is True
    assert member.role == "independent_svd"
    assert member.compressor.key_basis is basis
    assert member.accounting_bytes is None


def test_low_similarity_and_unregistered_pairs_fall_back():
    store, _ = _store()
    member = store.get(23)
    basis = member.compressor.key_basis
    report = merge_cohort_member(store, 23, 17, tau=1.0001, eta=0.15)
    assert report["merged"] is False
    assert report["reason"] == "below_tau"
    assert member.compressor.key_basis is basis
    unknown = RequestStateStore(3, 2, 8, rK=8, rV=8)
    unknown.begin_prefill(4, [9], torch.randn(1, 2, 8),
                          torch.randn(1, 2, 8), torch.zeros(3, 1))
    assert merge_registered_cohort(unknown, tau=0.90, eta=0.15)["reason"] == \
        "no_unique_registered_member"


def test_cohort_selects_latest_compatible_master_for_unmerged_member():
    store, key = _store()
    old_master = store.get(17)
    store.begin_prefill(4, [1, 2], key.clone(), torch.randn(8, 2, 8), torch.arange(8).repeat(3, 1))
    store.begin_prefill(23, [3, 4], key.clone(), torch.randn(8, 2, 8), torch.arange(8).repeat(3, 1))
    report = merge_registered_cohort(store, tau=0.90, eta=0.15)
    assert report["master_block_id"] == 4
    assert report["basis_version"] == 3
    assert store.get(4).role == "cohort_master"
    assert old_master.role == "independent_svd"
    assert store.get(23).basis_version == 3


def test_warmup_is_not_a_cohort_candidate_when_member_arrives_first():
    master = _registration("master", [1, 2], "master")
    member = _registration("member", [3, 4], "master")
    store = RequestStateStore(3, 2, 8, rK=8, rV=8, warmup_states=1,
                              registry=PromptRegistry([master, member]))
    key = torch.randn(8, 2, 8)
    warmup = store.begin_prefill(4, [1, 2], key, torch.randn(8, 2, 8),
                                 torch.arange(8).repeat(3, 1))
    arriving_member = store.begin_prefill(2, [3, 4], key.clone(), torch.randn(8, 2, 8),
                                          torch.arange(8).repeat(3, 1))
    assert warmup.cohort_eligible is False
    assert arriving_member.cohort_eligible is True
    assert merge_registered_cohort(store, tau=0.90, eta=0.15)["reason"] == "master_mismatch"
    assert warmup.role == arriving_member.role == "independent_svd"
    direct = merge_cohort_member(store, 2, 4, tau=0.90, eta=0.15)
    assert direct["reason"] == "cohort_not_eligible"
    latest_master = store.begin_prefill(3, [1, 2], key.clone(), torch.randn(8, 2, 8),
                                        torch.arange(8).repeat(3, 1))
    report = merge_registered_cohort(store, tau=0.90, eta=0.15)
    assert report["merged"] is True
    assert report["master_block_id"] == 3
    assert report["basis_version"] == 3
    assert warmup.role == "independent_svd"
    assert warmup.merge_report is None
    assert latest_master.role == "cohort_master"
    assert arriving_member.role == "cohort_member"


def test_multi_member_cohort_replays_frozen_rc_psm_masks():
    master = _registration("master", [1, 2], "master")
    accepted = RequestRegistration(master.envelope.__class__(
        request_id="accepted", tenant_id="tenant-a", system_scope_id="system-a",
        model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
        prompt_token_ids=(3, 4), rope_config_hash="rope", dtype="bf16"),
        "cohort-a", "master", merge_policy="frozen_rc_psm",
        layer_mask=((3, True),), plan_sha256="plan-hash")
    rejected = RequestRegistration(master.envelope.__class__(
        request_id="rejected", tenant_id="tenant-a", system_scope_id="system-a",
        model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
        prompt_token_ids=(5, 6), rope_config_hash="rope", dtype="bf16"),
        "cohort-a", "master", merge_policy="frozen_rc_psm",
        layer_mask=((3, False),), plan_sha256="plan-hash")
    store = RequestStateStore(3, 2, 8, rK=8, rV=8,
                              registry=PromptRegistry([master, accepted, rejected]))
    for block, ids in ((17, [1, 2]), (23, [3, 4]), (29, [5, 6])):
        store.begin_prefill(block, ids, torch.randn(8, 2, 8), torch.randn(8, 2, 8),
                            torch.arange(8).repeat(3, 1))
    report = merge_registered_cohort(store, tau=0.90, eta=0.15)
    assert report["reason"] == "multi_member_cohort"
    assert len(report["member_reports"]) == 2
    assert store.get(23).role == "cohort_member"
    assert store.get(23).merge_report["merge_policy"] == "frozen_rc_psm"
    assert store.get(23).merge_report["plan_sha256"] == "plan-hash"
    assert store.get(29).role == "independent_svd"
    assert store.get(29).merge_report["reason"] == "frozen_rc_psm_reject"
