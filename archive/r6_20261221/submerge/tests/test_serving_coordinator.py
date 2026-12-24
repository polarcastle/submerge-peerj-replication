from dataclasses import replace

import pytest

from submerge.serving.candidate_index import CandidateIndex
from submerge.serving.coordinator import CacheCoordinator, CoordinatorConfig
from submerge.serving.metadata import MetadataStore
from submerge.serving.schema import (CacheEntryState, ContextChunk, PrefixMatch,
                                     PromptEnvelope, ReuseMode)
from submerge.serving.state_pool import StateLease, StatePool


def envelope(request_id="r", tenant="tenant_a", *, tokens=8, context=(1.0, 0.0),
             question=(0.0, 1.0)):
    return PromptEnvelope(
        request_id=request_id, tenant_id=tenant, system_scope_id="system",
        model_key="model@1", tokenizer_hash="tok", chat_template_hash="chat",
        prompt_token_ids=tuple(range(tokens)),
        context_chunks=(ContextChunk("context", (10, 11), embedding=context),),
        question_embedding=question)


def make_coordinator(**config):
    values = dict(min_submerge_tokens=4, candidate_timeout_s=None)
    values.update(config)
    return CacheCoordinator(CandidateIndex(backend="python"), MetadataStore(), StatePool(),
                            config=CoordinatorConfig(**values))


def test_register_and_prepare_shadow_never_crosses_tenant():
    coordinator = make_coordinator()
    coordinator.register(envelope("old"), {"state": 1}, 100,
                         descriptor_handle="descriptor", shareable=True)
    plan = coordinator.prepare(envelope("new"))
    assert plan.mode == ReuseMode.SUBMERGE_SHADOW
    assert plan.candidate_ids == ("old",)
    assert plan.reason == "certification_pending"
    isolated = coordinator.prepare(envelope("other", tenant="tenant_b"))
    assert isolated.mode == ReuseMode.FULL_KV
    assert isolated.reason == "no_reusable_candidate"


def test_short_nonshareable_and_stale_candidates_do_not_enter_submerge():
    coordinator = make_coordinator()
    short = envelope("short", tokens=3)
    coordinator.register(short, "short", 10, descriptor_handle="d", shareable=True)
    coordinator.register(envelope("not_shared"), "full", 10)
    assert coordinator.prepare(envelope("new")).mode == ReuseMode.FULL_KV

    coordinator.register(envelope("old"), "state", 10, descriptor_handle="d", shareable=True)
    coordinator.candidates.remove_entry("old")
    old = envelope("old")
    coordinator.candidates.upsert("old", old.compatibility_key, (1.0, 0.0),
                                  field="context", generation=99)
    plan = coordinator.prepare(envelope("new"))
    assert plan.mode == ReuseMode.FULL_KV


def test_active_submerge_requires_explicit_enable_certification_and_positive_gain():
    disabled = make_coordinator(allow_active_submerge=False)
    plan = disabled.prepare(envelope("new"))
    disabled.register(envelope("old"), "state", 10, descriptor_handle="d", shareable=True)
    plan = disabled.prepare(envelope("new"))
    assert disabled.activate_submerge(plan, candidate_id="old", certification_passed=True,
                                      expected_net_bytes=100).mode == ReuseMode.FULL_KV

    enabled = make_coordinator(allow_active_submerge=True)
    enabled.register(envelope("old"), "state", 10, descriptor_handle="d", shareable=True)
    plan = enabled.prepare(envelope("new"))
    assert enabled.activate_submerge(plan, candidate_id="old", certification_passed=False,
                                     expected_net_bytes=100).mode == ReuseMode.FULL_KV
    assert enabled.activate_submerge(plan, candidate_id="old", certification_passed=True,
                                     expected_net_bytes=0).mode == ReuseMode.FULL_KV
    active = enabled.activate_submerge(plan, candidate_id="old", certification_passed=True, expected_net_bytes=100)
    assert active.mode == ReuseMode.SUBMERGE
    assert active.expected_net_bytes == 100
    assert active.candidate_ids == ("old",)
    assert active.candidate_versions == {"old": 1}
    assert enabled.states.refcount(active.state_handle, active.state_version) == 1
    assert enabled.release(active)


def test_candidate_evicted_after_certification_cannot_be_activated():
    coordinator = make_coordinator(allow_active_submerge=True)
    coordinator.register(envelope("old"), "state", 10, descriptor_handle="d", shareable=True)
    plan = coordinator.prepare(envelope("new"))
    coordinator.evict("old")
    activated = coordinator.activate_submerge(plan, candidate_id="old",
                                              certification_passed=True, expected_net_bytes=100)
    assert activated.mode == ReuseMode.FULL_KV
    assert activated.reason == "candidate_changed_after_certification"


def test_evicted_and_expired_entries_are_not_returned():
    coordinator = make_coordinator()
    entry = coordinator.register(envelope("old"), "state", 10,
                                 descriptor_handle="d", shareable=True, expires_at=10.0)
    coordinator.expire_due(now=20.0)
    assert coordinator.metadata.get_entry(entry.entry_id) is None
    assert coordinator.prepare(envelope("new")).mode == ReuseMode.FULL_KV
    assert coordinator.states.stats()["versions"] == 0


def test_prefix_match_acquires_state_and_release_is_idempotent():
    coordinator = make_coordinator()
    entry = coordinator.register(envelope("old"), "prefix_state", 100)

    class Prefix:
        def match(self, request):
            return PrefixMatch(entry.entry_id, entry.state_handle, entry.state_version, 4, 1.0, 2.0)

    coordinator.prefix_cache = Prefix()
    plan = coordinator.prepare(envelope("new"))
    assert plan.mode == ReuseMode.PREFIX_REUSE
    assert plan.reused_prefix_tokens == 4
    assert coordinator.states.read(
        StateLease("new", entry.state_handle, entry.state_version)) == "prefix_state"
    assert coordinator.release(plan)
    assert not coordinator.release(plan)
    assert coordinator.states.refcount(entry.state_handle, 1) == 0


def test_prefix_rejects_unprofitable_or_mismatched_state():
    coordinator = make_coordinator()
    entry = coordinator.register(envelope("old"), "prefix_state", 100)
    wrong = coordinator.states.register(entry.compatibility_key, "wrong_state", 100)

    class Prefix:
        def match(self, request):
            return PrefixMatch(entry.entry_id, wrong.state_handle, 1, 4, 1.0, 2.0)

    coordinator.prefix_cache = Prefix()
    assert coordinator.prepare(envelope("new")).mode == ReuseMode.FULL_KV
    assert coordinator.states.refcount(wrong.state_handle, 1) == 0


def test_index_timeout_falls_back_without_touching_state():
    coordinator = make_coordinator()

    class TimeoutIndex:
        def search(self, *args, **kwargs):
            raise TimeoutError

    coordinator.candidates = TimeoutIndex()
    plan = coordinator.prepare(envelope("new"))
    assert plan.mode == ReuseMode.FULL_KV
    assert plan.reason == "candidate_timeout"


def test_evict_with_active_reference_drains_then_final_release_cleans_up():
    coordinator = make_coordinator()
    entry = coordinator.register(envelope("old"), "state", 100,
                                 descriptor_handle="d", shareable=True)
    coordinator.states.acquire("active", entry.state_handle, 1, entry.compatibility_key)
    assert not coordinator.evict("old")
    assert coordinator.metadata.get_entry("old").state == CacheEntryState.DRAINING
    assert coordinator.prepare(envelope("new")).mode == ReuseMode.FULL_KV
    coordinator.release_entry("old", "active")
    assert coordinator.metadata.get_entry("old") is None
    assert coordinator.states.stats()["versions"] == 0
