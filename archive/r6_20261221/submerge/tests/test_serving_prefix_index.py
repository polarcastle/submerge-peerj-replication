from submerge.serving.candidate_index import CandidateIndex
from submerge.serving.coordinator import CacheCoordinator, CoordinatorConfig
from submerge.serving.metadata import MetadataStore
from submerge.serving.prefix_index import TokenPrefixIndex
from submerge.serving.schema import ContextChunk, PromptEnvelope, ReuseMode
from submerge.serving.state_pool import StatePool


def _request(request_id, tokens):
    return PromptEnvelope(request_id=request_id, tenant_id="tenant", system_scope_id="system",
                          model_key="model", tokenizer_hash="tokenizer", chat_template_hash="chat",
                          prompt_token_ids=tuple(tokens),
                          context_chunks=(ContextChunk("context", tuple(tokens), embedding=(1.0, 0.0)),))


def test_token_prefix_index_has_priority_and_preserves_fuzzy_fallback():
    prefixes = TokenPrefixIndex(block_size=4)
    coordinator = CacheCoordinator(CandidateIndex(backend="python"), MetadataStore(), StatePool(),
                                   prefix_cache=prefixes,
                                   config=CoordinatorConfig(min_submerge_tokens=4,
                                                            candidate_timeout_s=None))
    coordinator.register(_request("old", [1, 2, 3, 4, 5, 6, 7, 8]), "state", 1,
                         descriptor_handle="descriptor", shareable=True)
    prefix = coordinator.prepare(_request("prefix", [1, 2, 3, 4, 9, 10]))
    assert prefix.mode == ReuseMode.PREFIX_REUSE
    assert prefix.reused_prefix_tokens == 4
    fuzzy = coordinator.prepare(_request("fuzzy", [40, 41, 42, 43]))
    assert fuzzy.mode == ReuseMode.SUBMERGE_SHADOW
    assert fuzzy.candidate_ids == ("old",)
    prefixes.clear()
    after_eviction = coordinator.prepare(_request("prefix_after_eviction", [1, 2, 3, 4, 9, 10]))
    assert after_eviction.mode == ReuseMode.SUBMERGE_SHADOW
    assert after_eviction.candidate_ids == ("old",)
