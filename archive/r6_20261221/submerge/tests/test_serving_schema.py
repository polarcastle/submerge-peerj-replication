from dataclasses import replace

import pytest

from submerge.serving.schema import (CacheEntry, ContextChunk, PromptEnvelope,
                                     ReuseMode, ReusePlan)


def make_envelope(**overrides):
    values = dict(
        request_id="r0", tenant_id="tenant_a", system_scope_id="system_a",
        model_key="qwen@revision", tokenizer_hash="tokenizer", chat_template_hash="template",
        prompt_token_ids=(1, 2, 3, 4), context_chunks=(ContextChunk("c0", (5, 6)),),
        question_token_ids=(7,), question_text="private question",
    )
    values.update(overrides)
    return PromptEnvelope(**values)


def test_compatibility_key_covers_every_cache_changing_field():
    base = make_envelope()
    assert replace(base, generation_config={"temperature": 1.0}).compatibility_key == base.compatibility_key
    for field, value in (("tenant_id", "tenant_b"), ("system_scope_id", "system_b"),
                         ("model_key", "other@revision"), ("tokenizer_hash", "other"),
                         ("chat_template_hash", "other"), ("adapter_id", "lora"),
                         ("rope_config_hash", "rope"), ("dtype", "fp16")):
        assert replace(base, **{field: value}).compatibility_key != base.compatibility_key


def test_envelope_round_trip_excludes_raw_text_by_default():
    envelope = make_envelope()
    data = envelope.to_dict()
    assert "question_text" not in data
    assert "text" not in data["context_chunks"][0]
    restored = PromptEnvelope.from_dict(data)
    assert restored == replace(envelope, question_text="")
    assert restored.context_chunks[0].content_hash == envelope.context_chunks[0].content_hash
    complete = PromptEnvelope.from_dict(envelope.to_dict(include_text=True))
    assert complete == envelope


def test_cache_entry_round_trip_preserves_prefix_tuple():
    entry = CacheEntry("r0", "domain", "handle", 2, prefix_block_hashes=("a", "b"),
                       bytes_by_component={"kv": 10})
    restored = CacheEntry.from_dict(entry.to_dict())
    assert restored == entry
    assert restored.prefix_block_hashes == ("a", "b")
    assert "question" not in str(entry.to_dict())


def test_reuse_plan_requires_prefix_state_and_submerge_candidate():
    with pytest.raises(ValueError):
        ReusePlan("r", "domain", ReuseMode.PREFIX_REUSE)
    with pytest.raises(ValueError):
        ReusePlan("r", "domain", ReuseMode.SUBMERGE)
    plan = ReusePlan("r", "domain", ReuseMode.PREFIX_REUSE,
                     cache_entry_id="entry", reused_prefix_tokens=4,
                     state_handle="h", state_version=1)
    assert plan.to_dict()["cache_entry_id"] == "entry"


def test_invalid_tokens_and_embeddings_fail_closed():
    with pytest.raises(ValueError):
        make_envelope(prompt_token_ids=())
    with pytest.raises(ValueError):
        make_envelope(question_embedding=(float("nan"),))
