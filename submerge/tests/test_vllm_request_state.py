import pytest
import torch

from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.eval.vllm_request_state import RequestStateStore
from submerge.serving.schema import PromptEnvelope


def _registration(request_id, token_ids, master):
    envelope = PromptEnvelope(
        request_id=request_id, tenant_id="tenant-a", system_scope_id="system-a",
        model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
        prompt_token_ids=tuple(token_ids), rope_config_hash="rope", dtype="bf16")
    return RequestRegistration(envelope, "cohort-a", master)


def _positions(start, count):
    return torch.arange(start, start + count).repeat(3, 1)


def test_two_request_states_are_independent_and_registered():
    master = _registration("master", [1, 2, 3], "master")
    member = _registration("member", [4, 5], "master")
    store = RequestStateStore(3, 2, 8, rK=8, rV=8,
                              registry=PromptRegistry([master, member]))
    first = store.begin_prefill(17, [1, 2, 3], torch.randn(3, 2, 8),
                                torch.randn(3, 2, 8), _positions(0, 3))
    second = store.begin_prefill(23, [4, 5], torch.randn(2, 2, 8),
                                 torch.randn(2, 2, 8), _positions(0, 2))
    assert first.identity.compatibility_key == second.identity.compatibility_key
    assert first.role == second.role == "independent_svd"
    store.append_decode(17, torch.randn(1, 2, 8), torch.randn(1, 2, 8), _positions(3, 1))
    assert store.get(17).compressor.n_tokens == 4
    assert store.get(23).compressor.n_tokens == 2
    assert store.get(17).reference_k.shape == (4, 2, 8)
    manifest = store.manifest()
    assert len(manifest) == 2
    assert {row["prefill_count"] for row in manifest} == {2}
    assert all(row["reference_storage_not_freed"] for row in manifest)
    assert "token_ids" not in str(manifest)


def test_block_reuse_resets_state_and_drops_previous_active_reference():
    registration = _registration("master", [1, 2, 3], "master")
    store = RequestStateStore(3, 2, 8, rK=8, rV=8,
                              registry=PromptRegistry([registration]))
    first = store.begin_prefill(17, [1, 2, 3], torch.randn(3, 2, 8),
                                torch.randn(3, 2, 8), _positions(0, 3))
    store.append_decode(17, torch.randn(1, 2, 8), torch.randn(1, 2, 8), _positions(3, 1))
    first_reference = first.reference_k
    second = store.begin_prefill(17, [1, 2, 3], torch.randn(3, 2, 8),
                                 torch.randn(3, 2, 8), _positions(0, 3))
    assert second.identity.generation == 2
    assert second.compressor.n_tokens == 3
    assert second.decode_steps == 0
    assert second.reference_k is not first_reference
    assert [(row["generation"], row["prefill_count"]) for row in store.manifest()] == [(2, 2)]


def test_unknown_prompt_and_retirement_cannot_share_or_decode():
    store = RequestStateStore(3, 2, 8, rK=8, rV=8)
    state = store.begin_prefill(4, [9, 9], torch.randn(2, 2, 8),
                                torch.randn(2, 2, 8), _positions(0, 2))
    assert state.identity.registration is None
    assert state.identity.compatibility_key is None
    store.release_dense_reference(4)
    assert store.manifest()[0]["reference_storage_not_freed"] is False
    with pytest.raises(RuntimeError, match="reference is unavailable"):
            store.append_decode(4, torch.randn(1, 2, 8), torch.randn(1, 2, 8), _positions(2, 1))
    store.retire(4)
    with pytest.raises(KeyError):
        store.get(4)
    with pytest.raises(KeyError):
        store.append_decode(99, torch.randn(1, 2, 8), torch.randn(1, 2, 8), _positions(0, 1))


def test_decode_rejects_multiple_tokens_and_bad_head_shape():
    store = RequestStateStore(3, 2, 8, rK=8, rV=8)
    store.begin_prefill(4, [9, 9], torch.randn(2, 2, 8),
                        torch.randn(2, 2, 8), _positions(0, 2))
    with pytest.raises(ValueError, match="one token"):
        store.append_decode(4, torch.randn(2, 2, 8), torch.randn(2, 2, 8), _positions(2, 2))
    with pytest.raises(ValueError, match="head dimensions"):
        store.begin_prefill(5, [8], torch.randn(1, 3, 8),
                            torch.randn(1, 3, 8), _positions(0, 1))
