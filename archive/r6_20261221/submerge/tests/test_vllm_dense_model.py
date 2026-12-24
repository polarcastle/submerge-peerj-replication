import json
import sys
from types import SimpleNamespace

import pytest
import torch

from submerge.eval.vllm_dense_model import register_submerge_dense_model
from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
from submerge.eval.vllm_submerge_model import _INPUT_IDS_BY_MODEL, _install_shadow
from submerge.tests.test_vllm_submerge_model import _NativeAttention, _metadata


class _PositionRotary(torch.nn.Module):
    def forward(self, hidden_states, position_ids):
        shape = (*position_ids.shape, 8)
        return (torch.ones(shape, dtype=hidden_states.dtype),
                torch.zeros(shape, dtype=hidden_states.dtype))


class _FusedQKV(torch.nn.Linear):
    def __init__(self):
        super().__init__(16, 32, bias=False, dtype=torch.bfloat16)
        self.num_heads = 2
        self.num_kv_heads = 1
        self.head_size = 8
        self.v_head_size = 8


class _DenseAttention:
    def __init__(self):
        self.layer_idx = 0
        self.num_key_value_heads = 1
        self.head_dim = 8
        self.qkv_proj = _FusedQKV()
        self.o_proj = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
        self.attn = _NativeAttention()

    def forward(self, *args, **kwargs):
        raise AssertionError("the unmodified dense forward should be replaced")


class _DenseModel:
    def __init__(self, attention):
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attention)],
            rotary_emb=_PositionRotary())


def _dense_model():
    attention = _DenseAttention()
    type(attention).__module__ = "dense_test_attention"
    return _DenseModel(attention), attention


def _apply_rotary(query, key, cos, sin):
    return query * cos.unsqueeze(1), key * sin.unsqueeze(1) + key * cos.unsqueeze(1)


def _direct_dense_reference(attention, state, hidden, reconstruct=False):
    query_tokens = hidden.shape[-2]
    if reconstruct:
        key, value = state.compressor.reconstruct()
        key = key.transpose(0, 1).contiguous()
        value = value.transpose(0, 1).contiguous()
    else:
        key, value = state.reference_k, state.reference_v
    cached_tokens = key.shape[0]
    key = key.flatten(1).clone()
    key = key.reshape(cached_tokens, attention.num_kv_heads, attention.head_dim)
    key = key.transpose(0, 1).unsqueeze(0)
    qkv = attention.qkv_proj(hidden).view(
        *hidden.shape[:-1], attention.num_heads + 2 * attention.num_kv_heads, attention.head_dim)
    query = qkv[..., :attention.num_heads, :].transpose(1, 2)
    cos, sin = attention._submerge_dense_rotary(key, state.rope_positions)
    query, _ = attention._submerge_apply_rope(
        query, query, cos[..., -query_tokens:, :], sin[..., -query_tokens:, :])
    _, key = attention._submerge_apply_rope(key, key, cos, sin)
    value = value.transpose(0, 1).unsqueeze(0)
    repeats = attention.num_heads // attention.num_kv_heads
    key = key.repeat_interleave(repeats, dim=1)
    value = value.repeat_interleave(repeats, dim=1)
    mask = torch.ones(query_tokens, cached_tokens, dtype=torch.bool).tril(
        diagonal=cached_tokens - query_tokens)
    output = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=mask).transpose(1, 2).reshape(query_tokens, -1)
    return attention.o_proj(output)


def test_dense_capture_and_compressed_attention_match_dense_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "0")
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path / "shadow.json"))
    monkeypatch.setenv("SUBMERGE_RK", "8")
    monkeypatch.setenv("SUBMERGE_RV", "8")
    monkeypatch.setitem(sys.modules, "dense_test_attention",
                        SimpleNamespace(apply_rotary_pos_emb=_apply_rotary))
    model, attention = _dense_model()
    _metadata(monkeypatch, [8])
    _install_shadow(model)
    position_ids = torch.arange(8).unsqueeze(0)
    hidden = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    position_embeddings = model.model.rotary_emb(hidden, position_ids)
    expected_key = attention.qkv_proj(hidden).view(1, 8, 4, 8)[0, :, 2].unsqueeze(1).clone()
    output, weights = attention.forward(hidden, position_embeddings, None)
    state = attention._submerge_state_store.get(17)
    assert torch.equal(state.reference_k, expected_key)
    assert torch.equal(state.rope_positions, position_ids)
    assert weights is None and output.shape == (1, 8, 16)
    reference = _direct_dense_reference(attention, state, hidden)
    torch.testing.assert_close(output.reshape(8, 16), reference, rtol=0.02, atol=0.02)
    payload = json.loads((tmp_path / "shadow.json").read_text())
    assert payload["layer"]["tokens"] == 8
    assert payload["layer"]["rank_k"] == 8 and payload["layer"]["rank_v"] == 8


def test_dense_config_and_registration(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 3}))
    assert full_attention_layers_from_config(tmp_path) == [0, 1, 2]
    registered = []

    class Registry:
        @staticmethod
        def get_supported_archs():
            return [name for name, _ in registered]

        @staticmethod
        def register_model(name, cls):
            registered.append((name, cls))

    base = type("TransformersForCausalLM", (), {
        "__init__": lambda self, *, vllm_config, prefix="": setattr(
            self, "model", SimpleNamespace(layers=[])),
    })
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models",
                        SimpleNamespace(ModelRegistry=Registry))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.transformers",
                        SimpleNamespace(TransformersForCausalLM=base))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner",
                        SimpleNamespace(GPUModelRunner=type("Runner", (), {
                            "prepare_inputs": lambda self, *args, **kwargs: None,
                        })))
    synchronization_calls = []
    monkeypatch.setattr("submerge.eval.vllm_submerge_model._install_prefill_synchronization",
                        lambda: synchronization_calls.append("installed"))
    calls = []
    monkeypatch.setattr("submerge.eval.vllm_submerge_model._install_shadow",
                        lambda model: calls.append("shadow"))
    assert register_submerge_dense_model() == "SubmergeTransformersForCausalLM"
    assert register_submerge_dense_model() == "SubmergeTransformersForCausalLM"
    assert synchronization_calls == ["installed", "installed"]
    assert len(registered) == 1
    assert registered[0][1].__module__ == "submerge.eval.vllm_dense_model"
    monkeypatch.setattr("submerge.eval.vllm_dense_model.install_physical_cache_audit",
                        lambda: calls.append("physical"))
    registered[0][1](vllm_config=object(), prefix="")
    assert calls == ["physical", "shadow"]


def test_dense_independent_batch_prefill_and_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "0")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path / "shadow.json"))
    monkeypatch.setenv("SUBMERGE_RK", "8")
    monkeypatch.setenv("SUBMERGE_RV", "8")
    monkeypatch.setitem(sys.modules, "dense_test_attention",
                        SimpleNamespace(apply_rotary_pos_emb=_apply_rotary))
    model, attention = _dense_model()
    _install_shadow(model)

    def run(hidden, positions, sequence_lengths, query_lengths):
        _metadata(monkeypatch, sequence_lengths, query_lengths=query_lengths)
        _INPUT_IDS_BY_MODEL[model] = torch.arange(hidden.shape[1]).unsqueeze(0)
        position_embeddings = model.model.rotary_emb(hidden, positions)
        output, weights = attention.forward(hidden, position_embeddings, None)
        assert weights is None
        return output.reshape(hidden.shape[1], -1)

    hidden = torch.randn(1, 14, 16, dtype=torch.bfloat16)
    actual = run(hidden, torch.arange(14).unsqueeze(0), [6, 8], [6, 8])
    expected = torch.cat([
        _direct_dense_reference(attention, attention._submerge_state_store.get(block),
                                hidden[:, start:end])
        for block, start, end in [(17, 0, 6), (18, 6, 14)]
    ])
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)

    hidden = torch.randn(1, 2, 16, dtype=torch.bfloat16)
    actual = run(hidden, torch.tensor([[6, 8]]), [7, 9], [1, 1])
    expected = torch.cat([
        _direct_dense_reference(attention, attention._submerge_state_store.get(block),
                                hidden[:, index:index + 1], reconstruct=True)
        for index, block in enumerate((17, 18))
    ])
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    assert attention._submerge_state_store.get(17).decode_steps == 1
    assert attention._submerge_state_store.get(18).decode_steps == 1
