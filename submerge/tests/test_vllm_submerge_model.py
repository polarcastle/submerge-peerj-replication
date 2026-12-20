import json
import sys
import weakref
from types import SimpleNamespace

import pytest
import torch

from submerge.eval.vllm_submerge_model import (
    _CompressedAttention, _install_shadow, _request_token_ids, _state_attention_view,
    _install_input_capture, register_submerge_model, submerge_shadow_metrics,
    _requested_ranks, _native_prefix_reason)
from submerge.compress.svd_compressor import SVDCompressor
from submerge.eval.vllm_request_registry import (
    PromptRegistry, RequestBatchRow, RequestRegistration)
from submerge.serving.schema import PromptEnvelope, token_ids_sha256


class _Rotary(torch.nn.Module):
    is_neox_style = True

    def forward(self, positions, q, k):
        assert q.data_ptr() != k.data_ptr()
        self.last_positions = positions.clone()
        position_tokens = positions.shape[-1]
        assert q.shape[0] == k.shape[0] == position_tokens
        angles = positions[0] if positions.ndim == 2 else positions
        for tensor in (q, k):
            shaped = tensor.view(position_tokens, -1, 8)
            angle = angles.to(tensor.dtype).reshape(-1, 1)
            first = shaped[..., 0].clone()
            second = shaped[..., 1].clone()
            shaped[..., 0] = first * torch.cos(angle) - second * torch.sin(angle)
            shaped[..., 1] = first * torch.sin(angle) + second * torch.cos(angle)
        self.last_key = k.clone()
        return q, k


class _NativeAttention(torch.nn.Module):
    def forward(self, q, k, v):
        return q


class _Attention:
    def __init__(self):
        self.layer_idx = 3
        self.num_kv_heads = 4
        self.head_dim = 256
        self.rotary_emb = _Rotary()
        self.attn = _NativeAttention()
        self.use_fused_qk_norm_rope_gate = True

    def _project_qkv_gate(self, qkv, positions):
        q, k, v = qkv
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, None


def _dense_reference(attention, query):
    query_tokens = query.shape[0]
    key = attention._submerge_reference_k.flatten(1).clone()
    positions = getattr(attention, "_submerge_rope_positions", None)
    if positions is None:
        positions = torch.arange(key.shape[0], device=query.device)
    _, key = attention._submerge_original_rotary(positions, torch.empty_like(key), key)
    key = key.reshape(-1, attention.num_kv_heads, attention.head_dim).transpose(0, 1)
    value = attention._submerge_reference_v.transpose(0, 1)
    query = query.reshape(query_tokens, attention.num_heads, attention.head_dim).transpose(0, 1)
    repeats = attention.num_heads // attention.num_kv_heads
    key = key.repeat_interleave(repeats, dim=0)
    value = value.repeat_interleave(repeats, dim=0)
    scores = query.double() @ key.double().transpose(-1, -2) / attention.head_dim**0.5
    causal = torch.ones(query_tokens, key.shape[1], dtype=torch.bool).tril(
        diagonal=key.shape[1] - query_tokens)
    probabilities = scores.masked_fill(~causal, -torch.inf).softmax(dim=-1)
    return (probabilities @ value.double()).to(query.dtype).transpose(0, 1).reshape(
        query_tokens, -1)


class _Model:
    def __init__(self):
        self.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=_Attention(), layer_idx=3)])


def _metadata(monkeypatch, lengths, layer_name=None, query_lengths=None, first_block=17):
    query_lengths = lengths if query_lengths is None else query_lengths
    query_start = [0]
    for length in query_lengths:
        query_start.append(query_start[-1] + length)
    metadata = SimpleNamespace(
        seq_lens=lengths,
        query_start_loc=torch.tensor(query_start),
        block_table=torch.tensor([[first_block + index, 0] for index in range(len(lengths))]),
        slot_mapping=torch.arange(sum(lengths)))
    if layer_name is not None:
        metadata = {layer_name: metadata, "other_layer": SimpleNamespace(seq_lens=[999])}
    module = SimpleNamespace(get_forward_context=lambda: SimpleNamespace(
        attn_metadata=metadata))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", module)


def test_shadow_captures_prerope_and_computes_real_svd(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path / "shadow.json"))
    _metadata(monkeypatch, [8])
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    assert attention.use_fused_qk_norm_rope_gate is False
    assert isinstance(attention.attn, _NativeAttention)
    assert attention.rotary_emb.is_neox_style is True
    assert "owner" not in attention.rotary_emb._modules
    assert getattr(attention.rotary_emb.owner(), "_submerge_pending_key", None) is None
    key = torch.randn(8, 4, 256, dtype=torch.bfloat16)
    value = torch.randn(8, 4, 256, dtype=torch.bfloat16)
    query = torch.randn(8, 4, 256, dtype=torch.bfloat16)
    original_key = key.clone()
    attention._project_qkv_gate((query, key, value), torch.arange(8).repeat(3, 1))
    result = submerge_shadow_metrics(model)
    assert result["status"] == "shadow_capture_recorded"
    assert result["production_compression_enabled"] is False
    assert result["reference_storage_not_freed"] is True
    assert len(result["layers"]) == 1
    record = result["layers"][0]
    assert record["tokens"] == 8
    assert record["decode_steps"] == 0
    assert record["rank_k"] == 8 and record["rank_v"] == 8
    assert record["prefill_count"] == 1
    assert record["key_relative_error"] >= 0 and record["value_relative_error"] >= 0
    assert torch.equal(attention._submerge_reference_k, original_key)
    assert not torch.equal(attention._submerge_reference_k, key)
    saved = json.loads((tmp_path / "shadow.json").read_text())
    assert saved["shadow_only"] is True
    assert saved["production_performance_claim_allowed"] is False

    _metadata(monkeypatch, [9], query_lengths=[1])
    attention._project_qkv_gate((query[:1], key[:1], value[:1]), torch.full((3, 1), 8))
    assert attention._submerge_shadow_record["tokens"] == 9
    assert attention._submerge_shadow_record["decode_steps"] == 1
    assert attention._submerge_rope_positions.shape == (3, 9)
    assert attention._submerge_rope_positions[:, -1].tolist() == [8, 8, 8]


def test_shadow_rejects_multi_request_metadata(monkeypatch):
    _metadata(monkeypatch, [2, 2], query_lengths=[2, 2])
    model = _Model()
    _install_shadow(model)
    key = torch.randn(4, 4 * 256, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="single-request"):
        model.model.layers[0].self_attn._project_qkv_gate(
            (key.clone(), key, key.clone()), torch.zeros(4))


def test_prepare_inputs_capture_supports_inputs_embeds(monkeypatch):
    class Runner:
        def prepare_inputs(self, *args, **kwargs):
            return SimpleNamespace(num_tokens=3, input_ids=torch.tensor([5, 6, 7, 0]),
                                   req_ids=["request"], query_start_loc=torch.tensor([0, 3]))

    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner",
                        SimpleNamespace(GPUModelRunner=Runner))
    _install_input_capture()
    model = type("SubmergeQwen3_5ForCausalLM", (), {})()
    runner = Runner()
    runner.model = model
    runner.prepare_inputs()
    from submerge.eval.vllm_submerge_model import _INPUT_REQUEST_IDS_BY_MODEL
    assert _INPUT_REQUEST_IDS_BY_MODEL[model] == ["request"]
    attention = _Attention()
    attention._submerge_model_owner = weakref.ref(model)
    row = RequestBatchRow(0, 3, 3, 17, True)
    assert _request_token_ids(attention, row, 3) == [5, 6, 7]


def test_custom_architecture_is_registered_without_duplicate(monkeypatch):
    registered = []

    class Registry:
        @staticmethod
        def get_supported_archs():
            return [name for name, _ in registered]

        @staticmethod
        def register_model(name, cls):
            registered.append((name, cls))

    base = type("Qwen3_5ForCausalLM", (), {
        "__init__": lambda self, *, vllm_config, prefix="": setattr(
            self, "model", SimpleNamespace(layers=[])),
    })
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models",
                        SimpleNamespace(ModelRegistry=Registry))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_5",
                        SimpleNamespace(Qwen3_5ForCausalLM=base))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner",
                        SimpleNamespace(GPUModelRunner=type("Runner", (), {
                            "prepare_inputs": lambda self, *args, **kwargs: None,
                        })))
    assert register_submerge_model() == "SubmergeQwen3_5ForCausalLM"
    assert register_submerge_model() == "SubmergeQwen3_5ForCausalLM"
    assert len(registered) == 1
    assert registered[0][0] == "SubmergeQwen3_5ForCausalLM"
    assert registered[0][1].__module__ == "submerge.eval.vllm_submerge_model"
    instance = registered[0][1](vllm_config=SimpleNamespace(model_type="qwen3_5_text"))
    assert instance.model.layers == []


def test_shadow_reads_layer_mapped_flattened_vllm_kv(monkeypatch):
    layer_name = "model.layers.3.self_attn.attn"
    _metadata(monkeypatch, [8], layer_name=layer_name)
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    attention._submerge_original_attn.layer_name = layer_name
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    value = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    attention._project_qkv_gate((key.clone(), key, value), torch.zeros(8))
    record = submerge_shadow_metrics(model)["layers"][0]
    assert record["tokens"] == 8
    assert attention._submerge_reference_k.shape == (8, 4, 256)


def test_metadata_probe_records_sequence_and_block_identity(tmp_path, monkeypatch):
    output = tmp_path / "metadata.jsonl"
    monkeypatch.setenv("SUBMERGE_METADATA_OUT", str(output))
    layer_name = "model.layers.3.self_attn.attn"
    metadata = SimpleNamespace(
        seq_lens=[8], query_start_loc=torch.tensor([0, 8]),
        block_table=torch.tensor([[17, 0]]), slot_mapping=torch.arange(8))
    module = SimpleNamespace(get_forward_context=lambda: SimpleNamespace(
        attn_metadata={layer_name: metadata, "other_layer": SimpleNamespace(seq_lens=[999])}))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", module)
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    attention._submerge_original_attn.layer_name = layer_name
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    value = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    attention._project_qkv_gate((key.clone(), key, value), torch.arange(8).repeat(3, 1))
    row = json.loads(output.read_text().splitlines()[0])
    assert row["is_prefill"] is True
    assert row["sequence_lengths"] == [8]
    assert row["query_start_loc"] == [0, 8]
    assert row["block_table_head"] == [[17, 0]]
    assert row["slot_mapping_head"] == list(range(8))
    assert row["layer_name"] == layer_name


def test_input_capture_binds_prompt_to_registered_request(monkeypatch):
    token_ids = torch.arange(8)
    envelope = PromptEnvelope(
        request_id="request", tenant_id="tenant-a", system_scope_id="system-a",
        model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
        prompt_token_ids=tuple(token_ids.tolist()), rope_config_hash="rope", dtype="bf16")
    registration = RequestRegistration(envelope, "cohort-a", "request")
    model = _Model()
    model.model.forward = lambda input_ids, *args, **kwargs: "forward-ok"
    model._submerge_prompt_registry = PromptRegistry([registration])
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    layer_name = "model.layers.3.self_attn.attn"
    attention._submerge_original_attn.layer_name = layer_name
    _metadata(monkeypatch, [8], layer_name=layer_name)
    assert model.model.forward(token_ids) == "forward-ok"
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    value = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    attention._project_qkv_gate((key.clone(), key, value), torch.arange(8).repeat(3, 1))
    state = attention._submerge_state_store.get(17)
    assert state.identity.registration is registration
    assert state.role == "independent_svd"
    assert state.shadow_record["content_hash"] == token_ids_sha256(token_ids.tolist())
    assert state.shadow_record["registered"] is True


def test_metadata_probe_falls_back_to_shadow_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("SUBMERGE_METADATA_OUT", raising=False)
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path / "shadow"))
    monkeypatch.setenv("SUBMERGE_DEBUG_LAYERS", "3")
    _metadata(monkeypatch, [8])
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))
    assert (tmp_path / "metadata.jsonl").is_file()


def test_multi_single_prefill_uses_request_scoped_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_WARMUP_STATES", "1")
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path))
    _metadata(monkeypatch, [8])
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))
    path = tmp_path / "block_17_generation_1" / "layer_3.json"
    payload = json.loads(path.read_text())
    assert payload["multi_request_independent"] is True
    assert payload["layer"]["prefill_count"] == 1
    assert payload["layer"]["decode_steps"] == 0
    assert payload["layer"]["batch_size"] == 1
    assert payload["layer"]["role"] == "independent_svd"
    assert payload["layer"]["cohort_eligible"] is False
    attention.num_heads = 4
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "0")

    def forbidden_native(*args):
        raise AssertionError("single-row multi-request used native fallback")

    attention._submerge_original_attn_forward = forbidden_native
    query = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    output = attention.attn.forward(query, key, key.clone())
    assert output.shape == query.shape
    assert torch.isfinite(output).all()
    _metadata(monkeypatch, [9], query_lengths=[1])
    attention._project_qkv_gate((key[:1].clone(), key[:1], key[:1].clone()),
                                torch.full((3, 1), 8))
    payload = json.loads(path.read_text())
    assert payload["multi_request_independent"] is True
    assert payload["layer"]["prefill_count"] == 1
    assert payload["layer"]["decode_steps"] == 1
    assert payload["layer"]["batch_size"] == 1
    output = attention.attn.forward(query[:1], key[:1], key[:1].clone())
    assert output.shape == (1, query.shape[1])
    assert torch.isfinite(output).all()
    _metadata(monkeypatch, [8], first_block=18)
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))
    assert json.loads(path.read_text())["layer"]["prefill_count"] == 2
    second = json.loads((tmp_path / "block_18_generation_1" / "layer_3.json").read_text())
    assert second["layer"]["prefill_count"] == 2
    assert second["layer"]["decode_steps"] == 0
    assert second["layer"]["cohort_eligible"] is True


def test_serial_prefill_retires_previous_request_state(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "0")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_SYNCHRONIZED_PREFILL", "1")
    monkeypatch.setenv("SUBMERGE_COHORT_ENABLE", "0")
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path))
    _metadata(monkeypatch, [8], first_block=17)
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))
    store = attention._submerge_state_store
    assert [s.identity.block_id for s in store.active_states()] == [17]
    _metadata(monkeypatch, [8], first_block=25)
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))
    assert [s.identity.block_id for s in store.active_states()] == [25]
    assert store.prefill_count == 2
    with pytest.raises(KeyError):
        store.get(17)
    _metadata(monkeypatch, [8], first_block=17)
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))
    assert [(s.identity.block_id, s.identity.generation) for s in store.active_states()] == [(17, 2)]
    assert store.prefill_count == 3


def test_shadow_waits_for_model_ready_flag(tmp_path, monkeypatch):
    armed = tmp_path / "armed.flag"
    monkeypatch.setenv("SUBMERGE_SHADOW_ARMED_FILE", str(armed))
    _metadata(monkeypatch, [8])
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.zeros(8))
    assert submerge_shadow_metrics(model)["status"] == "no_shadow_records"
    armed.touch()
    attention._project_qkv_gate((key.clone(), key, key.clone()), torch.zeros(8))
    assert submerge_shadow_metrics(model)["status"] == "shadow_capture_recorded"


def test_compressed_attention_uses_reconstruction(monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "1")
    attention = _Attention()
    attention.num_heads = 4
    attention.num_kv_heads = 2
    attention.head_dim = 8
    attention._submerge_original_rotary = _Rotary()
    key = torch.randn(3, 2, 8)
    value = torch.randn(3, 2, 8)
    attention._submerge_reference_k = key.clone()
    attention._submerge_reference_v = value.clone()
    attention._submerge_original_attn = lambda q, k, v: _dense_reference(attention, q)
    attention._submerge_shadow_record = {}
    compressor = SVDCompressor(layer_idx=3, num_kv_heads=2, head_dim=8, rK=8, rV=8)
    compressor.compress_prefill(key.transpose(0, 1), value.transpose(0, 1))
    attention._submerge_compressor = compressor
    query = torch.randn(3, 4 * 8)
    query, _ = attention._submerge_original_rotary(
        torch.arange(3), query, torch.empty(3, 2 * 8))
    output = _CompressedAttention(attention)(query, key.flatten(1), value.flatten(1))
    assert output.shape == (3, 4 * 8)
    assert torch.isfinite(output).all()
    assert attention._submerge_shadow_record["active_relative_error"] < 1e-5
    assert attention._submerge_shadow_record["dense_path_relative_error"] < 1e-5
    torch.testing.assert_close(attention._submerge_reference_k, key)
    torch.testing.assert_close(attention._submerge_reference_v, value)
    expected_rope = key.flatten(1).clone()
    attention._submerge_original_rotary(
        torch.arange(3), torch.empty_like(expected_rope), expected_rope)
    torch.testing.assert_close(attention._submerge_original_rotary.last_key, expected_rope)

    model = _Model()
    _install_shadow(model)
    bound_attention = model.model.layers[0].self_attn
    bound_attention.num_heads = 4
    bound_attention.num_kv_heads = 2
    bound_attention.head_dim = 8
    bound_attention._submerge_compressor = compressor
    bound_attention._submerge_reference_k = key.clone()
    bound_attention._submerge_reference_v = value.clone()
    bound_attention._submerge_original_attn_forward = (
        lambda q, k, v: _dense_reference(bound_attention, q))
    bound_output = bound_attention.attn.forward(
        query.reshape(3, 4, 8), key.flatten(1), value.flatten(1))
    assert bound_output.shape == (3, 4 * 8)
    assert torch.isfinite(bound_output).all()
    assert bound_attention._submerge_original_rotary.last_key.shape == (3, 2 * 8)
    assert bound_attention._submerge_shadow_record["dense_path_relative_error"] < 1e-5
    assert bound_attention._submerge_shadow_record["active_relative_error"] < 1e-5


def test_new_prefill_resets_request_state(monkeypatch):
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    value = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    query = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    original_key = key.reshape(8, 4, 256).clone()
    _metadata(monkeypatch, [8])
    attention._project_qkv_gate((query, key, value), torch.arange(8).repeat(3, 1))
    first_compressor = attention._submerge_compressor
    assert attention._submerge_shadow_record["prefill_count"] == 1
    torch.testing.assert_close(attention._submerge_reference_k, original_key)

    key = torch.randn(1, 4 * 256, dtype=torch.bfloat16)
    value = torch.randn(1, 4 * 256, dtype=torch.bfloat16)
    _metadata(monkeypatch, [9], query_lengths=[1])
    attention._project_qkv_gate((query[:1], key, value), torch.full((3, 1), 8))
    assert attention._submerge_shadow_record["tokens"] == 9
    assert attention._submerge_shadow_record["decode_steps"] == 1
    assert attention._submerge_shadow_record["prefill_count"] == 1

    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    value = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    original_key = key.reshape(8, 4, 256).clone()
    _metadata(monkeypatch, [8])
    attention._project_qkv_gate((query, key, value), torch.arange(8).repeat(3, 1))
    assert attention._submerge_compressor is not first_compressor
    assert attention._submerge_shadow_record["tokens"] == 8
    assert attention._submerge_shadow_record["decode_steps"] == 0
    assert attention._submerge_shadow_record["prefill_count"] == 2
    assert attention._submerge_rope_positions.shape == (3, 8)
    torch.testing.assert_close(attention._submerge_reference_k, original_key)


def test_shadow_rejects_cached_or_chunked_prefill(monkeypatch):
    _metadata(monkeypatch, [16], query_lengths=[8])
    model = _Model()
    _install_shadow(model)
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="cached prefixes"):
        model.model.layers[0].self_attn._project_qkv_gate(
            (key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))


def test_active_requires_attention_metadata(monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    module = SimpleNamespace(get_forward_context=lambda: SimpleNamespace(attn_metadata=None))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", module)
    model = _Model()
    _install_shadow(model)
    key = torch.randn(8, 4 * 256, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="attention metadata"):
        model.model.layers[0].self_attn._project_qkv_gate(
            (key.clone(), key, key.clone()), torch.arange(8).repeat(3, 1))


def test_compressed_attention_single_token_decode_uses_all_cached_tokens(monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "1")
    attention = _Attention()
    attention.num_heads = 4
    attention.num_kv_heads = 2
    attention.head_dim = 8
    attention._submerge_original_rotary = _Rotary()
    key = torch.randn(9, 2, 8)
    value = torch.randn(9, 2, 8)
    attention._submerge_reference_k = key
    attention._submerge_reference_v = value
    attention._submerge_original_attn = lambda q, k, v: _dense_reference(attention, q)
    compressor = SVDCompressor(layer_idx=3, num_kv_heads=2, head_dim=8, rK=8, rV=8)
    compressor.compress_prefill(key[:8].transpose(0, 1), value[:8].transpose(0, 1))
    compressor.update_decode(key[8:].transpose(0, 1), value[8:].transpose(0, 1))
    attention._submerge_compressor = compressor
    attention._submerge_rope_positions = torch.arange(9).repeat(3, 1)
    query = torch.randn(1, 4 * 8)
    query, _ = attention._submerge_original_rotary(
        torch.full((3, 1), 8), query, torch.empty(1, 2 * 8))
    output = _CompressedAttention(attention)(query, key.flatten(1), value.flatten(1))
    assert output.shape == (1, 4 * 8)
    assert attention._submerge_shadow_record["dense_path_relative_error"] < 1e-5
    assert attention._submerge_shadow_record["active_relative_error"] < 1e-5
    assert attention._submerge_original_rotary.last_positions.shape == (3, 9)


def test_multi_request_independent_prefill_and_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "1")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path))
    monkeypatch.setenv("SUBMERGE_METADATA_OUT", str(tmp_path / "metadata.jsonl"))
    registrations = []
    for request_id, token_ids, master_id in (
            ("master", list(range(8)), "master"), ("member", list(range(8, 16)), "master")):
        envelope = PromptEnvelope(
            request_id=request_id, tenant_id="tenant-a", system_scope_id="system-a",
            model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
            prompt_token_ids=tuple(token_ids), rope_config_hash="rope", dtype="bf16")
        registrations.append(RequestRegistration(envelope, "cohort-a", master_id))
    model = _Model()
    model.model.forward = lambda input_ids, *args, **kwargs: "forward-ok"
    model._submerge_prompt_registry = PromptRegistry(registrations)
    attention = model.model.layers[0].self_attn
    attention.num_heads = 4
    attention.num_kv_heads = 2
    attention.head_dim = 8
    _install_shadow(model)
    layer_name = "model.layers.3.self_attn.attn"
    attention._submerge_original_attn.layer_name = layer_name
    monkeypatch.setenv("SUBMERGE_DEBUG_DIR", "")

    def set_metadata(starts, sequence_lengths, block_ids):
        metadata = SimpleNamespace(
            seq_lens=sequence_lengths, query_start_loc=torch.tensor(starts),
            block_table=torch.tensor([[block, 0] for block in block_ids]),
            slot_mapping=torch.arange(starts[-1]))
        module = SimpleNamespace(get_forward_context=lambda: SimpleNamespace(
            attn_metadata={layer_name: metadata}))
        monkeypatch.setitem(sys.modules, "vllm.forward_context", module)
        return metadata

    set_metadata([0, 8, 16], [8, 8], [17, 23])
    model.model.forward(torch.arange(16))
    query = torch.randn(16, 4 * 8)
    key = torch.randn(16, 2 * 8)
    value = torch.randn(16, 2 * 8)
    positions = torch.arange(8).repeat(3, 2)
    query, key, value, _ = attention._project_qkv_gate((query, key, value), positions)
    store = attention._submerge_state_store
    first, second = store.get(17), store.get(23)
    assert first.compressor is not second.compressor
    assert first.identity.registration.envelope.request_id == "master"
    assert second.identity.registration.envelope.request_id == "member"
    assert first.role == second.role == "independent_svd"
    probe = tmp_path / "metadata.jsonl"
    assert probe.is_file()
    assert any(json.loads(line).get("is_prefill") for line in probe.read_text().splitlines())
    rows = attention._submerge_current_rows
    native_reference = torch.cat([
        _dense_reference(_state_attention_view(attention, first, rows), query[:8]),
        _dense_reference(_state_attention_view(attention, second, rows), query[8:]),
    ])
    native_calls = []

    def native_attention(q, k, v):
        native_calls.append(1)
        return native_reference

    attention._submerge_original_attn_forward = native_attention
    output = attention.attn.forward(query, key, value)
    assert output.shape == (16, 4 * 8)
    torch.testing.assert_close(output, native_reference, rtol=1e-4, atol=1e-4)
    assert len(native_calls) == 1
    for state in (first, second):
        assert state.shadow_record["dense_path_relative_error"] < 1e-5
        assert state.shadow_record["active_relative_error"] < 1e-5
        assert state.shadow_record["tokens"] == 8
        assert state.shadow_record["decode_steps"] == 0
        assert state.shadow_record["prefill_count"] == 2
        assert state.shadow_record["native_batch_calls"] == 1
        assert state.shadow_record["batch_size"] == 2
        assert state.shadow_record["registered"] is True
        payload = json.loads((tmp_path / f"block_{state.identity.block_id}_generation_1" /
                              "layer_3.json").read_text())
        assert payload["multi_request_independent"] is True
        assert payload["active_merge_enabled"] is False

    set_metadata([0, 1, 2], [9, 9], [17, 23])
    model.model.forward(torch.tensor([16, 17]))
    query = torch.randn(2, 4 * 8)
    key = torch.randn(2, 2 * 8)
    value = torch.randn(2, 2 * 8)
    positions = torch.full((3, 2), 8)
    query, key, value, _ = attention._project_qkv_gate((query, key, value), positions)
    native_reference = torch.cat([
        _dense_reference(_state_attention_view(attention, first, rows), query[:1]),
        _dense_reference(_state_attention_view(attention, second, rows), query[1:]),
    ])
    attention._submerge_original_attn_forward = native_attention
    native_calls.clear()
    output = attention.attn.forward(query, key, value)
    assert output.shape == (2, 4 * 8)
    torch.testing.assert_close(output, native_reference, rtol=1e-4, atol=1e-4)
    assert len(native_calls) == 1
    for state in (first, second):
        assert state.compressor.n_tokens == 9
        assert state.decode_steps == 1
        assert state.shadow_record["dense_path_relative_error"] < 1e-5
        assert state.shadow_record["active_relative_error"] < 1e-5
        assert state.shadow_record["native_batch_calls"] == 2
        assert len(state.validation_history) == 2


def test_registered_cohort_merges_in_model(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "1")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_COHORT_ENABLE", "1")
    monkeypatch.setenv("SUBMERGE_COHORT_TAU", "0.90")
    monkeypatch.setenv("SUBMERGE_COHORT_ETA", "0.15")
    monkeypatch.setenv("SUBMERGE_SHADOW_OUT", str(tmp_path))
    registrations = []
    for request_id, token_ids, master_id in (
            ("master", list(range(8)), "master"), ("member", list(range(8, 16)), "master")):
        envelope = PromptEnvelope(
            request_id=request_id, tenant_id="tenant-a", system_scope_id="system-a",
            model_key="qwen", tokenizer_hash="tokenizer", chat_template_hash="template",
            prompt_token_ids=tuple(token_ids), rope_config_hash="rope", dtype="bf16")
        registrations.append(RequestRegistration(envelope, "cohort-a", master_id))
    model = _Model()
    model.model.forward = lambda input_ids, *args, **kwargs: "forward-ok"
    model._submerge_prompt_registry = PromptRegistry(registrations)
    attention = model.model.layers[0].self_attn
    attention.num_heads = 4
    attention.num_kv_heads = 2
    attention.head_dim = 8
    _install_shadow(model)
    layer_name = "model.layers.3.self_attn.attn"
    attention._submerge_original_attn.layer_name = layer_name
    metadata = SimpleNamespace(
        seq_lens=[8, 8], query_start_loc=torch.tensor([0, 8, 16]),
        block_table=torch.tensor([[17, 0], [23, 0]]), slot_mapping=torch.arange(16))
    module = SimpleNamespace(get_forward_context=lambda: SimpleNamespace(
        attn_metadata={layer_name: metadata}))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", module)
    model.model.forward(torch.arange(16))
    query = torch.randn(16, 4 * 8)
    key = torch.randn(8, 2 * 8).repeat(2, 1)
    value = torch.randn(16, 2 * 8)
    positions = torch.arange(8).repeat(3, 2)
    query, key, value, _ = attention._project_qkv_gate((query, key, value), positions)
    store = attention._submerge_state_store
    master, member = store.get(17), store.get(23)
    assert master.role == "cohort_master"
    assert member.role == "cohort_member"
    assert member.merge_report["basis_transition"] is True
    assert member.merge_report["score"] >= 0.90
    assert member.accounting_bytes == member.merge_report["member_bytes"]
    assert member.shadow_record["compressed_bytes"] == member.accounting_bytes
    assert submerge_shadow_metrics(model)["active_merge_enabled"] is True
    rows = attention._submerge_current_rows
    native_reference = torch.cat([
        _dense_reference(_state_attention_view(attention, master, rows), query[:8]),
        _dense_reference(_state_attention_view(attention, member, rows), query[8:]),
    ])
    attention._submerge_original_attn_forward = lambda q, k, v: native_reference
    output = attention.attn.forward(query, key, value)
    assert output.shape == (16, 4 * 8)
    torch.testing.assert_close(output, native_reference, rtol=0.02, atol=0.02)
    assert member.shadow_record["dense_path_relative_error"] < 1e-5
    assert member.shadow_record["active_relative_error"] < 0.02
    assert member.shadow_record["native_batch_calls"] == 1
    payload = json.loads((tmp_path / "block_23_generation_1" / "layer_3.json").read_text())
    assert payload["active_merge_enabled"] is True
    assert payload["layer"]["merge"]["basis_transition"] is True


def test_active_profile_falls_back_before_compressor_is_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_SHADOW_ARMED_FILE", str(tmp_path / "not-armed.flag"))
    model = _Model()
    _install_shadow(model)
    attention = model.model.layers[0].self_attn
    query = torch.randn(3, 4 * 256, dtype=torch.bfloat16)
    result = attention.attn.forward(query, query, query)
    assert torch.equal(result, query)


def test_requested_ranks_preserve_default_and_validate_explicit_values(monkeypatch):
    monkeypatch.delenv("SUBMERGE_RK", raising=False)
    monkeypatch.delenv("SUBMERGE_RV", raising=False)
    assert _requested_ranks() == (96, 128)
    monkeypatch.setenv("SUBMERGE_RK", "128")
    monkeypatch.setenv("SUBMERGE_RV", "192")
    assert _requested_ranks() == (128, 192)
    monkeypatch.setenv("SUBMERGE_RV", "257")
    with pytest.raises(ValueError, match="must be in"):
        _requested_ranks()


def test_explicit_rank_exceeding_head_dim_is_rejected(monkeypatch):
    monkeypatch.setenv("SUBMERGE_RK", "128")
    monkeypatch.setenv("SUBMERGE_RV", "192")
    model = _Model()
    model.model.layers[0].self_attn.head_dim = 8
    with pytest.raises(ValueError, match="head_dim"):
        _install_shadow(model)

def test_hybrid_batch_uses_native_output_for_prefix_and_compressed_state_for_member(monkeypatch):
    from submerge.eval.vllm_request_state import RequestStateStore
    from submerge.eval.vllm_submerge_model import _compressed_attention_batch

    monkeypatch.setenv("SUBMERGE_PREFIX_FIRST", "1")
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "0")
    store = RequestStateStore(3, 1, 4, rK=1, rV=1)
    key = torch.randn(2, 1, 4)
    value = torch.randn(2, 1, 4)
    state = store.begin_prefill(23, [9, 10], key, value, torch.arange(2))
    native_calls = []

    def native(q, k, v):
        native_calls.append(1)
        return torch.full_like(q, 3.0)

    attention = SimpleNamespace(layer_idx=3, num_heads=1, num_kv_heads=1, head_dim=4,
                                _submerge_state_store=store,
                                _submerge_original_rotary=lambda positions, q, k: (q, k),
                                _submerge_original_attn=object(),
                                _submerge_original_attn_forward=native)
    query = torch.randn(4, 4)
    rows = [RequestBatchRow(0, 2, 6, 17, False, cached_prefix=True),
            RequestBatchRow(2, 4, 2, 23, True)]
    output = _compressed_attention_batch(attention, query, query.clone(), query.clone(), rows)
    assert torch.equal(output[:2], torch.full_like(query[:2], 3.0))
    view = _state_attention_view(attention, state, rows)
    expected = _CompressedAttention(view)._compressed_attention_single(
        query[2:], query[2:], query[2:])
    torch.testing.assert_close(output[2:], expected)
    assert len(native_calls) == 1
    assert store.native_prefix_blocks == set()
    store.native_prefix_blocks.add(17)
    decode = RequestBatchRow(0, 1, 7, 17, False)
    assert _native_prefix_reason(attention, decode, 1) == "prefix_only_decode"


def test_hybrid_prefix_request_identity_survives_decode_block_change(monkeypatch):
    from submerge.eval.vllm_request_state import RequestStateStore

    monkeypatch.setenv("SUBMERGE_PREFIX_FIRST", "1")
    store = RequestStateStore(3, 1, 4, rK=1, rV=1)
    attention = SimpleNamespace(layer_idx=3, _submerge_state_store=store)
    store.native_prefix_request_ids.add("prefix-request")
    decode = RequestBatchRow(0, 1, 9, 31, False, request_key="prefix-request")
    assert _native_prefix_reason(attention, decode, 1) == "prefix_only_decode"
    unrelated = RequestBatchRow(0, 1, 8, 17, False, request_key="fuzzy-request")
    assert _native_prefix_reason(attention, unrelated, 1) is None
