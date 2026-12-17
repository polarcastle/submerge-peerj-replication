"""Dense full-attention HF adapter for the existing SubMerge vLLM hooks."""
from __future__ import annotations

import importlib
import types
import weakref

import torch

from .vllm_submerge_model import _install_input_capture, _record_shadow
from .vllm_latent_cache import install_physical_cache_audit


class _DensePositionCapture(torch.nn.Module):
    def __init__(self, rotary, owner):
        super().__init__()
        self.rotary = rotary
        object.__setattr__(self, "owner", weakref.ref(owner))

    def forward(self, hidden_states, position_ids):
        owner = self.owner()
        owner._submerge_dense_position_ids = position_ids.detach().clone()
        return self.rotary(hidden_states, position_ids)


def _dense_apply_rotary(attention, positions, query, key):
    cos, sin = attention._submerge_dense_rotary(key, positions)
    query = query.reshape(query.shape[0], attention.num_kv_heads, attention.head_dim)
    key = key.reshape(key.shape[0], attention.num_kv_heads, attention.head_dim)
    query = query.transpose(0, 1).unsqueeze(0)
    key = key.transpose(0, 1).unsqueeze(0)
    query, key = attention._submerge_apply_rope(query, key, cos, sin)
    return query[0].transpose(0, 1).flatten(1), key[0].transpose(0, 1).flatten(1)


def _dense_attention_forward(attention, hidden_states, position_embeddings,
                             attention_mask=None, cache=None, **kwargs):
    if cache is not None:
        raise NotImplementedError("dense SubMerge currently requires vLLM paged-cache mode")
    hidden_shape = (*hidden_states.shape[:-1],
                    attention.num_heads + 2 * attention.num_kv_heads, attention.head_dim)
    query, key, value = attention.qkv_proj(hidden_states).view(hidden_shape).split(
        [attention.num_heads, attention.num_kv_heads, attention.num_kv_heads], dim=-2)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    owner = attention._submerge_model_owner()
    if key.shape[0] != 1 or value.shape[0] != 1:
        raise ValueError("dense SubMerge expects flattened batch-one HF inputs")
    _record_shadow(attention, key[0].transpose(0, 1), value[0].transpose(0, 1),
                   positions=owner._submerge_dense_position_ids)
    query, key = attention._submerge_apply_rope(query, key, *position_embeddings)
    query = query[0].transpose(0, 1).flatten(1)
    key = key[0].transpose(0, 1).flatten(1)
    value = value[0].transpose(0, 1).flatten(1)
    output = attention.attn(query, key, value)
    output = output.reshape(*hidden_states.shape[:-1], -1).contiguous()
    return attention.o_proj(output), None


def install_dense_attention(model, attention) -> None:
    if not hasattr(model.model, "rotary_emb"):
        raise ValueError("dense adapter requires a model-level rotary embedding")
    if not hasattr(model.model.rotary_emb, "_submerge_dense_original"):
        model.model.rotary_emb = _DensePositionCapture(model.model.rotary_emb, model)
        model.model.rotary_emb._submerge_dense_original = True
    attention._submerge_dense_rotary = model.model.rotary_emb.rotary
    if attention.qkv_proj.head_size != attention.head_dim \
            or attention.qkv_proj.v_head_size != attention.head_dim:
        raise ValueError("dense adapter requires identical K/V head dimensions")
    attention.num_heads = attention.qkv_proj.num_heads
    attention.num_kv_heads = attention.qkv_proj.num_kv_heads
    attention._submerge_apply_rope = getattr(
        importlib.import_module(type(attention).__module__), "apply_rotary_pos_emb")
    attention._submerge_original_rotary = types.MethodType(_dense_apply_rotary, attention)
    attention._submerge_original_dense_forward = attention.forward
    attention.forward = types.MethodType(_dense_attention_forward, attention)


def register_submerge_dense_model():
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.transformers import TransformersForCausalLM
    from .vllm_submerge_model import (_install_input_capture, _install_prefill_synchronization,
                                      _install_shadow)

    _install_input_capture()
    _install_prefill_synchronization()
    install_physical_cache_audit()
    name = "SubmergeTransformersForCausalLM"
    if name not in ModelRegistry.get_supported_archs():
        class SubmergeTransformersForCausalLM(TransformersForCausalLM):
            def __init__(self, *, vllm_config, prefix=""):
                install_physical_cache_audit()
                super().__init__(vllm_config=vllm_config, prefix=prefix)
                _install_shadow(self)

        SubmergeTransformersForCausalLM.__module__ = __name__
        ModelRegistry.register_model(name, SubmergeTransformersForCausalLM)
    return ModelRegistry.get_model_cls(name) if hasattr(ModelRegistry, "get_model_cls") else name
