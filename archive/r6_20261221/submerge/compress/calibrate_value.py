"""T3 Value 全局校准基 + Key 谱统计（实验说明书 Sec. 3 T3 / T4 数据源）。

一趟 WikiText-2 校准 prefill，在 8 个全注意力层 hook 捕获：
  - pre-RoPE Key 二阶矩 M_Kpre[h]  （含 RoPE/NoPE 子块谱的全部信息）
  - post-RoPE Key 二阶矩 M_Kpost[h]（E1 对照"满秩化"主张）
  - Value 二阶矩 M_V[h]            （特征分解 → 全局正交基 W^V）
逐样本累加 256×256 二阶矩，不物化全部激活，显存可控。
"""
from __future__ import annotations

import types
from contextlib import contextmanager

import torch


@contextmanager
def capture_kv(model, full_attn_layers: list[int]):
    """monkey-patch 全注意力层 forward：复制原逻辑，捕获 pre/post-RoPE Key 与 Value。

    产出 captures: {layer_idx: {"k_pre": [H,T,d], "k_post": [H,T,d], "v": [H,T,d]}}
    每次 forward 覆写（调用方在每次 prefill 后及时取走/累加）。
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb, eager_attention_forward)

    captures: dict[int, dict[str, torch.Tensor]] = {}

    def make_forward(layer_idx):
        def forward(self, hidden_states, position_embeddings, attention_mask,
                    past_key_values=None, cache_position=None, **kwargs):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            query_states, gate = torch.chunk(
                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(*input_shape, -1)
            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            k_pre = key_states
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            captures[layer_idx] = {
                "k_pre": k_pre[0].detach(),
                "k_post": key_states[0].detach(),
                "v": value_states[0].detach(),
            }
            if past_key_values is not None:
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx)
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward)
            attn_output, _ = attention_interface(
                self, query_states, key_states, value_states, attention_mask,
                dropout=0.0, scaling=self.scaling, **kwargs)
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            return self.o_proj(attn_output), None
        return forward

    patched = []
    for i, layer in enumerate(model.model.layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        attn.forward = types.MethodType(make_forward(i), attn)
        patched.append((attn, i))
    assert len(patched) == len(full_attn_layers) == 8
    try:
        yield captures
    finally:
        # 恢复原 forward：重新绑定类方法
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
        for attn, _ in patched:
            attn.forward = types.MethodType(Qwen3_5Attention.forward, attn)


class MomentAccumulator:
    """逐层逐头累加二阶矩（FP32）。value_basis / 谱分析的共同数据源。"""

    def __init__(self, full_attn_layers: list[int], num_kv_heads: int, head_dim: int,
                 device: str = "cuda"):
        self.layers = list(full_attn_layers)
        self.H, self.d = num_kv_heads, head_dim
        self.device = device
        d, H = head_dim, num_kv_heads
        self.M = {
            kind: {l: torch.zeros(H, d, d, dtype=torch.float32, device=device)
                   for l in self.layers}
            for kind in ("k_pre", "k_post", "v")
        }
        self.n_tokens = 0

    @torch.inference_mode()
    def add(self, captures: dict[int, dict[str, torch.Tensor]]) -> None:
        T = None
        for l in self.layers:
            for kind in ("k_pre", "k_post", "v"):
                X = captures[l][kind].float()          # [H, T, d]
                self.M[kind][l] += torch.bmm(X.transpose(1, 2), X)
                T = X.shape[1]
        self.n_tokens += T

    def eigendecomp(self, kind: str) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """返回 {layer: (evals 降序 [H,d], evecs [H,d,d] 列为主序)}。FP64 分解保精度。"""
        out = {}
        for l in self.layers:
            evals, evecs = torch.linalg.eigh(self.M[kind][l].double())   # 升序
            out[l] = (evals.flip(-1).clamp_min(0), evecs.flip(-1))
        return out


@torch.inference_mode()
def calibrate(model, tokenizer, chunks: list[torch.Tensor], n_samples: int = 256,
              seq_len: int = 1024, full_attn_layers: list[int] | None = None,
              num_kv_heads: int = 4, head_dim: int = 256,
              progress=None) -> MomentAccumulator:
    """校准主流程：对 n_samples 条预切 chunk（各 seq_len token）跑 prefill 并累加二阶矩。"""
    if full_attn_layers is None:
        cfg = model.config
        full_attn_layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    acc = MomentAccumulator(full_attn_layers, num_kv_heads, head_dim)
    with capture_kv(model, full_attn_layers) as captures:
        for i, ids in enumerate(chunks[:n_samples]):
            ids = ids[:seq_len].view(1, -1).to("cuda")
            if ids.shape[1] < 8:
                continue
            model(ids, use_cache=False)
            acc.add(captures)
            if progress and (i + 1) % 16 == 0:
                progress(i + 1)
    return acc
