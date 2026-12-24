"""T1 自定义 KV Cache（实验说明书 Sec. 3 T1）。

设计要点：
- 只替换 8 个全注意力层的 cache 层对象（DynamicCache.layers[i]），GDN 层走原生
  LinearAttentionLayer，完全不动；
- 压缩层存 pre-RoPE Key 潜表示 Z^K 与 Value 潜表示 Z^V，注意力计算前在线重构并施加 RoPE；
- get_seq_length 返回绝对 token 数，保证 TextModel 的 position_ids / mask 构造正确；
- streaming 基线层存 post-RoPE K/V，按 sink+window 驱逐，并维护 cumulative_len
  （仿 DynamicSlidingWindowLayer）保证 RoPE 绝对位置正确。
"""
from __future__ import annotations

import types

import torch
from transformers.cache_utils import CacheLayerMixin, DynamicCache

from ..baselines.kivi import KIVICompressor
from ..compress.svd_compressor import SVDCompressor


# ---------------------------------------------------------------- 层对象 ----

class CompressedKVLayer(CacheLayerMixin):
    """压缩层：缓存 SVD 潜表示或 KIVI 量化态，并重构 pre-RoPE K/V。"""

    is_sliding = False

    def __init__(self, compressor: SVDCompressor):
        super().__init__()
        self.compressor = compressor

    # -- CacheLayerMixin 接口 --
    def lazy_initialization(self, key_states, value_states) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        """key_states: [B, H_kv, T_new, d] pre-RoPE；value_states 同形。"""
        assert key_states.shape[0] == 1, "本实验 B=1"
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.compressor.compress_prefill(key_states[0], value_states[0])
        else:
            self.compressor.update_decode(key_states[0], value_states[0])
        return None, None  # 重构由 reconstruct() 显式触发

    def reconstruct(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 [1, H, T_total, d] 的 pre-RoPE K̃ 与 Ṽ。"""
        K_rec, V_rec = self.compressor.reconstruct()
        return K_rec.unsqueeze(0), V_rec.unsqueeze(0)

    def get_seq_length(self) -> int:
        return self.compressor.n_tokens if self.is_initialized else 0

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def get_max_length(self) -> int:
        return -1

    # -- 记账 --
    def num_bytes(self) -> int:
        return self.compressor.num_bytes() if self.is_initialized else 0


class EvictionKVLayer(CacheLayerMixin):
    """StreamingLLM 式 sink+窗口驱逐层（存 post-RoPE K/V，全秩）。"""

    is_sliding = False

    def __init__(self, sink: int = 4, window: int = 1024):
        super().__init__()
        self.sink, self.window = sink, window
        self.cumulative_len = 0

    def lazy_initialization(self, key_states, value_states) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        """key_states/value_states: [B, H, T_new, d]，key 已施加 RoPE。"""
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.keys = key_states.clone()
            self.values = value_states.clone()
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)
        self.cumulative_len += key_states.shape[-2]
        self._evict()
        return self.keys, self.values

    def _evict(self) -> None:
        max_len = self.sink + self.window
        if self.keys.shape[-2] > max_len:
            self.keys = torch.cat([self.keys[..., : self.sink, :], self.keys[..., -self.window:, :]], dim=-2)
            self.values = torch.cat([self.values[..., : self.sink, :], self.values[..., -self.window:, :]], dim=-2)

    def get_seq_length(self) -> int:
        """绝对 token 数（供 position_ids）。"""
        return self.cumulative_len

    def stored_length(self) -> int:
        return 0 if not self.is_initialized else self.keys.shape[-2]

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.stored_length() + query_length, 0

    def get_max_length(self) -> int:
        return self.sink + self.window

    def num_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        return (self.keys.numel() + self.values.numel()) * self.keys.element_size()


# ---------------------------------------------------------------- 整体 Cache ----

class SubMergeCache(DynamicCache):
    """替换全注意力层为 SVD、KIVI 或驱逐层；其余层保持原生。"""

    def __init__(self, text_config, full_attn_layers: list[int], mode: str,
                 rank_table: dict[int, dict[str, int]] | None = None,
                 value_basis: dict[int, torch.Tensor] | None = None,
                 sink: int = 4, window: int = 1024,
                 reestimate_every: int = 0,
                 quant_bits: int | None = None,
                 kivi_bits: int = 2, kivi_group_size: int = 32,
                 kivi_residual_length: int = 32):
        super().__init__(config=text_config)
        self.mode = mode
        self.quant_bits = quant_bits
        self.kivi_bits = kivi_bits if mode == "kivi" else None
        self.kivi_group_size = kivi_group_size if mode == "kivi" else None
        self.kivi_residual_length = kivi_residual_length if mode == "kivi" else None
        self.full_attn_layers = list(full_attn_layers)
        for i in self.full_attn_layers:
            if mode == "svd":
                rt = rank_table[i]
                comp = SVDCompressor(
                    layer_idx=i,
                    num_kv_heads=text_config.num_key_value_heads,
                    head_dim=text_config.head_dim,
                    rK=rt["rK"], rV=rt["rV"],
                    value_basis=None if value_basis is None else value_basis[i],
                    reestimate_every=reestimate_every,
                    quant_bits=quant_bits,
                )
                self.layers[i] = CompressedKVLayer(comp)
            elif mode == "kivi":
                comp = KIVICompressor(
                    layer_idx=i, num_kv_heads=text_config.num_key_value_heads,
                    head_dim=text_config.head_dim, bits=kivi_bits,
                    group_size=kivi_group_size, residual_length=kivi_residual_length)
                self.layers[i] = CompressedKVLayer(comp)
            elif mode == "streaming":
                self.layers[i] = EvictionKVLayer(sink=sink, window=window)
            else:
                raise ValueError(mode)
        # Value 全局校准基为跨请求共享参数，记账只计一次
        self.shared_value_basis_bytes = 0
        if value_basis is not None:
            self.shared_value_basis_bytes = sum(
                v.numel() * v.element_size() for v in value_basis.values())

    def num_bytes(self) -> int:
        """逻辑等效字节数（仅全注意力层 KV；GDN 固定状态不计入，与说明书口径一致）。"""
        return sum(self.layers[i].num_bytes() for i in self.full_attn_layers)

    def kv_equiv_bytes_per_token(self) -> float:
        n = self.get_seq_length()
        if n == 0:
            return 0.0
        return (self.num_bytes() + self.shared_value_basis_bytes) / n


# ---------------------------------------------------------------- 模型 patch ----

def make_patched_forward(mode: str, rotary_emb, sink: int = 4, window: int = 1024):
    """生成替换 Qwen3_5Attention.forward 的函数。

    与原 forward 的差异仅在 KV 的获取路径：
      svd       —— pre-RoPE Key/Value 进压缩层，重构后对全序列施加 RoPE；
      streaming —— RoPE 照常先施加，缓存层按 sink+window 驱逐，注意力用显式窗口 mask。
    q/gate/o_proj 等路径与原实现逐行一致。
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb, eager_attention_forward)

    def forward(self, hidden_states, position_embeddings, attention_mask,
                past_key_values=None, cache_position=None, **kwargs):
        # transformers 5.27 起内部改以 `cache` 传参，旧名 past_key_values 会收到 None
        if past_key_values is None:
            past_key_values = kwargs.get("cache", None)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        # 与原实现一致：q_proj 同时产出 query 与 gate
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings  # 当前 token 的 [B, T_new, 64]

        layer = past_key_values.layers[self.layer_idx] if past_key_values is not None else None

        if mode == "svd":
            assert isinstance(layer, CompressedKVLayer), (
                f"layer_idx={self.layer_idx} got {type(layer).__name__}; "
                f"cache={type(past_key_values).__name__}")
            layer.update(key_states, value_states)          # pre-RoPE 压缩追加
            K_pre, V_full = layer.reconstruct()             # [1, H, T_total, d]
            T_total = K_pre.shape[-2]
            B = hidden_states.shape[0]
            pos = torch.arange(T_total, device=hidden_states.device)
            pos = pos.view(1, 1, -1).expand(3, B, -1)
            cos_f, sin_f = rotary_emb(hidden_states, pos)   # [B, T_total, 64]
            # query 用当前位置旋转；重构 K 用全序列位置旋转
            q_embed, _ = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            K_rope, _ = apply_rotary_pos_emb(K_pre, K_pre, cos_f, sin_f)
        elif mode == "streaming":
            assert isinstance(layer, EvictionKVLayer)
            q_embed, k_rope_new = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            K_rope, V_full = layer.update(k_rope_new, value_states)
            attention_mask = _streaming_mask(layer, q_embed.shape[-2], hidden_states)
        else:
            raise ValueError(mode)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward)
        attn_output, _ = attention_interface(
            self, q_embed, K_rope, V_full, attention_mask,
            dropout=0.0, scaling=self.scaling, **kwargs)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)     # attn_output_gate，勿丢
        return self.o_proj(attn_output), None

    return forward


def _streaming_mask(layer: EvictionKVLayer, q_len: int, ref: torch.Tensor) -> torch.Tensor | None:
    """StreamingLLM 窗口注意力 mask（加性，[1,1,T_q,T_stored]）。

    存储键对应绝对位置 P = [0..sink) ∪ [cumulative-stored_window .. cumulative)。
    query 绝对位置 p 允许 attend：j <= p 且 (j < sink 或 j >= p - window + 1)。
    decode（q_len=1）时恒等价于 attend-all，返回 None 让 sdpa 走快速路径。
    """
    if q_len == 1:
        return None
    stored = layer.stored_length()
    cum = layer.cumulative_len
    sink, window = layer.sink, layer.window
    dev = ref.device
    # 存储键的绝对位置
    tail = cum - (stored - sink)  # 窗口部分的第一个绝对位置
    key_abs = torch.cat([torch.arange(sink, device=dev),
                         torch.arange(tail, cum, device=dev)])
    q_abs = torch.arange(cum - q_len, cum, device=dev)
    allow = (key_abs[None, :] <= q_abs[:, None]) & (
        (key_abs[None, :] < sink) | (key_abs[None, :] > (q_abs[:, None] - window)))
    mask = torch.zeros(q_len, stored, dtype=ref.dtype, device=dev)
    mask[~allow] = torch.finfo(ref.dtype).min
    return mask.view(1, 1, q_len, stored)


def patch_model(model, mode: str, sink: int = 4, window: int = 1024,
                expected_layers: int = 8) -> int:
    """对全注意力层绑定 patched forward；返回 patch 层数。

    expected_layers 默认 8（Qwen3.5-4B 的全注意力层数），保护既有实验路径；
    其它架构做协议 smoke 时显式传入实际层数。
    """
    text_model = model.model
    rotary_emb = text_model.rotary_emb
    layer_types = list(getattr(text_model.config, "layer_types",
                               ["full_attention"] * len(text_model.layers)))
    n_patched = 0
    for i, layer in enumerate(text_model.layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            assert layer_types[i] == "linear_attention", f"层 {i} 既无 self_attn 也非 linear_attention"
            continue
        if not hasattr(model, "_submerge_orig_forwards"):
            model._submerge_orig_forwards = {}
        if i not in model._submerge_orig_forwards:
            model._submerge_orig_forwards[i] = attn.forward
        attn.forward = types.MethodType(make_patched_forward(mode, rotary_emb, sink, window), attn)
        n_patched += 1
    assert n_patched == expected_layers, f"patch 层数 {n_patched} != {expected_layers}"
    return n_patched


def unpatch_model(model) -> int:
    """恢复 patch_model 之前的原生 attention forward；返回恢复层数。

    用于 FullKV 参照臂：patched forward 断言压缩缓存类型，原生 DynamicCache
    必须走未 patch 的路径，否则 full 臂无法作为对照运行。
    """
    originals = getattr(model, "_submerge_orig_forwards", None)
    if not originals:
        return 0
    for i, fn in originals.items():
        model.model.layers[i].self_attn.forward = fn
    return len(originals)
