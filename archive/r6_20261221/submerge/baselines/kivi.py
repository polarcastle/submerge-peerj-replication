"""KIVI-style asymmetric KV quantization with explicit packed-byte accounting.

Reference: Liu et al., ICML 2024, https://proceedings.mlr.press/v235/liu24bz.html
Official reference implementation: https://github.com/jy-yuan/KIVI at
876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6 (MIT).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class PackedGroupedTensor:
    codes: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    bits: int
    group_size: int
    axis: int
    original_shape: tuple[int, ...]
    original_length: int
    dtype: torch.dtype

    def num_bytes(self) -> int:
        return self.codes.numel() + (self.scales.numel() + self.zeros.numel()) * 2


def _validate(bits: int, group_size: int) -> None:
    if bits not in (2, 4):
        raise ValueError("KIVI-style packing supports 2-bit and 4-bit")
    if group_size < 1:
        raise ValueError("group_size must be positive")


def pack_codes(values: torch.Tensor, bits: int) -> torch.Tensor:
    if bits not in (2, 4) or values.dtype != torch.uint8:
        raise ValueError("pack_codes expects uint8 values and 2/4 bits")
    per_byte = 8 // bits
    flat = values.contiguous().reshape(-1)
    padding = (-flat.numel()) % per_byte
    if padding:
        flat = torch.cat([flat, flat.new_zeros(padding)])
    grouped = flat.reshape(-1, per_byte)
    output = torch.zeros(grouped.shape[0], dtype=torch.uint8, device=values.device)
    for index in range(per_byte):
        output |= (grouped[:, index] << (index * bits)).to(torch.uint8)
    return output


def unpack_codes(codes: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    if bits not in (2, 4) or codes.dtype != torch.uint8 or numel < 0:
        raise ValueError("invalid packed-code request")
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    columns = []
    for index in range(per_byte):
        columns.append((codes >> (index * bits)) & mask)
    values = torch.stack(columns, dim=-1).reshape(-1)
    if numel > values.numel():
        raise ValueError("requested more values than the packed representation contains")
    return values[:numel]


def quantize_grouped(x: torch.Tensor, *, axis: int, group_size: int = 32,
                     bits: int = 2) -> PackedGroupedTensor:
    _validate(bits, group_size)
    if x.numel() == 0:
        raise ValueError("cannot quantize an empty tensor")
    axis = axis % x.dim()
    original_shape = tuple(x.shape)
    original_length = original_shape[axis]
    moved = x.float().movedim(axis, -1)
    lead_shape = tuple(moved.shape[:-1])
    n_groups = math.ceil(original_length / group_size)
    padded_length = n_groups * group_size
    padding = padded_length - original_length
    if padding:
        pad = moved[..., -1:].expand(*lead_shape, padding)
        moved = torch.cat([moved, pad], dim=-1)
    grouped = moved.reshape(*lead_shape, n_groups, group_size)
    minima = grouped.min(dim=-1).values
    maxima = grouped.max(dim=-1).values
    qmax = 2 ** bits - 1
    scale = (maxima - minima) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round((grouped - minima.unsqueeze(-1)) / scale.unsqueeze(-1))
    q = q.clamp_(0, qmax).to(torch.uint8)
    codes = pack_codes(q, bits)
    return PackedGroupedTensor(
        codes=codes, scales=scale.to(torch.bfloat16), zeros=minima.to(torch.bfloat16),
        bits=bits, group_size=group_size, axis=axis, original_shape=original_shape,
        original_length=original_length, dtype=x.dtype)


def dequantize_grouped(value: PackedGroupedTensor) -> torch.Tensor:
    _validate(value.bits, value.group_size)
    lead_shape = value.original_shape[:value.axis] + value.original_shape[value.axis + 1:]
    n_groups = math.ceil(value.original_length / value.group_size)
    expected_shape = (*lead_shape, n_groups)
    if tuple(value.scales.shape) != expected_shape or tuple(value.zeros.shape) != expected_shape:
        raise ValueError("quantization parameter shape mismatch")
    q = unpack_codes(value.codes, value.bits, math.prod(expected_shape) * value.group_size)
    q = q.reshape(*lead_shape, n_groups, value.group_size)
    reconstructed = q.float() * value.scales.float().unsqueeze(-1) \
        + value.zeros.float().unsqueeze(-1)
    reconstructed = reconstructed.reshape(*lead_shape, n_groups * value.group_size)
    reconstructed = reconstructed[..., :value.original_length]
    return reconstructed.movedim(-1, value.axis).to(value.dtype)


class KIVICompressor:
    """One request and one full-attention layer, with pre-RoPE Key and Value."""

    def __init__(self, layer_idx: int, num_kv_heads: int, head_dim: int,
                 *, bits: int = 2, group_size: int = 32, residual_length: int = 32):
        _validate(bits, group_size)
        if residual_length < 1 or residual_length % group_size:
            raise ValueError("residual_length must be a positive multiple of group_size")
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.bits = bits
        self.group_size = group_size
        self.residual_length = residual_length
        self.key_blocks: list[PackedGroupedTensor] = []
        self.value_blocks: list[PackedGroupedTensor] = []
        self.recent_k: torch.Tensor | None = None
        self.recent_v: torch.Tensor | None = None
        self.n_tokens = 0
        self.key_basis = None
        self.value_basis = None
        self.value_basis_used = None
        self.singular_values = None

    def compress_prefill(self, K: torch.Tensor, V: torch.Tensor) -> None:
        if K.shape != V.shape or K.dim() != 3:
            raise ValueError("K and V must have identical [H,T,d] shapes")
        H, T, d = K.shape
        if H != self.num_kv_heads or d != self.head_dim or T < 1:
            raise ValueError("invalid prefill shape")
        key_quantized = T - (T % self.residual_length) if T >= self.residual_length else 0
        value_quantized = max(0, T - self.residual_length)
        self.key_blocks = []
        self.value_blocks = []
        if key_quantized:
            self.key_blocks.append(quantize_grouped(
                K[:, :key_quantized], axis=1, group_size=self.group_size, bits=self.bits))
        if value_quantized:
            self.value_blocks.append(quantize_grouped(
                V[:, :value_quantized], axis=2, group_size=self.group_size, bits=self.bits))
        self.recent_k = K[:, key_quantized:].detach().clone()
        self.recent_v = V[:, value_quantized:].detach().clone()
        self.n_tokens = T

    def update_decode(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        if self.recent_k is None or self.recent_v is None:
            raise RuntimeError("prefill must precede decode")
        if k_new.shape != v_new.shape or k_new.dim() != 3 \
                or k_new.shape[0] != self.num_kv_heads or k_new.shape[2] != self.head_dim:
            raise ValueError("invalid decode shape")
        for index in range(k_new.shape[1]):
            key = k_new[:, index:index + 1]
            value = v_new[:, index:index + 1]
            self.recent_k = torch.cat([self.recent_k, key], dim=1)
            if self.recent_k.shape[1] == self.residual_length:
                self.key_blocks.append(quantize_grouped(
                    self.recent_k, axis=1, group_size=self.group_size, bits=self.bits))
                self.recent_k = self.recent_k[:, :0].clone()
            self.recent_v = torch.cat([self.recent_v, value], dim=1)
            if self.recent_v.shape[1] > self.residual_length:
                oldest = self.recent_v[:, :1]
                self.value_blocks.append(quantize_grouped(
                    oldest, axis=2, group_size=self.group_size, bits=self.bits))
                self.recent_v = self.recent_v[:, 1:].clone()
            self.n_tokens += 1

    def reconstruct(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.recent_k is None or self.recent_v is None:
            raise RuntimeError("compressor is not initialized")
        keys = [dequantize_grouped(block) for block in self.key_blocks]
        values = [dequantize_grouped(block) for block in self.value_blocks]
        keys.append(self.recent_k)
        values.append(self.recent_v)
        K = torch.cat(keys, dim=1)
        V = torch.cat(values, dim=1)
        if K.shape[1] != self.n_tokens or V.shape[1] != self.n_tokens:
            raise RuntimeError("quantized state length mismatch")
        return K, V

    def bytes_breakdown(self) -> dict[str, int]:
        output = dict.fromkeys(("key_codes", "key_scales", "key_zeros", "value_codes",
                                "value_scales", "value_zeros", "recent_key_bf16",
                                "recent_value_bf16"), 0)
        for prefix, blocks in (("key", self.key_blocks), ("value", self.value_blocks)):
            output[f"{prefix}_codes"] = sum(block.codes.numel() for block in blocks)
            output[f"{prefix}_scales"] = sum(block.scales.numel() * 2 for block in blocks)
            output[f"{prefix}_zeros"] = sum(block.zeros.numel() * 2 for block in blocks)
        output["recent_key_bf16"] = self.recent_k.numel() * self.recent_k.element_size() \
            if self.recent_k is not None else 0
        output["recent_value_bf16"] = self.recent_v.numel() * self.recent_v.element_size() \
            if self.recent_v is not None else 0
        return output

    def num_bytes(self) -> int:
        return sum(self.bytes_breakdown().values())
