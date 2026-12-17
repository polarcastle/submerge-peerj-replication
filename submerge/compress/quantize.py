"""T13 4-bit 量化器（实验说明书增补 cohort 版 Sec. 3 T13）。

对 SVD 潜变量（Z^K、Z^V 与合并态系数 C/δC 因子）做 per-group affine 低比特量化：
  q = round((x - zero) / scale)，zero = min(group)，scale = (max - min) / (2^bits - 1)，
沿最后一维每 group_size 个元素一组，不足补零（尾块在 dequantize 时按原长截回）。
量化码以 uint8 打包存储（4-bit 时两值/字节，低半字节在前）。

记账口径（诚实记账，禁止按名义 4.0 记账）：
  num_bytes = 打包后 qvals 实际字节 + 每组 2×2 B（scale+zero，BF16）
  4-bit、group=128 时实效率 = 4 + 32/128 = 4.25 bit/元素。
与论文 rev4 Sec 4.7 Positioning 段 projection 的对照由 expected_quant_ratio() 复算：
  名义 4-bit（×4）口径：32/(14.45×4.0/16) ≈ 8.86、32/(10.04×4.0/16) ≈ 12.75；
  实效 4.25 bit/元素口径：32/(14.45×4.25/16) ≈ 8.34、32/(10.04×4.25/16) ≈ 12.00。
  禁止把 16/4.25 与名义 ×4 两种口径叠乘。

数值纪律：分组统计与取整在 FP32 下进行，scale/zero 以 BF16 存储，dequantize 返回 BF16。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class QuantizedTensor:
    """per-group affine 量化张量（T13 接口）。

    qvals: uint8 打包存储，shape [..., n_groups × group_size × bits / 8]
           （4-bit 时两值/字节，偶数元素在低半字节）；
    scales / zeros: BF16，shape [..., n_groups]；
    orig_len: 量化前最后一维长度（尾块补零的截回依据）。
    """
    qvals: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    bits: int
    group_size: int
    orig_len: int


def quantize(x: torch.Tensor, bits: int = 4, group_size: int = 128) -> QuantizedTensor:
    """per-group affine 量化（沿最后一维分组，尾块补零）。"""
    assert bits in (4, 8), f"bits 仅支持 4/8，got {bits}"
    assert group_size > 0
    d = x.shape[-1]
    n_groups = math.ceil(d / group_size)
    pad = n_groups * group_size - d
    xf = x.float().reshape(-1, d)
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    xg = xf.view(-1, n_groups, group_size)
    gmin = xg.min(dim=-1).values                          # [N, n_groups]
    gmax = xg.max(dim=-1).values
    qmax = 2 ** bits - 1
    scale = (gmax - gmin) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # 常量组兜底（避免除零）
    q = torch.round((xg - gmin.unsqueeze(-1)) / scale.unsqueeze(-1))
    q = q.clamp_(0, qmax).to(torch.uint8)                 # [N, n_groups, group_size]
    lead = x.shape[:-1]
    scales = scale.reshape(*lead, n_groups).to(torch.bfloat16)
    zeros = gmin.reshape(*lead, n_groups).to(torch.bfloat16)
    q = q.reshape(*lead, n_groups * group_size)
    if bits == 4:  # 两值/字节打包（低半字节在前）；n_groups×group_size 必为偶数
        q = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()
    return QuantizedTensor(q.contiguous(), scales, zeros, bits, group_size, d)


def dequantize(qt: QuantizedTensor) -> torch.Tensor:
    """反量化，返回 BF16，最后一维截回 orig_len（去掉尾块补零）。"""
    q = qt.qvals
    if qt.bits == 4:
        lo, hi = q & 0x0F, q >> 4
        q = torch.stack([lo, hi], dim=-1).flatten(-2)     # 恢复元素序（低半字节在前）
    q = q.float().reshape(-1, qt.scales.shape[-1], qt.group_size)
    x = q * qt.scales.float().reshape(-1, qt.scales.shape[-1], 1) \
        + qt.zeros.float().reshape(-1, qt.zeros.shape[-1], 1)
    x = x.reshape(*qt.scales.shape[:-1], -1)[..., : qt.orig_len]
    return x.to(torch.bfloat16)


def num_bytes(qt: QuantizedTensor) -> int:
    """量化口径记账：打包后 qvals 实际字节 + 每组 2×2 B（scale+zero，BF16）。

    最后一维可被 group_size 整除时等价于 numel × bits/8 + n_groups × 4；
    4-bit/group128 实效率 4.25 bit/元素（=4+32/128），非名义 4.0。
    """
    return qt.qvals.numel() + (qt.scales.numel() + qt.zeros.numel()) * 2


def expected_quant_ratio(c_eff_kib: float, bits_eff: float) -> float:
    """复算函数（防口径混淆）：32 / (c_eff_kib × bits_eff/16)。

    c_eff_kib 为压缩后等效 KiB/token（BF16 潜变量口径），bits_eff 为量化实效
    bit/元素。自检（见 tests/test_quantize.py）：
      (14.45, 4.0) → 8.86；(10.04, 4.0) → 12.75；
      (14.45, 4.25) → 8.34；(10.04, 4.25) → 12.00。
    """
    return 32.0 / (c_eff_kib * bits_eff / 16.0)


# ------------------------------------------------- 存储层衔接辅助（恒等/量化双路） ----

def maybe_quantize(x: torch.Tensor, bits: int | None,
                   group_size: int = 128) -> torch.Tensor | QuantizedTensor:
    """bits=None 时原样返回（逐字节恒等），否则量化。"""
    return x if bits is None else quantize(x, bits=bits, group_size=group_size)


def maybe_dequantize(t: torch.Tensor | QuantizedTensor) -> torch.Tensor:
    """QuantizedTensor 反量化为 BF16；普通张量原样返回。"""
    return dequantize(t) if isinstance(t, QuantizedTensor) else t


def stored_bytes(t: torch.Tensor | QuantizedTensor) -> int:
    """统一记账入口：量化态按 num_bytes 口径，BF16 态按元素字节。"""
    return num_bytes(t) if isinstance(t, QuantizedTensor) else t.numel() * t.element_size()
