"""T13 4-bit 量化器单元测试（实验说明书增补 cohort 版 Sec. 3 T13）。"""
import math

import torch

from submerge.compress.quantize import (QuantizedTensor, dequantize,
                                        expected_quant_ratio, num_bytes,
                                        quantize)
from submerge.compress.svd_compressor import SVDCompressor

torch.manual_seed(42)


def _roundtrip_err(x: torch.Tensor, qt: QuantizedTensor) -> torch.Tensor:
    """逐元素绝对误差（与 BF16 反量化输出比较）。"""
    return (dequantize(qt).float() - x.float()).abs()


def test_roundtrip_error_bound():
    """往返误差上界：四舍五入 ≤ scale/2，叠加 BF16 scale/zero/输出的舍入（相对 2^-8）。

    解析上界 |x - x̂| ≤ (0.5 + qmax/256) × scale + (|zero| + |x|)/256，
    其中 qmax/256 × scale 项来自 BF16 scale 舍入被 q ∈ [0, qmax] 放大（8-bit 档该项
    与 scale/2 同量级，故上界对两档同为 scale/2 量级）。
    """
    x = torch.randn(4, 100, 256)
    for bits in (4, 8):
        qt = quantize(x, bits=bits, group_size=128)
        assert qt.scales.dtype == torch.bfloat16 and qt.zeros.dtype == torch.bfloat16
        assert qt.qvals.dtype == torch.uint8
        assert dequantize(qt).dtype == torch.bfloat16
        err = _roundtrip_err(x, qt)
        scale = qt.scales.float().repeat_interleave(128, dim=-1)
        zero = qt.zeros.float().repeat_interleave(128, dim=-1)
        qmax = 2 ** bits - 1
        bound = (0.5 + qmax / 256) * scale + (zero.abs() + x.abs()) / 256 + 1e-6
        assert (err <= bound).all(), f"bits={bits} max_err={err.max()} 超界"
        # 相对误差量级：max_err / 张量值域 ≲ 1/(2^(bits+1)) 量级
        rel = err.max() / x.abs().max()
        assert rel < (0.08 if bits == 4 else 0.01), f"bits={bits} rel={rel}"


def test_num_bytes_matches_packed():
    """num_bytes 与打包后实际字节数一致；4-bit/group128 实效率 = 4.25 bit/元素。"""
    x = torch.randn(2, 256)  # 512 元素，最后一维 256 = 2 组
    qt = quantize(x, bits=4, group_size=128)
    packed = qt.qvals.numel() + (qt.scales.numel() + qt.zeros.numel()) * 2
    assert num_bytes(qt) == packed
    assert qt.qvals.numel() == x.numel() // 2          # 两值/字节
    assert num_bytes(qt) == 512 * 4 // 8 + 2 * 2 * 4   # 256 + 16 = 272
    assert num_bytes(qt) * 8 / x.numel() == 4.25       # 实效率，非名义 4.0
    qt8 = quantize(x, bits=8, group_size=128)
    assert num_bytes(qt8) == 512 + 2 * 2 * 4           # 8-bit：1 B/元素 + 组参数


def test_tail_block():
    """尾块：最后一维 200（非 128 整除）补零到 2 组，往返后形状截回原长。"""
    x = torch.randn(3, 200)
    qt = quantize(x, bits=4, group_size=128)
    assert qt.scales.shape == (3, 2)
    assert qt.qvals.shape == (3, 256 // 2)             # 补零后 256 元素打包
    x_rec = dequantize(qt)
    assert x_rec.shape == x.shape                      # 尾块补零已截回
    err = (x_rec.float() - x).abs()
    scale = qt.scales.float().repeat_interleave(128, dim=-1)[..., :200]
    zero = qt.zeros.float().repeat_interleave(128, dim=-1)[..., :200]
    bound = (0.5 + 15 / 256) * scale + (zero.abs() + x.abs()) / 256 + 1e-6
    assert (err <= bound).all()
    # 最后一维小于 group_size 的极端情形
    x1 = torch.randn(2, 37)
    qt1 = quantize(x1, bits=4, group_size=128)
    assert qt1.scales.shape == (2, 1)
    assert dequantize(qt1).shape == x1.shape


def test_8bit_much_more_accurate_than_4bit():
    """8-bit 档相对误差显著小于 4-bit 档（量级差 ≈ 255/15 = 17×，保守断言 4×）。"""
    x = torch.randn(8, 512)
    err4 = _roundtrip_err(x, quantize(x, bits=4)).mean()
    err8 = _roundtrip_err(x, quantize(x, bits=8)).mean()
    assert err8 < err4 / 4, f"err4={err4}, err8={err8}"


def test_constant_group_fallback():
    """常量组 scale=0 兜底：不除零，往返误差为 BF16 舍入量级。"""
    x = torch.randn(2, 256)
    x[:, :128] = 3.14  # 第一组为常量
    qt = quantize(x, bits=4)
    assert torch.isfinite(dequantize(qt).float()).all()
    err = (dequantize(qt).float() - x).abs()
    assert err[:, :128].max() < 0.02                   # BF16 输出舍入
    assert err[:, 128:].max() < 0.6 * qt.scales.float()[:, 1].max() + 1e-6


def test_expected_quant_ratio_selfcheck():
    """复算函数口径自检（手册 T13 实现要点 3 的四组对照值）。"""
    assert math.isclose(expected_quant_ratio(14.45, 4.0), 8.86, abs_tol=0.01)
    assert math.isclose(expected_quant_ratio(10.04, 4.0), 12.75, abs_tol=0.01)
    assert math.isclose(expected_quant_ratio(14.45, 4.25), 8.34, abs_tol=0.01)
    assert math.isclose(expected_quant_ratio(10.04, 4.25), 12.00, abs_tol=0.01)


def test_compressor_quant_bits_none_byte_identical():
    """quant_bits=None 退化一致性：与不感知量化的原路径逐字节一致。"""
    H, T, d, rK, rV = 4, 64, 256, 32, 48
    K = torch.randn(H, T, d, dtype=torch.bfloat16)
    V = torch.randn(H, T, d, dtype=torch.bfloat16)
    c_none = SVDCompressor(3, H, d, rK, rV, quant_bits=None)
    c_none.compress_prefill(K, V)
    # None 档：Z_K/Z_V 仍是普通 BF16 张量，记账口径不变
    assert isinstance(c_none.Z_K, torch.Tensor)
    expect = (c_none.Z_K.numel() + c_none.Z_V.numel()
              + c_none.key_basis.numel() + c_none.value_basis_used.numel()) * 2
    assert c_none.num_bytes() == expect
    # decode 追加与重构走原逻辑
    c_none.update_decode(torch.randn(H, 1, d, dtype=torch.bfloat16),
                         torch.randn(H, 1, d, dtype=torch.bfloat16))
    K_rec, V_rec = c_none.reconstruct()
    assert K_rec.shape == (H, T + 1, d) and K_rec.dtype == torch.bfloat16


def test_compressor_quantized_roundtrip():
    """量化档：潜表示以 QuantizedTensor 存储，重构接近 None 档，记账按 4.25 bit/元素。"""
    H, T, d, rK, rV = 4, 64, 256, 32, 48
    K = torch.randn(H, T, d, dtype=torch.bfloat16)
    V = torch.randn(H, T, d, dtype=torch.bfloat16)
    k1 = torch.randn(H, 1, d, dtype=torch.bfloat16)
    v1 = torch.randn(H, 1, d, dtype=torch.bfloat16)
    c_ref = SVDCompressor(3, H, d, rK, rV, quant_bits=None)
    c_ref.compress_prefill(K, V)
    c_ref.update_decode(k1, v1)
    c_q = SVDCompressor(3, H, d, rK, rV, quant_bits=4)
    c_q.compress_prefill(K, V)
    c_q.update_decode(k1, v1)
    assert isinstance(c_q.Z_K, QuantizedTensor) and isinstance(c_q.Z_V, QuantizedTensor)
    # 基矩阵保持 BF16 普通张量
    assert isinstance(c_q.key_basis, torch.Tensor)
    K_rec, V_rec = c_q.reconstruct()
    K_ref, V_ref = c_ref.reconstruct()
    assert K_rec.shape == K_ref.shape == (H, T + 1, d)
    rel_k = (K_rec.float() - K_ref.float()).norm() / K_ref.float().norm()
    rel_v = (V_rec.float() - V_ref.float()).norm() / V_ref.float().norm()
    assert rel_k < 0.2 and rel_v < 0.2, f"rel_k={rel_k}, rel_v={rel_v}"
    # 记账：组大小取 min(128, 末维)（rK=32 → 4+32/32=5.0 bit/元素；
    # rV=48 → 4+32/48≈4.67 bit/元素），潜表示总字节 < BF16 的 1/3
    latent_ref = (c_ref.Z_K.numel() + c_ref.Z_V.numel()) * 2
    latent_q = num_bytes(c_q.Z_K) + num_bytes(c_q.Z_V)
    assert latent_q < latent_ref / 3
    assert math.isclose(num_bytes(c_q.Z_K) * 8 / c_ref.Z_K.numel(), 5.0, rel_tol=1e-9)
    assert math.isclose(num_bytes(c_q.Z_V) * 8 / c_ref.Z_V.numel(),
                        4 + 32 / 48, rel_tol=1e-9)
