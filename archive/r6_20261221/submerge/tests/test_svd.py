"""T2 单元测试（实验说明书 Sec. 3 T2）。"""
import torch

from submerge.compress.svd_compressor import (
    SVDCompressor, energy_rank, full_svd_basis, greedy_rank_allocation,
    right_singular_basis,
)

torch.manual_seed(42)


def test_reconstruction_error_equals_tail_energy():
    """小矩阵正确性：||K - K̃||_F^2 与截尾能量 sum_{i>r} σ_i^2 相对差 < 1e-5。"""
    K = torch.randn(100, 64, dtype=torch.float64)
    r = 20
    basis, evals = right_singular_basis(K, r)
    K_rec = (K @ basis) @ basis.T
    err = (K - K_rec).pow(2).sum().item()
    tail = evals[r:].sum().item()
    assert abs(err - tail) / max(tail, 1e-12) < 1e-5, f"err={err}, tail={tail}"


def test_second_moment_matches_full_svd():
    """二阶矩特征分解路径与全量 SVD 路径的谱一致（E0 要求两路径对照）。"""
    K = torch.randn(200, 64, dtype=torch.float64)
    basis_sm, evals = right_singular_basis(K, 10)
    basis_sv, S = full_svd_basis(K, 10)
    assert torch.allclose(evals[:20], S[:20] ** 2, atol=1e-8, rtol=1e-6)
    # 基向量可能差符号，比较子空间投影
    P1, P2 = basis_sm @ basis_sm.T, basis_sv @ basis_sv.T
    assert torch.allclose(P1, P2, atol=1e-8)


def test_energy_rank_known_spectrum():
    """能量选秩：构造谱已知的对角矩阵。"""
    sq = torch.tensor([90.0, 5.0, 4.0, 1.0])  # 累计 90/95/99/100
    assert energy_rank(sq, eps=0.9) == 1
    assert energy_rank(sq, eps=0.95) == 2
    assert energy_rank(sq, eps=0.99) == 3
    assert energy_rank(sq, eps=1.0) == 4


def test_greedy_allocation_shallow_conservative():
    """逐层分配：相同尾部能量形状下浅层秩 >= 深层秩。"""
    tail = torch.linspace(100, 1, 129)  # e_l[r] 线性下降
    tail_energy = {l: tail.clone() for l in range(8)}
    ranks = greedy_rank_allocation(tail_energy, budget=8 * 40, min_rank=8)
    rs = [ranks[l] for l in range(8)]
    assert all(rs[i] >= rs[i + 1] for i in range(7)), f"秩分配非单调: {rs}"
    assert sum(rs) <= 8 * 40


def test_gqa_independent_heads():
    """GQA 兼容：4 个 KV 头各自得到独立基。"""
    H, T, d = 4, 128, 256
    K = torch.randn(H, T, d, dtype=torch.bfloat16)
    V = torch.randn(H, T, d, dtype=torch.bfloat16)
    comp = SVDCompressor(layer_idx=3, num_kv_heads=H, head_dim=d, rK=32, rV=48)
    comp.compress_prefill(K, V)
    assert comp.key_basis.shape == (H, d, 32)
    assert comp.Z_K.shape == (H, T, 32)
    assert comp.Z_V.shape == (H, T, 48)
    # 各头基不同（随机数据几乎必然）
    assert not torch.allclose(comp.key_basis[0], comp.key_basis[1])
    # 解码追加与重构形状
    comp.update_decode(torch.randn(H, 1, d, dtype=torch.bfloat16),
                       torch.randn(H, 1, d, dtype=torch.bfloat16))
    K_rec, V_rec = comp.reconstruct()
    assert K_rec.shape == (H, T + 1, d) and V_rec.shape == (H, T + 1, d)
    assert comp.n_tokens == T + 1


def test_low_rank_reconstruction_quality():
    """低秩数据应被低秩基近无损重构（sanity）。"""
    torch.manual_seed(0)
    A = torch.randn(500, 10, dtype=torch.float32)
    B = torch.randn(10, 64, dtype=torch.float32)
    K = A @ B  # 秩 10
    basis, _ = right_singular_basis(K, 10)
    K_rec = (K @ basis) @ basis.T
    rel = (K - K_rec).norm() / K.norm()
    assert rel < 1e-4, f"rel err {rel}"


def test_num_bytes_accounting():
    """记账：潜表示 + Key 基（逐请求 Value 基时含 Value 基）。"""
    H, T, d, rK, rV = 4, 100, 256, 32, 48
    comp = SVDCompressor(3, H, d, rK, rV)
    comp.compress_prefill(torch.randn(H, T, d, dtype=torch.bfloat16),
                          torch.randn(H, T, d, dtype=torch.bfloat16))
    expect = (H * T * rK + H * T * rV + H * d * rK + H * d * rV) * 2  # BF16
    assert comp.num_bytes() == expect
