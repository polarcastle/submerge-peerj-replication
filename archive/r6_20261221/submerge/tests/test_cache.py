"""T1/T5 缓存与合并判据单元测试（模型级断言在 E0 冒烟中）。"""
import torch

from submerge.compress.svd_compressor import SVDCompressor
from submerge.cache.submerge_cache import CompressedKVLayer, EvictionKVLayer

torch.manual_seed(42)


def test_compressed_layer_shapes_and_bytes():
    H, T, d, rK, rV = 4, 64, 256, 32, 48
    comp = SVDCompressor(3, H, d, rK, rV)
    layer = CompressedKVLayer(comp)
    K = torch.randn(1, H, T, d, dtype=torch.bfloat16)
    V = torch.randn(1, H, T, d, dtype=torch.bfloat16)
    layer.update(K, V)
    assert layer.get_seq_length() == T
    # decode 追加
    layer.update(torch.randn(1, H, 1, d, dtype=torch.bfloat16),
                 torch.randn(1, H, 1, d, dtype=torch.bfloat16))
    assert layer.get_seq_length() == T + 1
    K_rec, V_rec = layer.reconstruct()
    assert K_rec.shape == (1, H, T + 1, d)
    # 潜表示最后一维等于秩
    assert comp.Z_K.shape[-1] == rK and comp.Z_V.shape[-1] == rV
    assert layer.num_bytes() > 0


def test_eviction_layer_sink_window():
    H, d = 4, 256
    layer = EvictionKVLayer(sink=4, window=16)
    K = torch.randn(1, H, 100, d)
    V = torch.randn(1, H, 100, d)
    layer.update(K, V)
    assert layer.stored_length() == 20          # 4 sink + 16 window
    assert layer.get_seq_length() == 100        # 绝对位置
    # 保留的是前 4 与后 16
    assert torch.equal(layer.keys[0, :, :4], K[0, :, :4])
    assert torch.equal(layer.keys[0, :, 4:], K[0, :, -16:])
    layer.update(torch.randn(1, H, 1, d), torch.randn(1, H, 1, d))
    assert layer.stored_length() == 20
    assert layer.get_seq_length() == 101


def test_principal_angle_similarity_formula():
    """主夹角：构造夹角已知的正交基，验证 s = (1/r) Σ cos²θ_i（式 6）。"""
    from submerge.merge.merger import principal_angle_similarity
    d, r = 64, 8
    # 单平面旋转 θ：Va = I_r；Vb 将第 1 个方向旋出 Va 子空间（转向 e_r），其余不变
    theta = 0.3
    Va = torch.eye(d)[:, :r]
    Vb = Va.clone()
    Vb[:, 0] = 0.0
    Vb[0, 0] = torch.cos(torch.tensor(theta))
    Vb[r, 0] = torch.sin(torch.tensor(theta))  # 旋出 span(Va)，与 e1 夹角 θ
    s = principal_angle_similarity(Va, Vb)
    expect = ((r - 1) + torch.cos(torch.tensor(theta)) ** 2).item() / r
    assert abs(s - expect) < 1e-5, f"s={s}, expect={expect}"
    # 同一基 s=1；正交互补子空间 s=0
    assert abs(principal_angle_similarity(Va, Va) - 1.0) < 1e-6
    Vc = torch.eye(d)[:, r:2 * r]
    assert abs(principal_angle_similarity(Va, Vc)) < 1e-6
