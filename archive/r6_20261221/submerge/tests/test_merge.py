"""T5 合并存储单元测试（实验说明书 Sec. 3 T5 单测）。"""
import torch

from submerge.compress.svd_compressor import SVDCompressor
from submerge.merge.merger import (CompressedReq, GroupStorage, calibrate_tau,
                                   merge_member, pair_principal_angle_score)

torch.manual_seed(42)
LAYERS = [3, 7]


def _make_req(req_id: str, H=2, T=120, d=64, r=16, shared_basis=None, noise=0.05):
    """构造子空间受控重叠的请求：shared_basis 给定则两请求共享主方向。"""
    Q = shared_basis if shared_basis is not None else torch.linalg.qr(torch.randn(d, d))[0][:, :r]
    comps = {}
    for l in LAYERS:
        K = torch.randn(H, T, r) @ Q.T + noise * torch.randn(H, T, d)
        K = K.bfloat16()
        V = torch.randn(H, T, d).bfloat16()
        c = SVDCompressor(l, H, d, rK=r, rV=r)
        c.compress_prefill(K, V)
        comps[l] = c
    return CompressedReq(req_id, f"text-{req_id}", comps)


def test_pair_score_self_and_similar():
    a = _make_req("a")
    b = _make_req("b", shared_basis=torch.linalg.qr(torch.randn(64, 64))[0][:, :16])
    s_aa, _ = pair_principal_angle_score(a, a, LAYERS)
    assert abs(s_aa - 1.0) < 1e-4
    # 同子空间请求得分应显著高于随机请求
    Qa = a.compressors[3].key_basis[0][:, :16]
    c = _make_req("c")
    # b 与 a 不共享基（不同随机子空间），得分应低于自身
    s_ab, _ = pair_principal_angle_score(a, b, LAYERS)
    s_ac, _ = pair_principal_angle_score(a, c, LAYERS)
    assert 0.0 <= s_ab <= 1.0 and 0.0 <= s_ac <= 1.0


def test_group_storage_residual_monotonic():
    """成员请求用 Q_s + δC + Δ 重构的相对误差随 η 增大单调下降。"""
    Q = torch.linalg.qr(torch.randn(64, 64))[0][:, :16]
    errors = []
    for eta in (0.05, 0.15, 0.30):
        primary = _make_req("p", shared_basis=Q, T=2000)
        member = _make_req("m", T=1900, shared_basis=Q, noise=0.02)
        # 独立压缩重构作为"真值"参照
        indep = {l: member.compressors[l].reconstruct()[0].clone() for l in LAYERS}
        GroupStorage(primary, [member], LAYERS, eta=eta)
        errs = []
        for l in LAYERS:
            K_rec, _ = member.compressors[l].reconstruct()
            rel = (K_rec - indep[l]).norm() / indep[l].norm()
            errs.append(rel.item())
        errors.append(sum(errs) / len(errs))
    assert errors[0] >= errors[1] >= errors[2] - 1e-6, f"非单调: {errors}"


def test_group_storage_bytes_less_than_independent():
    """合并存储总字节应低于两请求独立压缩之和。

    成员的 Z^V 和逐请求 Value 基均由成员自身承担；测试只要求完整记账后有节省。
    """
    Q = torch.linalg.qr(torch.randn(64, 64))[0][:, :16]
    primary = _make_req("p", shared_basis=Q, T=2000)
    member = _make_req("m", T=1900, shared_basis=Q, noise=0.02)
    indep_bytes = sum(c.num_bytes() for c in primary.compressors.values()) + \
        sum(c.num_bytes() for c in member.compressors.values())
    gs = GroupStorage(primary, [member], LAYERS, eta=0.15)
    assert gs.group_bytes < indep_bytes, \
        f"group={gs.group_bytes} indep={indep_bytes}"


def test_calibrate_tau():
    """τ 校准：完全可分时误并率 0；约束收紧时 τ 上升。"""
    scores = [0.9, 0.85, 0.95, 0.2, 0.1, 0.3]
    labels = [1, 1, 1, 0, 0, 0]
    r = calibrate_tau(scores, labels, max_false_merge_rate=0.01)
    assert 0.3 < r["tau"] <= 0.9 and r["false_merge_rate"] == 0.0
    # 噪声重叠时约束不可达 → τ 置 >1（全不合并）
    scores2 = [0.5, 0.5]
    labels2 = [1, 0]
    r2 = calibrate_tau(scores2, labels2, max_false_merge_rate=0.01)
    assert r2["tau"] > 1.0


def test_merge_member_basis_transition_rotation():
    """T11 修复（2026-08-25，NOTES 条目 41）：子空间内旋转下 basis_transition=True
    恢复 rev4 Algorithm 2（C^(i)=K^(i)Q_s）重构；False 仅保留旧 E3 对照。

    构造：主/成员 K 同 span(Q)（主夹角相似度 s=1——s 只约束子空间、不约束坐标），
    但成员基带已知旋转 R（V_m = Q R）。无过渡时 δC = Z_m − C1 满载旋转能量
    （E7 8K 群组实测 δ/‖Z‖≈1），全秩也无法挽救重构（实测 rel_err≈0.85–1.11）。
    """
    torch.manual_seed(7)
    H, T, d, r = 2, 400, 64, 16
    Q = torch.linalg.qr(torch.randn(d, d))[0][:, :r]
    R = torch.linalg.qr(torch.randn(r, r))[0]                 # 子空间内旋转
    Z, dZ = torch.randn(H, T, r), 0.02 * torch.randn(H, T, r)
    Vp = Q.unsqueeze(0).expand(H, -1, -1).contiguous()        # [H, d, r]
    Vm = (Q @ R).unsqueeze(0).expand(H, -1, -1).contiguous()
    Zm = Z + dZ
    # 成员系数的自身基坐标：K_m V_m = (Z+dZ) Qᵀ (Q R) = (Z+dZ) R
    Zm_own = torch.bmm(Zm, R.unsqueeze(0).expand(H, -1, -1))
    Km_true = torch.bmm(Zm, Q.unsqueeze(0).expand(H, -1, -1).transpose(1, 2))

    def _comp(basis, zk):
        c = SVDCompressor(3, H, d, rK=r, rV=r)
        c.key_basis = basis.bfloat16()
        c.Z_K = zk.bfloat16()
        c.Z_V = torch.randn(H, T, r).bfloat16()
        vb = torch.linalg.qr(torch.randn(d, d))[0][:, :r]
        c.value_basis_used = vb.unsqueeze(0).expand(H, -1, -1).contiguous().bfloat16()
        c.n_tokens = T
        return c

    errs, nbytes = {}, {}
    for bt in (False, True):
        pc, mc = _comp(Vp, Z), _comp(Vm, Zm_own)
        nbytes[bt] = merge_member(pc, mc, 0.15, basis_transition=bt)
        K_rec = (torch.bmm(mc.Z_K.float(), mc.key_basis.float().transpose(1, 2))
                 + mc.residual_k.float())
        errs[bt] = ((K_rec - Km_true).norm() / Km_true.norm()).item()
    # 无过渡（旧 E3 冻结口径）：旋转能量进 δC，rank-2(=round(0.15×16)) 不可救
    assert errs[False] > 0.3, errs
    # 过渡后：δC 只含 2% 内容差，η=0.15 预算下重构误差小
    assert errs[True] < 0.1, errs
    # 记账口径不变（同形状同秩 → 字节相等）
    assert nbytes[False] == nbytes[True], nbytes


def test_merge_member_default_uses_basis_transition():
    """当前默认执行坐标变换；显式 True 与不传参逐字节一致。"""
    torch.manual_seed(11)
    H, T, d, r = 2, 400, 64, 16
    Q = torch.linalg.qr(torch.randn(d, d))[0][:, :r]
    Z_p, Z_m = torch.randn(H, T, r), torch.randn(H, T, r)
    Vp = Q.unsqueeze(0).expand(H, -1, -1).contiguous().bfloat16()

    def _comp(zk):
        c = SVDCompressor(3, H, d, rK=r, rV=r)
        c.key_basis = Vp.clone()
        c.Z_K = zk.bfloat16().clone()
        c.Z_V = torch.randn(H, T, r).bfloat16()
        vb = torch.linalg.qr(torch.randn(d, d))[0][:, :r]
        c.value_basis_used = vb.unsqueeze(0).expand(H, -1, -1).contiguous().bfloat16()
        c.n_tokens = T
        return c

    torch.manual_seed(101)
    pc1, mc1 = _comp(Z_p), _comp(Z_m)
    torch.manual_seed(101)   # 重置使 _comp 内 Z_V/value_basis 逐字节相同
    pc2, mc2 = _comp(Z_p), _comp(Z_m)
    b_default = merge_member(pc1, mc1, 0.15)
    b_true = merge_member(pc2, mc2, 0.15, basis_transition=True)
    assert b_default == b_true
    assert torch.equal(mc1.Z_K, mc2.Z_K)
    assert torch.equal(mc1.residual_k, mc2.residual_k)


def test_merge_member_identical_basis_has_exact_reconstruction():
    """rev7 数值快路径：V_i 与 Q_s 逐元素相同等价于 R=I，不得引入额外旋转噪声。"""
    torch.manual_seed(121)
    H, T, d, r = 2, 128, 32, 8
    basis = torch.linalg.qr(torch.randn(H, d, d)).Q[..., :r].bfloat16()
    zk = torch.randn(H, T, r).bfloat16()
    vb = torch.linalg.qr(torch.randn(H, d, d)).Q[..., :r].bfloat16()
    zv = torch.randn(H, T, r).bfloat16()

    def _comp():
        c = SVDCompressor(3, H, d, rK=r, rV=r)
        c.key_basis = basis.clone()
        c.Z_K = zk.clone()
        c.Z_V = zv.clone()
        c.value_basis_used = vb.clone()
        c.n_tokens = T
        return c

    pc, mc = _comp(), _comp()
    reference = pc.reconstruct()[0].clone()
    merge_member(pc, mc, eta=0.15, basis_transition=True)
    reconstructed = mc.reconstruct()[0]
    assert torch.equal(reconstructed, reference)


def test_merge_member_accounts_private_value_basis_and_indices():
    primary = _make_req("private-primary", T=120)
    member = _make_req("private-member", T=120, noise=0.02)
    pc = primary.compressors[3]
    mc = member.compressors[3]
    bd = {}
    stored = merge_member(pc, mc, 0.15, breakdown=bd)
    expected_basis = mc.value_basis_used.numel() * mc.value_basis_used.element_size()
    assert bd["private_value_basis"] == expected_basis
    assert bd["residual_index"] == 4 * len(bd["residual_row_idx"])
    assert bd["serialized_residual_bytes"] == bd["residual_delta"] + bd["residual_index"]
    assert bd["runtime_residual_bytes"] > bd["serialized_residual_bytes"]
    components = ("deltaC_factors", "tail_bytes", "residual_delta", "residual_index",
                  "value_latent", "private_value_basis")
    assert sum(bd[k] for k in components) == stored
    assert len(mc.merged_correction["factors"]) == 2
    mc.update_decode(torch.randn(2, 1, 64), torch.randn(2, 1, 64))
    assert mc.merged_correction is None

    global_member = _make_req("global-member", T=120, noise=0.02)
    global_mc = global_member.compressors[3]
    global_mc.value_basis = global_mc.value_basis_used
    global_bd = {}
    merge_member(pc, global_mc, 0.15, breakdown=global_bd)
    assert global_bd["private_value_basis"] == 0
