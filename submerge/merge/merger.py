"""T5 跨请求合并器（实验说明书 Sec. 3 T5）。

两级判定：嵌入粗筛（BGE + faiss，τ_e）→ 特征空间主夹角精判（式 6，阈值 τ）。
合并存储（式 8）：共享特征基 Q_s + 主请求全量压缩缓存 + 成员系数修正 δC + 稀疏残差 Δ。
诚实性约束（说明书 T5）：成员请求的 K 必须经完整 prefill 得到，不声明 prefill 计算节省；
合并收益仅以逻辑字节记账；GPU KV 读取与端到端解码收益未验证。
"""
from __future__ import annotations

import torch

from ..compress.quantize import maybe_dequantize, maybe_quantize, stored_bytes


def principal_angle_similarity(Va: torch.Tensor, Vb: torch.Tensor) -> float:
    """式 (6)：s(Va, Vb) = ||Va^T Vb||_F^2 / r = (1/r) Σ cos²θ_i。

    Va, Vb: [d, r] 列正交基（Key 截断 SVD 的右奇异基）。只需一次矩阵乘 +
    Frobenius 范数，无需显式 SVD。
    """
    assert Va.shape == Vb.shape and Va.dim() == 2
    r = Va.shape[1]
    if Va.device != Vb.device:  # offload 后基可能在 CPU，统一对齐
        Vb = Vb.to(Va.device)
    M = Va.float().T @ Vb.float()
    return (M.pow(2).sum() / r).item()


def layered_weighted_score(per_layer_s: dict[int, float],
                           layer_order: list[int] | None = None) -> float:
    """跨层聚合：s̄ = Σ w_l s^(l) / Σ w_l，w_l = L - 序号（浅层权大，L=8）。"""
    layers = layer_order if layer_order is not None else sorted(per_layer_s)
    L = len(layers)
    num = den = 0.0
    for i, l in enumerate(layers):
        w = float(L - i)
        num += w * per_layer_s[l]
        den += w
    return num / den


# ============================================================ 合并存储（式 8） ----

SINK_TOKENS = 4
RECENT_WINDOW = 64


class CompressedReq:
    """一个请求的压缩态快照（8 个全注意力层的压缩机状态引用）。"""

    def __init__(self, req_id: str, text: str, compressors: dict[int, "object"]):
        self.req_id = req_id
        self.text = text
        self.compressors = compressors  # {layer_idx: SVDCompressor}
        self.embedding: torch.Tensor | None = None

    @property
    def n_tokens(self) -> int:
        return next(iter(self.compressors.values())).n_tokens

    def key_bases(self) -> dict[int, torch.Tensor]:
        return {l: c.key_basis for l, c in self.compressors.items()}


def pair_principal_angle_score(req_a: CompressedReq, req_b: CompressedReq,
                               layer_order: list[int]) -> tuple[float, dict[int, float]]:
    """逐层逐头主夹角相似度（式 6）+ 浅层加权聚合（返回 s̄ 与逐层明细）。

    实现口径：层内对 4 个 KV 头取平均；两请求秩不同则取前 r=min(r_a, r_b) 列
    （基按重要性降序排列，截前列即截主方向）。
    """
    per_layer: dict[int, float] = {}
    for l in layer_order:
        Va, Vb = req_a.compressors[l].key_basis, req_b.compressors[l].key_basis
        r = min(Va.shape[-1], Vb.shape[-1])
        scores = [principal_angle_similarity(Va[h, :, :r], Vb[h, :, :r])
                  for h in range(Va.shape[0])]
        per_layer[l] = sum(scores) / len(scores)
    return layered_weighted_score(per_layer, layer_order), per_layer


def merge_member(pc, mc, eta: float, delta_rank_ratio: float | None = None,
                 residual_mode: str = "both",
                 breakdown: dict | None = None,
                 basis_transition: bool = True,
                 master_row_indices: list[int] | None = None) -> int:
    """residual_mode: "both"（默认）/ "sink"（仅 sink+窗口）/ "highdev"（仅高偏差）——A4 消融用。"""
    """把成员请求 mc（单层压缩机）并入主请求 pc 的共享基：δC 低秩 + Δ 稀疏残差。

    直接在 mc 上就地基替换（key_basis → Q_s，Z_K → 共享基系数重构 + 加性残差），
    返回该成员本层的逻辑存储字节数。pc 的状态不被修改。
    新到成员增量调用本函数即可，无需重建整组（避免对已合并成员二次合并）。

    breakdown（可选，T11 cohort 记账/dump 用；不传则行为与接口完全不变）：
    传入 dict 时填充分量明细——deltaC_factors（δC 二次 SVD 因子字节，FP32）、
    residual_delta（稀疏 Key 校正行字节）、residual_index（共享 int32 行号）、
    tail_bytes（超出主请求长度的尾部 Z_K 字节）、value_latent（成员 Z^V 存储字节）、
    private_value_basis（逐请求 Value 基；全局基为 0）、delta_rank_rc（δC 目标秩）、
    residual_rows / residual_row_idx（残差行数/行索引）、
    dev（逐 token 残差范数 [H, T_i]，本次 η 下 δC 截断后的在线口径）、
    C_shared（共享基坐标系数 [H, T_i, rK] BF16；basis_transition=False 时即 Z_K 本身）。

    basis_transition 默认 True：先以 Z^K (V_i^T Q_s) 把成员独立重构系数换到
    共享基坐标，再算 δC。False 仅用于复现旧 E3 无坐标变换路径；子空间相同仍可能
    存在符号或正交旋转，不能把这种旧路径与当前 Algorithm 1 混为一谈。

    η 分别决定校正目标秩与残差目标行数，不是两者的联合字节预算。sink 和近期窗口
    在 both 模式下为保护行；其余位置按所有头的最大偏差及位置序确定性补足。
    residual_delta 是选中行的 Key 校正张量字节，residual_index 是跨头共享的
    int32 行号字节。逐请求 Value 基由 private_value_basis 单独计费；全局校准
    Value 基不在成员上重复计费。运行时 residual_k 仍为带零行的稠密张量，返回值
    仅表示可序列化逻辑字节，不表示运行时分配量。
    """
    if residual_mode not in {"sink", "highdev", "both"}:
        raise ValueError(f"unknown residual_mode: {residual_mode}")
    ratio = delta_rank_ratio if delta_rank_ratio is not None else eta
    tgt_dev = mc.key_basis.device
    Q_s = pc.key_basis.to(tgt_dev)                  # [H, d, rK] 共享特征基（主请求基）
    C1 = maybe_dequantize(pc.Z_K).to(tgt_dev).float()  # [H, T1, rK]（主请求可能已 offload 到 CPU）
    Z_K = maybe_dequantize(mc.Z_K)                  # T13：量化态先 dequantize 再走原逻辑
    H, T_i, r = Z_K.shape
    T1 = C1.shape[1]
    T_align = min(T1, T_i)
    if basis_transition:
        # 完全相同基底时 R 恒为单位阵，直接复用系数，避免 BF16→FP32 矩阵乘引入噪声。
        if torch.equal(mc.key_basis, Q_s):
            Z_shared = Z_K.float()
        else:
            # C^(i) = Z^K (V_i^T Q_s)：成员系数换到共享基坐标（rev4 Algorithm 2 口径）
            R = torch.bmm(mc.key_basis.float().transpose(1, 2), Q_s.float())  # [H, r, r]
            Z_shared = torch.bmm(Z_K.float(), R)
    else:
        Z_shared = Z_K.float()
    if master_row_indices is None:
        delta = Z_shared[:, :T_align] - C1[:, :T_align]
        tail = Z_shared[:, T_align:].to(Z_K.dtype)
        unmatched = set()
    else:
        if len(master_row_indices) != T_i:
            raise ValueError("master row mapping must cover every member token")
        if any(index < -1 or index >= T1 for index in master_row_indices):
            raise ValueError("master row mapping is out of range")
        matched = [index >= 0 for index in master_row_indices]
        unmatched = {index for index, present in enumerate(matched) if not present}
        reference = torch.zeros_like(Z_shared)
        for member_index, master_index in enumerate(master_row_indices):
            if master_index >= 0:
                reference[:, member_index] = C1[:, master_index]
        delta = Z_shared - reference
        if unmatched:
            zero = torch.tensor(sorted(unmatched), device=Z_shared.device)
            delta[:, zero] = 0
        tail = Z_shared[:, :0].to(Z_K.dtype)
    r_delta = max(1, int(round(ratio * r)))
    z_k_recon = torch.zeros_like(Z_shared)
    delta_bytes = 0
    delta_payload = []
    for h in range(H):
        U, S, Vh = torch.linalg.svd(delta[h], full_matrices=False)
        rd = min(r_delta, U.shape[1])
        delta_rec = (U[:, :rd] * S[:rd]) @ Vh[:rd]
        if master_row_indices is None:
            z_k_recon[h, :T_align] = C1[h, :T_align] + delta_rec
        else:
            z_k_recon[h] = reference[h] + delta_rec
        delta_payload.append(((U[:, :rd] * S[:rd]).contiguous(), Vh[:rd].contiguous()))
        delta_bytes += (U[:, :rd].numel() + Vh[:rd].numel()) * 4
    if master_row_indices is None:
        z_k_recon[:, T_align:] = tail
    # K_full 是成员独立 SVD 重构；残差存选中行的校正量，而非原始 Key/Value 行。
    K_full = Z_K.float() @ mc.key_basis.float().transpose(1, 2)
    K_shared = z_k_recon @ Q_s.float().transpose(1, 2)
    dev = (K_full - K_shared).norm(dim=-1)                        # [H, T_i]
    idx_base = set(range(min(SINK_TOKENS, T_i)))
    idx_base.update(range(max(0, T_i - RECENT_WINDOW), T_i))
    mandatory = set(idx_base) if residual_mode in {"sink", "both"} else set()
    if master_row_indices is not None:
        mandatory |= unmatched
    target = max(int(round(eta * T_i)), 1)
    if residual_mode == "sink":
        idx = sorted(mandatory)
    else:
        target = max(target, len(mandatory))
        candidates = sorted(set(range(T_i)) - mandatory)
        pooled_dev = dev.max(dim=0).values
        ranked = sorted(candidates, key=lambda i: (-float(pooled_dev[i]), i))
        idx = sorted(mandatory | set(ranked[:target - len(mandatory)]))
    res_k = torch.zeros(H, T_i, mc.head_dim, device=tgt_dev)
    res_k[:, idx] = (K_full - K_shared)[:, idx]
    mc.key_basis = Q_s
    mc.Z_K = maybe_quantize(z_k_recon.to(Z_K.dtype), mc.quant_bits,
                            min(128, z_k_recon.shape[-1]))
    mc.residual_k = res_k.to(Z_K.dtype)
    mc.residual_v = torch.zeros(H, T_i, mc.head_dim, device=tgt_dev).to(Z_K.dtype)
    mc.merged_correction = {"factors": delta_payload, "tail": tail,
                            "residual_row_idx": idx, "master_tokens": T1,
                            "master_row_indices": master_row_indices}
    res_bytes = len(idx) * mc.head_dim * 2 * H
    index_bytes = len(idx) * 4 + (T_i * 4 if master_row_indices is not None else 0)
    # T13：量化开启时 Z^V 按量化口径记账；尾块按 bits/8 折算（逐组 scale/zero 开销忽略）
    tail_bytes = tail.numel() * (2 if mc.quant_bits is None else mc.quant_bits // 8)
    value_bytes = stored_bytes(mc.Z_V)
    private_value_basis_bytes = (mc.value_basis_used.numel() * mc.value_basis_used.element_size()
                                 if mc.value_basis is None else 0)
    if breakdown is not None:
        breakdown.update({
            "deltaC_factors": delta_bytes,
            "residual_delta": res_bytes,
            "residual_index": index_bytes,
            "tail_bytes": tail_bytes,
            "value_latent": value_bytes,
            "private_value_basis": private_value_basis_bytes,
            "runtime_residual_bytes": (mc.residual_k.numel() * mc.residual_k.element_size()
                                       + mc.residual_v.numel() * mc.residual_v.element_size()),
            "serialized_residual_bytes": res_bytes + index_bytes,
            "delta_rank_rc": r_delta,
            "residual_rows": len(idx),
            "residual_row_idx": idx,
            "dev": dev,
            "C_shared": Z_shared.to(Z_K.dtype),  # 共享基坐标系数（kv_dump 口径）
        })
    return (delta_bytes + res_bytes + index_bytes + tail_bytes + value_bytes
            + private_value_basis_bytes)


class GroupStorage:
    """式 (8) 合并组存储（一次性成组版本，供单元测试/离线分析）。

    在线增量路径请用 merge_member()。成员解码用重构：
    K̃_i = C_i Q_s^T + Δ_K（加性修正），与原压缩路径同一 reconstruct 接口。
    注意：成员的 Z^V 不参与合并；逐请求 Value 基由 merge_member 单独计费，
    全局校准基不重复计费。
    """

    def __init__(self, primary: CompressedReq, members: list[CompressedReq],
                 layer_order: list[int], eta: float = 0.15,
                 delta_rank_ratio: float | None = None):
        self.primary = primary
        self.members = members
        self.eta = eta
        self.delta_rank_ratio = delta_rank_ratio if delta_rank_ratio is not None else eta
        self.layer_order = layer_order
        self.group_bytes = 0
        self._build()

    def _build(self) -> None:
        total = 0
        for l in self.layer_order:
            pc = self.primary.compressors[l]
            total += pc.num_bytes()                  # 主请求全量压缩缓存（含基）
            for m in self.members:
                total += merge_member(pc, m.compressors[l], self.eta,
                                      self.delta_rank_ratio, basis_transition=True)
        self.group_bytes = total

    def equiv_bytes_per_token(self) -> float:
        total_tokens = self.primary.n_tokens + sum(m.n_tokens for m in self.members)
        return self.group_bytes / max(total_tokens, 1)


# ============================================================ τ 校准 ----

def calibrate_tau(scores: list[float], labels: list[int],
                  max_false_merge_rate: float = 0.01) -> dict:
    """在带标注对（label=1 相似 / 0 不相似）上扫描 τ，使误并率 <= 目标，取最大压缩收益点。

    收益单调于 -τ（τ 越低合并越多），故取满足误并率约束的最小 τ（tie-aware：
    合并集为 {s >= τ}）。无可行 τ 时返回 tau > 1（全不合并，退化为独立压缩）。
    返回 {"tau": ..., "false_merge_rate": ..., "miss_rate": ...}。
    """
    assert len(scores) == len(labels) and len(scores) > 0
    pairs = list(zip(scores, labels))
    n_neg = max(sum(1 for _, y in pairs if y == 0), 1)
    n_pos = max(sum(1 for _, y in pairs if y == 1), 1)
    best = None
    for tau in sorted({s for s, _ in pairs}, reverse=True):
        merged = [y for s, y in pairs if s >= tau]
        fmr = sum(1 for y in merged if y == 0) / n_neg
        miss = 1 - sum(1 for y in merged if y == 1) / n_pos
        if fmr <= max_false_merge_rate:
            best = {"tau": tau, "false_merge_rate": fmr, "miss_rate": miss}  # 继续找更小 τ
    if best is None:
        best = {"tau": 1.0 + 1e-6, "false_merge_rate": 0.0, "miss_rate": 1.0}
    return best
