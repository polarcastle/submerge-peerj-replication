"""T4 谱分析工具（实验说明书 Sec. 3 T4）。

从 MomentAccumulator 的二阶矩导出 5 组归一化谱：
  k_pre_full  —— pre-RoPE Key 全维 256
  k_post_full —— post-RoPE Key 全维 256（预期满秩化）
  k_pre_nope  —— pre-RoPE Key 的 NoPE 子块（后 192 维）
  k_pre_rope  —— pre-RoPE Key 的 RoPE 子块（前 64 维）
  value       —— Value 全维 256
子块谱 = 二阶矩对应子块的特征值（(XB)^T(XB) = B^T (X^T X) B 的对角块）。
"""
from __future__ import annotations

import torch

from ..compress.calibrate_value import MomentAccumulator
from ..compress.svd_compressor import energy_rank, greedy_rank_allocation

ROTARY_DIM = 64  # partial_rotary_factor=0.25 × head_dim 256


def _eigvals(M: torch.Tensor) -> torch.Tensor:
    """M: [..., d, d] PSD -> 降序特征值 [..., d]（数值截断到非负）。"""
    return torch.linalg.eigvalsh(M).flip(-1).clamp_min(0)


def export_spectra(acc: MomentAccumulator) -> dict:
    """返回 {kind: {layer: {"spectra": [[λ̂_i]×d]×H, "rank_eps90": [int]×H}}}。

    λ̂ 为按层按头归一化（λ_i / Σλ）的特征值 = 归一化奇异值平方谱。
    """
    out: dict[str, dict] = {}
    H, d = acc.H, acc.d
    for l in acc.layers:
        M_kpre, M_kpost, M_v = acc.M["k_pre"][l], acc.M["k_post"][l], acc.M["v"][l]
        kinds = {
            "k_pre_full": M_kpre,
            "k_post_full": M_kpost,
            "k_pre_nope": M_kpre[:, ROTARY_DIM:, ROTARY_DIM:],
            "k_pre_rope": M_kpre[:, :ROTARY_DIM, :ROTARY_DIM],
            "value": M_v,
        }
        for kind, M in kinds.items():
            ev = _eigvals(M)                      # [H, d'] 降序
            norm = ev / ev.sum(-1, keepdim=True).clamp_min(1e-12)
            entry = out.setdefault(kind, {})
            entry[str(l)] = {
                "spectra": norm.cpu().tolist(),
                "rank_eps90": [energy_rank(ev[h]) for h in range(H)],
            }
    out["n_tokens"] = acc.n_tokens
    out["rotary_dim"] = ROTARY_DIM
    return out


def build_rank_tables(acc: MomentAccumulator, configs: dict[str, dict[str, int]],
                      eps: float = 0.9) -> dict[str, dict[int, dict[str, int]]]:
    """由校准谱生成三档配置的逐层秩表（式 4 能量准则 + 式 5 浅层保守分配）。

    实现口径（与说明书的偏差记录）：秩按层分配（层内 4 个 KV 头共享），
    总预算 B_r = 8 × r̄；Key/Value 分别按各自截尾能量分配。
    """
    layers = acc.layers
    L = len(layers)

    def layer_tail_energy(kind: str, r_cap: int) -> dict[int, torch.Tensor]:
        te = {}
        for l in layers:
            ev = _eigvals(acc.M[kind][l]).float()   # [H, d] 降序
            total = ev.sum(-1)                      # [H]
            # e_l[r] = 各头平均的截尾能量，r = 0..r_cap
            tails = []
            for r in range(r_cap + 1):
                tails.append((ev[:, r:].sum(-1) / total).mean())
            te[l] = torch.stack(tails)
        return te

    d = acc.d
    te_k = layer_tail_energy("k_pre", d)
    te_v = layer_tail_energy("v", d)
    weights = {l: float(L - i) for i, l in enumerate(layers)}  # 浅层权大

    tables: dict[str, dict[int, dict[str, int]]] = {}
    for name, cfg in configs.items():
        if cfg is None:
            continue
        rK_bar, rV_bar = cfg["rK"], cfg["rV"]
        ranks_k = greedy_rank_allocation(te_k, budget=L * rK_bar, min_rank=8, weights=weights)
        ranks_v = greedy_rank_allocation(te_v, budget=L * rV_bar, min_rank=8, weights=weights)
        tables[name] = {l: {"rK": ranks_k[l], "rV": ranks_v[l]} for l in layers}
    return tables
