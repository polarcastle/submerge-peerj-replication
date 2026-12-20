"""T2 单请求 SVD 压缩器（实验说明书 Sec. 3 T2）。

核心：对 pre-RoPE Key 做能量截断 SVD，缓存潜表示 Z^K = K V_{r_K}；
Value 用全局校准正交基 W^V（T3 产出），缓存 Z^V = V W^V。
解码时在线重构 pre-RoPE K̃ = Z^K V_{r_K}^T，由 cache 层负责施加 RoPE。

数值纪律：SVD/特征分解在 FP32 下进行，潜表示转回 BF16 存储。
"""
from __future__ import annotations

import torch

from .quantize import (QuantizedTensor, dequantize, maybe_dequantize,
                       maybe_quantize, quantize, stored_bytes)


# ---------------------------------------------------------------- 纯函数 ----

def _compute_dtype(K: torch.Tensor) -> torch.dtype:
    """FP64 输入保持 FP64（供高精度单元测试），其余一律 FP32 计算。"""
    return torch.float64 if K.dtype == torch.float64 else torch.float32


def right_singular_basis(K: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """经二阶矩 K^T K 特征分解取右奇异基（T >> d 时比全量 SVD 省）。

    K: [T, d] 任意精度（内部转 FP32；FP64 输入保持 FP64）。返回 (V_r [d, r], 全部特征值降序 [d])。
    K 的右奇异向量即 K^T K 的特征向量；奇异值平方 = 特征值。
    """
    cd = _compute_dtype(K)
    M = K.to(cd).T @ K.to(cd)
    evals, evecs = torch.linalg.eigh(M)  # 升序
    evals = evals.flip(0).clamp_min(0)   # 降序，数值误差兜底
    basis = evecs[:, -r:].flip(-1).contiguous() if r < M.shape[0] else evecs.flip(-1).contiguous()
    return basis, evals


def full_svd_basis(K: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """对照路径：直接 torch.linalg.svd。返回 (V_r [d, r], 全部奇异值 [min(T,d)])。"""
    _, S, Vh = torch.linalg.svd(K.to(_compute_dtype(K)), full_matrices=False)
    return Vh[:r].T.contiguous(), S


def energy_rank(sq_singular_values: torch.Tensor, eps: float = 0.9) -> int:
    """式 (4)：最小 r 使 sum_{i<=r} σ_i^2 / sum σ_i^2 >= eps。输入为奇异值平方（降序）。"""
    total = sq_singular_values.sum()
    if total <= 0:
        return 1
    cum = torch.cumsum(sq_singular_values, 0)
    r = int(torch.searchsorted(cum, eps * total).item()) + 1
    return min(r, sq_singular_values.numel())


def greedy_rank_allocation(
    tail_energy: dict[int, torch.Tensor],
    budget: int,
    min_rank: int = 8,
    weights: dict[int, float] | None = None,
) -> dict[int, int]:
    """式 (5) 逐层秩分配（浅层保守、深层激进），贪心边际收益法。

    tail_energy: {layer: 1D tensor，e_l[r] = 秩取 r 时的截尾能量，r = 0..max_r}
    budget: 总秩预算 B_r；weights: {layer: w_l}，缺省 w_l = L - 序号（由调用方给）。
    返回 {layer: r_l}，满足 sum r_l <= budget（可能略小于，因为 min_rank 起步）。
    """
    layers = sorted(tail_energy)
    if weights is None:
        L = len(layers)
        weights = {l: float(L - i) for i, l in enumerate(layers)}
    ranks = {l: min_rank for l in layers}
    remaining = budget - min_rank * len(layers)
    if remaining < 0:
        raise ValueError(f"budget {budget} 不足以覆盖 min_rank×层数 {min_rank * len(layers)}")

    def marginal(l: int) -> float:
        r = ranks[l]
        e = tail_energy[l]
        if r + 1 >= e.numel():
            return -1.0  # 已达满秩
        return weights[l] * (e[r].item() - e[r + 1].item())

    while remaining > 0:
        gains = {l: marginal(l) for l in layers}
        best = max(gains, key=gains.get)
        if gains[best] <= 0:
            break
        ranks[best] += 1
        remaining -= 1
    return ranks


# ---------------------------------------------------------------- 压缩器 ----

class SVDCompressor:
    """单请求 × 单全注意力层 × 全部 KV 头的压缩状态（说明书 T2 接口）。

    rank_table 逐层给 rK/rV；value_basis 为全局校准基 [H_kv, d, rV]（None 时
    对 Value 做逐请求截断 SVD，用于校准未完成前的冒烟与均匀 SVD 基线）。
    quant_bits ∈ {None, 4, 8}（T13）：开启后缓存中的潜表示 Z^K/Z^V 以
    per-group affine 低比特存储，重构前 dequantize；基矩阵与残差 Δ 保持 BF16。
    latent_store 可选接入显式分页后端，提供 prefill/decode 写入、潜表示重构与实际秩字节记账；
    默认 None 保留原有连续张量路径。
    """

    def __init__(
        self,
        layer_idx: int,
        num_kv_heads: int,
        head_dim: int,
        rK: int,
        rV: int,
        value_basis: torch.Tensor | None = None,
        reestimate_every: int = 0,  # 0 = 不做在线基重估（说明书列为可选优化）
        quant_bits: int | None = None,  # T13：None = 不量化（行为与原状逐字节一致）
        latent_store=None,
    ):
        assert quant_bits in (None, 4, 8), f"quant_bits ∈ {{None, 4, 8}}，got {quant_bits}"
        if latent_store is not None and quant_bits is not None:
            raise NotImplementedError("quantized latent backing is not implemented")
        self.latent_store = latent_store
        self.quant_bits = quant_bits
        # T13：组大小取 min(128, 末维)，避免小秩潜表示尾块补零造成记账虚增
        self._qgs_k = min(128, rK)
        self._qgs_v = min(128, rV)
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rK, self.rV = rK, rV
        self.value_basis = value_basis  # [H, d, rV] 或 None
        self.reestimate_every = reestimate_every

        self.key_basis: torch.Tensor | None = None   # [H, d, rK]
        self.value_basis_used: torch.Tensor | None = None  # [H, d, rV]（校准基或逐请求基）
        # T13：quant_bits 开启时为 QuantizedTensor，否则为 BF16 张量
        self.Z_K: torch.Tensor | QuantizedTensor | None = None  # [H, T, rK]
        self.Z_V: torch.Tensor | QuantizedTensor | None = None  # [H, T, rV]
        self.residual_k: torch.Tensor | None = None  # 预留：合并残差用（T5）
        self.residual_v: torch.Tensor | None = None
        self.merged_correction = None
        self.n_tokens = 0
        self._tokens_since_reestimate = 0
        self.singular_values: torch.Tensor | None = None  # [H, d] 谱（E1/调试用）

    # ---------------- T13 量化辅助 ----------------
    def _quantize_k(self, x: torch.Tensor) -> torch.Tensor | QuantizedTensor:
        return maybe_quantize(x, self.quant_bits, self._qgs_k)

    def _quantize_v(self, x: torch.Tensor) -> torch.Tensor | QuantizedTensor:
        return maybe_quantize(x, self.quant_bits, self._qgs_v)

    # ---------------- prefill ----------------
    def compress_prefill(self, K: torch.Tensor, V: torch.Tensor) -> None:
        """K, V: [H, T, d]，K 必须是 pre-RoPE。"""
        H, T, d = K.shape
        assert H == self.num_kv_heads and d == self.head_dim
        bases, v_bases, zs_k, zs_v, spectra = [], [], [], [], []
        for h in range(H):
            if self.key_basis is not None:
                # 预设共享基（跨请求合并路径）：跳过本请求 SVD，直接投影
                basis = self.key_basis[h].float()
                evals = torch.zeros(d, dtype=basis.dtype, device=basis.device)
            else:
                basis, evals = right_singular_basis(K[h], min(self.rK, d, T))
            bases.append(basis)
            spectra.append(evals)
            zs_k.append((K[h].float() @ basis).to(K.dtype))
            if self.value_basis_used is not None:
                Wv = self.value_basis_used[h].float()     # 预设共享 Value 基
            elif self.value_basis is not None:
                Wv = self.value_basis[h].float()          # 全局校准基
            else:  # 无校准基时逐请求截断 SVD（E0 冒烟 / 均匀 SVD 基线路径）
                Wv, _ = right_singular_basis(V[h], min(self.rV, d, T))
            v_bases.append(Wv)
            zs_v.append((V[h].float() @ Wv).to(V.dtype))
        self.key_basis = torch.stack(bases).to(K.dtype)        # [H, d, rK] 按存储精度落盘
        self.value_basis_used = torch.stack(v_bases).to(V.dtype)  # [H, d, rV]
        if self.latent_store is not None:
            self.latent_store.write_prefill(torch.stack(zs_k), torch.stack(zs_v))
        else:
            self.Z_K = self._quantize_k(torch.stack(zs_k))   # [H, T, rK]
            self.Z_V = self._quantize_v(torch.stack(zs_v))   # [H, T, rV]
        self.singular_values = torch.stack(spectra).sqrt()     # [H, d]
        self.merged_correction = None
        self.n_tokens = T
        self._tokens_since_reestimate = 0

    # ---------------- decode ----------------
    def update_decode(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """追加 1 个新 token 的潜表示（k_new/v_new: [H, 1, d]，k 为 pre-RoPE）。"""
        z_k = (k_new.float() @ self.key_basis.float()).to(k_new.dtype)       # [H, 1, rK]
        z_v = (v_new.float() @ self.value_basis_used.float()).to(v_new.dtype)
        if self.latent_store is not None:
            self.latent_store.append(z_k, z_v)
        elif self.quant_bits is None:
            self.Z_K = torch.cat([self.Z_K, z_k], dim=1)
            self.Z_V = torch.cat([self.Z_V, z_v], dim=1)
        else:
            # T13：量化态无法直接拼接，先 dequantize 拼好再整段重量化（实验接口，从简）
            self.Z_K = quantize(torch.cat([dequantize(self.Z_K), z_k], dim=1),
                                self.quant_bits, self._qgs_k)
            self.Z_V = quantize(torch.cat([dequantize(self.Z_V), z_v], dim=1),
                                self.quant_bits, self._qgs_v)
        if self.residual_k is not None:
            # 合并态成员：新 token 的残差为零行（不在 Δ 预算内）
            H, _, d = self.residual_k.shape
            pad = torch.zeros(H, z_k.shape[1], d, dtype=self.residual_k.dtype,
                              device=self.residual_k.device)
            self.residual_k = torch.cat([self.residual_k, pad], dim=1)
            self.residual_v = torch.cat([self.residual_v, pad], dim=1)
        self.merged_correction = None
        self.n_tokens += 1
        self._tokens_since_reestimate += 1
        if self.reestimate_every and self._tokens_since_reestimate >= self.reestimate_every:
            self._reestimate_basis()

    def _reestimate_basis(self) -> None:
        """可选优化：用重构的 K̃ 重新估计基（不改变已存潜表示的语义，仅记录发生）。"""
        if self.latent_store is not None:
            raise NotImplementedError("basis re-estimation requires a pooled-store transition")
        K_rec, _ = self.reconstruct()
        H = K_rec.shape[0]
        bases = []
        for h in range(H):
            basis, _ = right_singular_basis(K_rec[h], self.rK)
            bases.append(basis)
        new_basis = torch.stack(bases)
        # 把已存潜表示换到新基：Z_K_new = Z_K @ (old_basis^T @ new_basis)
        transition = torch.bmm(self.key_basis.transpose(1, 2).float(), new_basis.float())
        Z_K = maybe_dequantize(self.Z_K)
        self.Z_K = self._quantize_k(torch.bmm(Z_K.float(), transition).to(Z_K.dtype))
        self.key_basis = new_basis
        self.merged_correction = None
        self._tokens_since_reestimate = 0

    # ---------------- 重构 ----------------
    def reconstruct(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 pre-RoPE K̃ [H, T, d] 与 Ṽ [H, T, d]（BF16）。"""
        Z_K = maybe_dequantize(self.Z_K)  # T13：量化态先 dequantize 再走原逻辑
        Z_V = maybe_dequantize(self.Z_V)
        if self.latent_store is not None:
            Z_K, Z_V = self.latent_store.reconstruct()
        K_rec = torch.bmm(Z_K.float(), self.key_basis.transpose(1, 2).float()).to(Z_K.dtype)
        V_rec = torch.bmm(Z_V.float(), self.value_basis_used.transpose(1, 2).float()).to(Z_V.dtype)
        if self.residual_k is not None:
            K_rec = K_rec + self.residual_k
            V_rec = V_rec + self.residual_v
        return K_rec, V_rec

    # ---------------- 记账 ----------------
    def num_bytes(self) -> int:
        """逻辑等效字节数：潜表示 + Key 基（Value 基全局共享，由调用方单独计一次）。

        T13：量化开启时潜表示按量化口径记账（4-bit/group128 = 4.25 bit/元素）。"""
        if self.latent_store is not None:
            n = self.latent_store.logical_bytes()
        else:
            n = stored_bytes(self.Z_K)
            n += stored_bytes(self.Z_V)
        n += self.key_basis.numel() * self.key_basis.element_size()
        if self.value_basis is None:  # 逐请求 Value 基需自存
            n += self.value_basis_used.numel() * self.value_basis_used.element_size()
        if self.residual_k is not None:
            n += self.residual_k.numel() * self.residual_k.element_size()
            n += self.residual_v.numel() * self.residual_v.element_size()
        return n
