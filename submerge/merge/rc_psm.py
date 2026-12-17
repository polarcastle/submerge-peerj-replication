"""rev7 RC-PSM：写入前逐层风险认证、双门限校准与部分层合并。"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

from .merger import merge_member, principal_angle_similarity


@dataclass(frozen=True)
class RCPSMConfig:
    tau_s: float
    tau_rho: float
    eps: float = 1e-12
    orthogonality_tolerance: float = 0.05

    def __post_init__(self):
        if not (0.0 <= self.tau_s <= 1.0 + 1e-6):
            raise ValueError("tau_s must be in [0, 1]")
        if not (math.isfinite(self.tau_rho) and self.tau_rho >= 0.0):
            raise ValueError("tau_rho must be finite and non-negative")


@dataclass
class LayerEvidence:
    layer_idx: int
    rank: int
    similarity: float
    projection_residual: float
    spectral_gap: float | None
    per_head_similarity: list[float]
    per_head_residual: list[float]
    per_head_spectral_gap: list[float | None]
    orthogonality_error: float

    def to_dict(self) -> dict:
        return asdict(self)


def _as_batched(K: torch.Tensor, Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if K.dim() == 2:
        K = K.unsqueeze(0)
    if Q.dim() == 2:
        Q = Q.unsqueeze(0)
    if K.dim() != 3 or Q.dim() != 3:
        raise ValueError("K and Q must be [T,d]/[d,r] or [H,T,d]/[H,d,r]")
    if K.shape[0] != Q.shape[0] or K.shape[2] != Q.shape[1]:
        raise ValueError(f"incompatible shapes: K={tuple(K.shape)}, Q={tuple(Q.shape)}")
    return K, Q


def projection_residual(K: torch.Tensor, Q: torch.Tensor, eps: float = 1e-12,
                        orthogonality_tolerance: float = 0.05,
                        ) -> tuple[float, list[float], float]:
    """返回全局及逐头归一化投影残差；FP32 计算，不材料化 T×d 残差。"""
    K, Q = _as_batched(K, Q)
    Kf = K.float()
    Qf = Q.to(K.device).float()
    gram = Qf.transpose(1, 2) @ Qf
    eye = torch.eye(Qf.shape[-1], device=Qf.device).unsqueeze(0)
    ortho = (gram - eye).norm(dim=(1, 2)) / max(Qf.shape[-1], 1)
    max_ortho = float(ortho.max().item())
    if not math.isfinite(max_ortho) or max_ortho > orthogonality_tolerance:
        raise ValueError(f"shared basis is not numerically orthonormal: {max_ortho}")
    coeff = Kf @ Qf
    k_sq = Kf.square().sum(dim=(1, 2))
    projected_sq = coeff.square().sum(dim=(1, 2))
    residual_sq = (k_sq - projected_sq).clamp_min(0.0)
    per_head = (residual_sq.sqrt() / (k_sq.sqrt() + eps)).cpu().tolist()
    global_rho = math.sqrt(max(float(residual_sq.sum().item()), 0.0)) / (
        math.sqrt(max(float(k_sq.sum().item()), 0.0)) + eps)
    return float(global_rho), [float(x) for x in per_head], max_ortho


def projection_residual_from_moment(moment: torch.Tensor, Q: torch.Tensor, eps: float = 1e-12,
                                    orthogonality_tolerance: float = 0.05,
                                    ) -> tuple[float, list[float], float]:
    """由 M=KᵀK 计算同一残差，用于按请求缓存后的多共享基评估。"""
    if moment.dim() == 2:
        moment = moment.unsqueeze(0)
    if Q.dim() == 2:
        Q = Q.unsqueeze(0)
    if moment.dim() != 3 or Q.dim() != 3 or moment.shape[-1] != moment.shape[-2] \
            or moment.shape[0] != Q.shape[0] or moment.shape[-1] != Q.shape[1]:
        raise ValueError(f"incompatible shapes: moment={tuple(moment.shape)}, Q={tuple(Q.shape)}")
    M = moment.to(Q.device).float()
    Qf = Q.float()
    gram = Qf.transpose(1, 2) @ Qf
    eye = torch.eye(Qf.shape[-1], device=Qf.device).unsqueeze(0)
    ortho = (gram - eye).norm(dim=(1, 2)) / max(Qf.shape[-1], 1)
    max_ortho = float(ortho.max().item())
    if not math.isfinite(max_ortho) or max_ortho > orthogonality_tolerance:
        raise ValueError(f"shared basis is not numerically orthonormal: {max_ortho}")
    k_sq = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    projected = Qf.transpose(1, 2) @ M @ Qf
    projected_sq = projected.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    residual_sq = (k_sq - projected_sq).clamp_min(0.0)
    per_head = (residual_sq.sqrt() / (k_sq.sqrt() + eps)).cpu().tolist()
    global_rho = math.sqrt(max(float(residual_sq.sum().item()), 0.0)) / (
        math.sqrt(max(float(k_sq.sum().item()), 0.0)) + eps)
    return float(global_rho), [float(x) for x in per_head], max_ortho


def normalized_spectral_gap(singular_values: torch.Tensor, rank: int,
                            eps: float = 1e-12) -> list[float | None]:
    """逐头计算 (σ_r²−σ_{r+1}²)/(σ_r²+eps)；秩越界时返回 None。"""
    if singular_values.dim() == 1:
        singular_values = singular_values.unsqueeze(0)
    if singular_values.dim() != 2:
        raise ValueError("singular_values must be [d] or [H,d]")
    values = singular_values.float()
    gaps: list[float | None] = []
    for head in values:
        r = int(rank)
        if r <= 0 or r >= head.numel():
            gaps.append(None)
            continue
        sr2 = float(head[r - 1].square().item())
        sr12 = float(head[r].square().item())
        denominator = sr2 + eps
        gap = (sr2 - sr12) / denominator
        gaps.append(float(gap) if math.isfinite(gap) else None)
    return gaps


def measure_layer_evidence(member, master, layer_idx: int, original_key: torch.Tensor | None,
                           config: RCPSMConfig, *, key_moment: torch.Tensor | None = None,
                           ) -> LayerEvidence:
    """在原始 pre-RoPE Key 或其 KᵀK 上认证 member 对 master 共享基的逐层风险。"""
    if (original_key is None) == (key_moment is None):
        raise ValueError("provide exactly one of original_key and key_moment")
    mc = member.compressors[layer_idx]
    pc = master.compressors[layer_idx]
    Q = pc.key_basis
    if original_key is not None:
        K, Q = _as_batched(original_key, Q)
        if K.shape[0] != mc.num_kv_heads:
            raise ValueError("original_key head count does not match the member compressor")
    Va, Vb = mc.key_basis, pc.key_basis
    rank = min(Va.shape[-1], Vb.shape[-1])
    if rank <= 0:
        raise ValueError("principal bases must have positive rank")
    per_head_s = [principal_angle_similarity(Va[h, :, :rank], Vb[h, :, :rank])
                  for h in range(Va.shape[0])]
    if key_moment is not None:
        rho, per_head_rho, ortho = projection_residual_from_moment(
            key_moment, Q, config.eps, config.orthogonality_tolerance)
    else:
        rho, per_head_rho, ortho = projection_residual(
            K, Q, config.eps, config.orthogonality_tolerance)
    gaps = normalized_spectral_gap(mc.singular_values, rank, config.eps)
    finite_gaps = [x for x in gaps if x is not None]
    return LayerEvidence(
        layer_idx=int(layer_idx), rank=int(rank),
        similarity=float(sum(per_head_s) / len(per_head_s)),
        projection_residual=float(rho),
        spectral_gap=float(sum(finite_gaps) / len(finite_gaps)) if finite_gaps else None,
        per_head_similarity=per_head_s, per_head_residual=per_head_rho,
        per_head_spectral_gap=gaps, orthogonality_error=ortho,
    )


def certify_member(member, master, original_keys: dict[int, torch.Tensor],
                   config: RCPSMConfig, layer_order: list[int] | None = None,
                   ) -> tuple[dict[int, bool], dict[int, LayerEvidence]]:
    """在任何合并写回前计算所有层的证据与安全掩码；非有限值一律拒绝。"""
    layers = layer_order if layer_order is not None else sorted(original_keys)
    if set(layers) != set(original_keys):
        raise ValueError("original_keys must contain exactly the certified layers")
    evidence = {layer: measure_layer_evidence(member, master, layer, original_keys[layer], config)
                for layer in layers}
    mask = {
        layer: bool(math.isfinite(e.similarity) and math.isfinite(e.projection_residual)
                    and e.similarity >= config.tau_s
                    and e.projection_residual <= config.tau_rho)
        for layer, e in evidence.items()
    }
    return mask, evidence


def certify_member_from_moments(member, master, key_moments: dict[int, torch.Tensor],
                                config: RCPSMConfig, layer_order: list[int] | None = None,
                                ) -> tuple[dict[int, bool], dict[int, LayerEvidence]]:
    """按请求缓存 KᵀK 后的认证入口，与原始 Key 入口使用同一掩码规则。"""
    layers = layer_order if layer_order is not None else sorted(key_moments)
    if set(layers) != set(key_moments):
        raise ValueError("key_moments must contain exactly the certified layers")
    evidence = {layer: measure_layer_evidence(member, master, layer, None, config,
                                               key_moment=key_moments[layer])
                for layer in layers}
    mask = {layer: bool(math.isfinite(e.similarity) and math.isfinite(e.projection_residual)
                        and e.similarity >= config.tau_s
                        and e.projection_residual <= config.tau_rho)
            for layer, e in evidence.items()}
    return mask, evidence


def plan_positive_gain_layers(safety_mask: dict[int, bool], independent_bytes: dict[int, int],
                              merged_bytes: dict[int, int], decode_cost_ms: dict[int, float],
                              lambda_bytes_per_ms: float = 0.0) -> dict[int, bool]:
    """只在安全层中选择估计净收益为正者；λ=0 时退化为实际字节收益。"""
    if not (math.isfinite(lambda_bytes_per_ms) and lambda_bytes_per_ms >= 0.0):
        raise ValueError("lambda_bytes_per_ms must be finite and non-negative")
    keys = set(safety_mask)
    if any(set(x) != keys for x in (independent_bytes, merged_bytes, decode_cost_ms)):
        raise ValueError("all planner inputs must cover the same layers")
    planned = {}
    for layer in keys:
        gain = independent_bytes[layer] - merged_bytes[layer]
        net = gain - lambda_bytes_per_ms * decode_cost_ms[layer]
        planned[layer] = bool(safety_mask[layer] and math.isfinite(net) and net > 0.0)
    return planned


def merge_member_partial(primary, member, layer_order: list[int], layer_mask: dict[int, bool],
                         eta: float) -> dict:
    """仅合并掩码为真的层，其余层保留独立 SVD；新路径强制基坐标过渡。"""
    if set(layer_mask) != set(layer_order):
        raise ValueError("layer_mask must cover every layer exactly once")
    per_layer = {}
    for layer in layer_order:
        mc = member.compressors[layer]
        independent = int(mc.num_bytes())
        if layer_mask[layer]:
            stored = int(merge_member(primary.compressors[layer], mc, eta,
                                      basis_transition=True))
            role = "merged"
        else:
            stored = independent
            role = "independent"
        per_layer[layer] = {"role": role, "independent_bytes": independent,
                            "stored_bytes": stored}
    return {"per_layer": per_layer,
            "total_bytes": sum(x["stored_bytes"] for x in per_layer.values()),
            "merged_layers": [x for x in layer_order if layer_mask[x]]}


def calibrate_dual_thresholds(samples: list[dict], max_fmr: float = 0.01,
                              max_mean_quality_loss: float | None = None) -> dict:
    """在独立 calibration 样本上最大化 SafeRecall，并以实际字节收益破除并列。"""
    if not samples:
        raise ValueError("calibration samples must not be empty")
    if not (0.0 <= max_fmr <= 1.0):
        raise ValueError("max_fmr must be in [0,1]")
    required = {"similarity", "projection_residual", "safe"}
    if any(not required.issubset(s) for s in samples):
        raise ValueError(f"each sample requires {sorted(required)}")
    if max_mean_quality_loss is not None and any("quality_loss" not in s for s in samples):
        raise ValueError("quality_loss is required when a quality budget is used")

    import numpy as np

    similarities = np.asarray([float(s["similarity"]) for s in samples])
    residuals = np.asarray([float(s["projection_residual"]) for s in samples])
    if not np.isfinite(similarities).all() or not np.isfinite(residuals).all():
        raise ValueError("calibration features must be finite")
    safe = np.asarray([bool(s["safe"]) for s in samples])
    quality = np.asarray([float(s.get("quality_loss", 0.0)) for s in samples])
    gains = np.asarray([float(s.get("byte_gain", 0.0)) for s in samples])
    has_quality = all("quality_loss" in s for s in samples)
    s_base = np.unique(similarities)
    s_values = np.unique(np.concatenate(([s_base[0] - 1e-9], s_base,
                                         np.nextafter(s_base, np.inf), [s_base[-1] + 1e-9])))
    r_base = np.unique(residuals)
    r_values = np.unique(np.concatenate((np.nextafter(r_base, -np.inf), r_base,
                                         [r_base[-1] + 1e-9])))
    n_safe = int(safe.sum())
    n_unsafe = len(samples) - n_safe
    best = None
    for tau_s in s_values:
        eligible = np.flatnonzero(similarities >= tau_s)
        ordered = eligible[np.argsort(residuals[eligible], kind="stable")]
        sorted_r = residuals[ordered]
        sorted_safe = safe[ordered]
        sorted_quality = quality[ordered]
        sorted_gains = gains[ordered]
        counts = np.searchsorted(sorted_r, r_values, side="right")
        accepted_safe = np.searchsorted(sorted_r[sorted_safe], r_values, side="right")
        accepted_unsafe = counts - accepted_safe
        safe_recalls = accepted_safe / n_safe if n_safe else np.zeros(len(r_values))
        fmrs = accepted_unsafe / n_unsafe if n_unsafe else np.zeros(len(r_values))
        quality_sums = np.concatenate(([0.0], np.cumsum(sorted_quality)))
        quality_losses = np.divide(quality_sums[counts], counts,
                                   out=np.zeros(len(r_values)), where=counts > 0)
        gain_sums = np.concatenate(([0.0], np.cumsum(sorted_gains)))
        byte_gains = gain_sums[counts]
        for j, tau_rho in enumerate(r_values):
            if fmrs[j] > max_fmr:
                continue
            if max_mean_quality_loss is not None and quality_losses[j] > max_mean_quality_loss:
                continue
            quality_loss = float(quality_losses[j]) if has_quality or counts[j] == 0 else None
            key = (float(safe_recalls[j]), float(byte_gains[j]), -float(tau_rho), float(tau_s))
            if best is None or key > best["key"]:
                best = {"key": key, "tau_s": float(tau_s), "tau_rho": float(tau_rho),
                        "fmr": float(fmrs[j]), "safe_recall": float(safe_recalls[j]),
                        "mean_quality_loss": quality_loss,
                        "n_accepted": int(counts[j]), "byte_gain": float(byte_gains[j])}
    if best is None:
        return {"tau_s": 1.0 + 1e-6, "tau_rho": 0.0, "fmr": 0.0,
                "safe_recall": 0.0, "mean_quality_loss": None, "n_accepted": 0,
                "byte_gain": 0.0, "feasible": False}
    best.pop("key")
    best["feasible"] = True
    return best
