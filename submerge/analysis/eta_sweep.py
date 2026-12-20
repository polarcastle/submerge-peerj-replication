"""T12 η 扫描与误判率统计工具（增补实验说明书 §3-T12）。

三件事：
(i)   resweep_eta：基于 T11 落盘的合并中间产物（kv_dump：Q_s / C^(1) / C^(i) /
      逐 token 残差范数 dev），对 (m, η) 网格离线重算 Algorithm 1 编码与字节记账，
      不重跑 prefill（E8 存储臂）；
(ii)  false_merge_stats：E9 误判率统计——混淆矩阵、false_merge_rate /
      fallback_trigger_rate / miss_rate、Wilson 95% CI、对账断言；
(iii) mismerge_quality_bound：误判对的质量损失上限（合并态 vs 独立压缩态解码，
      harness 可注入，单测用假 harness）。

离线重算与 merge_member 在线口径的逐项对应（手册 §5.2 失败排查：η=0.15 处
在线/离线偏差 >0.05 KiB/token 必须修复——本模块设计目标为逐字节一致）：

- δC 二次编码：**固定秩截断** r_c = max(1, round(η·r))（E3 冻结口径，
  results/NOTES.md #33；接口保留 eps_c 仅为与手册签名兼容，实际秩规则与
  merge_member 一致，非能量截断）。SVD 在 FP32 下逐头进行，奇异值折叠进 UΣ，
  因子字节 = (|UΣ_rc| + |Vh_rc|) × 4，不重复计 S；
- 尾部系数：C^(i) 超出 C^(1) 长度的部分按 BF16 稠密记账（2 B/元素），
  与 T11 记账约定一致归入 deltaC_factors 分量；
- Δ 行选：sink(4) + 最近窗(64) 为保护行，其余按所有头最大偏差和位置序补足；
  n_res = max(round(η·T), |idx_base|, 1)，行字节另计共享 int32 索引；
  行选基于落盘 dev（η=0.15 基准档在线口径范数）按当前 η 重选。注意 dev 本身
  不随 η 重算：kv_dump 只存范数、不存残差向量与成员原基（K_full = Z^K V_r^T
  离线不可得），这是手册 T12 指定的口径（"Δ 行选基于落盘的逐 token 残差范数
  按当前 η 重选"）；
- value_latent：成员各自 Z^V 不参与合并，H × T_i × rV × 2 B/层（rV 由参数给，
  默认 rev4 推荐操作点 128）；
- master 侧分量划分与 CohortHarness._finalize_master 一致：
  shared_basis_amortized = Q_s 字节；master_cache = C^(1) + 主请求 Z^V；
  private_value_basis = 逐请求 Value 基字节；
- 回退成员：独立压缩字节在 master_cache 与 private_value_basis 间对称分列。

组内嵌套截取：主请求固定为 kv_dump meta 的 master_idx——m 全档复用同一
Q_s 与 C^(1)（T12 实现要点硬性要求，否则跨 η/m 的字节差异混入基选择噪声）；
规模 m 的组 = 主请求 + 其余成员按 member_idx 升序取前 m-1 个。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import torch

from ..constants import CONFIGS, HEAD_DIM, KV_BYTES_PER_TOKEN
from ..eval.datasets import _normalize_answer, _qa_f1_single
from ..merge.merger import RECENT_WINDOW, SINK_TOKENS

# rev4 推荐操作点（§0.3）：rK/rV = 96/128，d_h = 256
RHO_K = CONFIGS["B"]["rK"] / (2 * HEAD_DIM)   # 0.1875
RHO_V = CONFIGS["B"]["rV"] / (2 * HEAD_DIM)   # 0.25
RHO = RHO_K + RHO_V                            # 0.4375
C0_KIB = KV_BYTES_PER_TOKEN / 1024             # 32 KiB/token
C_B_KIB = 0.5      # 共享基全负载摊销拟合值（Eq. (11) 解析预测用）
Z95 = 1.96         # Wilson 95% CI 的 z 值

BYTE_COMPONENTS = ("shared_basis_amortized", "master_cache", "deltaC_factors",
                   "residual_delta", "residual_index", "value_latent", "private_value_basis")


# ============================================================ 解析预测（Eq. 11） ----

def merge_share_g(m: int, eta: float) -> float:
    """g(m, η) = (1 + (m-1)η) / m（rev4 Eq. (10)）。"""
    return (1.0 + (m - 1) * eta) / m


def analytic_ceff_kib(m: int, eta: float, beta: float = 1.0,
                      c_b_kib: float = C_B_KIB) -> float:
    """rev4 Eq. (11)：c_eff = c_b + c0[β(ρK·g(m,η)+ρV) + (1-β)ρ]（KiB/token）。

    仅供输出 CSV 的"预测值（供对比）"列（列名须含 analytic/预测，§6.3 硬性规范）。
    """
    g = merge_share_g(m, eta)
    return c_b_kib + C0_KIB * (beta * (RHO_K * g + RHO_V) + (1 - beta) * RHO)


# ============================================================ δC / Δ 离线重算 ----

def select_residual_rows(dev: torch.Tensor, eta: float,
                         sink_tokens: int = SINK_TOKENS,
                         recent_window: int = RECENT_WINDOW) -> list[int]:
    """Δ 残差行选择，与 merge_member（residual_mode="both"）逐行同构。

    dev: [H, T] 逐 token 残差范数（kv_dump 落盘的在线口径，BF16 亦可，内部转 FP32）。
    返回排序后的行索引列表。
    """
    dev = dev.float()
    H, T = dev.shape
    mandatory = set(range(min(sink_tokens, T)))
    mandatory.update(range(max(0, T - recent_window), T))
    target = max(int(round(eta * T)), len(mandatory), 1)
    candidates = sorted(set(range(T)) - mandatory)
    pooled_dev = dev.max(dim=0).values
    ranked = sorted(candidates, key=lambda i: (-float(pooled_dev[i]), i))
    return sorted(mandatory | set(ranked[:target - len(mandatory)]))


def encode_member_offline(C_i: torch.Tensor, C1: torch.Tensor, dev: torch.Tensor,
                          eta: float, head_dim: int, rV: int,
                          private_value_basis: bool = True) -> dict:
    """单个成员 × 单层的 δC/Δ 离线重编码与字节记账（与 merge_member 在线口径一致）。

    C_i: [H, T_i, r] 成员系数的共享基坐标 Z^K·(V_i^T Q_s)（kv_dump member_XX_C.pt；
         basis_transition 修复后即 rev4 Algorithm 2 的 C^(i)=K^(i)Q_s 口径，
         与修复后 merge_member 在线口径一致；修复前的旧 dump 为未过渡坐标，不可混用）；
    C1:  [H, T1, r]  主请求 Z^K（kv_dump master_C.pt）；
    dev: [H, T_i] 落盘逐 token 残差范数（基准档在线口径，见模块 docstring 的口径说明）。
    不修改任何输入张量，纯记账。返回字段与 merge_member(breakdown=...) 对齐，
    另加 tail_bytes 单列与 total_bytes。
    """
    H, T_i, r = C_i.shape
    T_align = min(C1.shape[1], T_i)
    delta = C_i.float()[:, :T_align] - C1.float()[:, :T_align]
    r_delta = max(1, int(round(eta * r)))
    delta_bytes = 0
    for h in range(H):
        U, S, Vh = torch.linalg.svd(delta[h], full_matrices=False)
        rd = min(r_delta, U.shape[1])
        delta_bytes += (U[:, :rd].numel() + Vh[:rd].numel()) * 4
    tail = C_i[:, T_align:]
    tail_bytes = tail.numel() * 2                    # BF16 稠密（E7/E8 不开量化）
    idx = select_residual_rows(dev, eta)
    res_bytes = len(idx) * head_dim * 2 * H
    index_bytes = len(idx) * 4
    value_bytes = H * T_i * rV * 2                   # 成员 Z^V 不参与合并
    private_basis_bytes = H * head_dim * rV * 2 if private_value_basis else 0
    return {
        "deltaC_factors": delta_bytes + tail_bytes,  # T11 口径：tail 归入 deltaC_factors
        "residual_delta": res_bytes,
        "residual_index": index_bytes,
        "value_latent": value_bytes,
        "private_value_basis": private_basis_bytes,
        "delta_rank_rc": r_delta,
        "residual_rows": len(idx),
        "residual_row_idx": idx,
        "tail_bytes": tail_bytes,
        "total_bytes": (delta_bytes + tail_bytes + res_bytes + index_bytes
                        + value_bytes + private_basis_bytes),
    }


def independent_compressed_bytes(n_tokens: int, n_layers: int, n_heads: int,
                                 head_dim: int, rK: int, rV: int) -> int:
    """逐请求 Value 基口径（rev4 推荐操作点）的独立压缩 cache num_bytes（全层合计）。"""
    per_layer = (n_heads * n_tokens * (rK + rV) * 2      # Z^K + Z^V
                 + n_heads * head_dim * (rK + rV) * 2)   # Key 基 + 逐请求 Value 基
    return n_layers * per_layer


# ============================================================ η 扫描主入口 ----

def _load_group_meta_arg(group_meta: str) -> dict:
    """解析 group_meta 参数：JSON 文件路径。

    支持三种内容：(i) {"cohort_ids": [...], "independent": {...}}；
    (ii) 纯 cohort_id 列表 ["c0", ...]；(iii) 单个群组的 kv_dump meta.json。
    返回 {"cohort_ids": list | None, "independent": dict | None}。
    cohort_ids=None 表示取 kv_dump_dir 下全部含 meta.json 的子目录。
    independent（可选）：{"n_requests": int, "n_tokens": int, "bytes": int}，
    用于全负载 c_eff 与 β 口径（缺省时全负载列 = 仅群组口径并在列名注明）。
    """
    obj = json.load(open(group_meta))
    if isinstance(obj, list):
        return {"cohort_ids": [str(x) for x in obj], "independent": None}
    if "cohort_id" in obj and "members" in obj:      # 单组 meta.json
        return {"cohort_ids": [str(obj["cohort_id"])], "independent": None}
    return {"cohort_ids": ([str(x) for x in obj["cohort_ids"]]
                           if obj.get("cohort_ids") else None),
            "independent": obj.get("independent")}


def _load_group_dump(gdir: Path) -> dict:
    """加载一个群组的 kv_dump（meta + Q_s + C^(1) + 各命中成员 C^(i)/dev）。"""
    meta = json.load(open(gdir / "meta.json"))
    qs = torch.load(gdir / "qs.pt", weights_only=False)
    c1 = torch.load(gdir / "master_C.pt", weights_only=False)
    layers = sorted(qs, key=int)
    members = {}
    for mm in meta["members"]:
        idx = int(mm["member_idx"])
        entry = dict(mm)
        if mm["group_role"] == "merged":
            entry["C"] = torch.load(gdir / f"member_{idx:02d}_C.pt",
                                    weights_only=False)
            entry["resid"] = torch.load(gdir / f"member_{idx:02d}_resid.pt",
                                        weights_only=False)
        members[idx] = entry
    return {"meta": meta, "qs": qs, "c1": c1, "layers": layers, "members": members}


def _resweep_group(gdump: dict, m: int, eta_list: list[float], rV: int) -> list[dict]:
    """单群组 × 单 m × 全部 η 的离线重算；返回逐 η 明细行。

    η 无关部分（master 侧分量、回退成员字节）只算一次，跨 η 复用——
    不同 η 的输出仅 δC/Δ 两分量不同（对账硬要求的直接体现）。
    """
    meta, qs, c1, layers = gdump["meta"], gdump["qs"], gdump["c1"], gdump["layers"]
    members = gdump["members"]
    master_idx = int(meta["master_idx"])
    assert master_idx in members, f"master_idx={master_idx} 不在 dump 成员表"
    others = sorted(i for i in members if i != master_idx)
    assert m <= 1 + len(others), \
        f"cohort={meta['cohort_id']} dump 成员数 {1 + len(others)} < m={m}"
    sel = [master_idx] + others[:m - 1]              # 嵌套截取：master 固定复用

    H, d, rK = qs[layers[0]].shape
    n_layers = len(layers)
    # ---- η 无关部分：master（shared_basis_amortized / master_cache）与回退成员 ----
    basis_bytes = sum(int(qs[l].numel()) * 2 for l in layers)
    master_cache = 0
    for l in layers:
        T1 = c1[l].shape[1]
        master_cache += int(c1[l].numel()) * 2       # C^(1) = 主请求 Z^K
        master_cache += H * T1 * rV * 2              # 主请求 Z^V
    master_private_value = len(layers) * H * d * rV * 2
    base = {k: 0 for k in BYTE_COMPONENTS}
    base["shared_basis_amortized"] = basis_bytes
    base["master_cache"] = master_cache
    base["private_value_basis"] = master_private_value
    total_tokens = int(members[master_idx]["n_tokens"])
    n_merged = n_fallback = 0
    merged_sel = []
    for i in sel:
        mm = members[i]
        if i == master_idx:
            continue
        total_tokens += int(mm["n_tokens"])
        if mm["group_role"] == "merged":
            n_merged += 1
            merged_sel.append(mm)
        else:                                        # 回退：全额独立压缩入 master_cache
            n_fallback += 1
            fallback_bytes = independent_compressed_bytes(
                int(mm["n_tokens"]), n_layers, H, d, rK, rV)
            fallback_private_value = n_layers * H * d * rV * 2
            base["master_cache"] += fallback_bytes - fallback_private_value
            base["private_value_basis"] += fallback_private_value

    rows = []
    for eta in eta_list:
        comp = dict(base)
        rc_list, res_rows_total = [], 0
        for mm in merged_sel:
            i = int(mm["member_idx"])
            for l in layers:
                bd = encode_member_offline(mm["C"][l], c1[l],
                                           mm["resid"][l]["dev"], eta, d, rV)
                comp["deltaC_factors"] += bd["deltaC_factors"]
                comp["residual_delta"] += bd["residual_delta"]
                comp["residual_index"] += bd["residual_index"]
                comp["value_latent"] += bd["value_latent"]
                comp["private_value_basis"] += bd["private_value_basis"]
                rc_list.append(bd["delta_rank_rc"])
                res_rows_total += bd["residual_rows"]
        total_bytes = sum(comp.values())
        rows.append({
            "cohort_id": meta["cohort_id"], "m": m, "eta": eta,
            "master_idx": master_idx,
            "n_merged": n_merged, "n_fallback": n_fallback,
            "beta_group": n_merged / m,
            "group_total_bytes": total_bytes,
            "group_total_tokens": total_tokens,
            "ceff_group_kib": total_bytes / max(total_tokens, 1) / 1024,
            **{f"comp_{k}_bytes": comp[k] for k in BYTE_COMPONENTS},
            "deltaC_rank_rc": (sum(rc_list) / len(rc_list)) if rc_list else None,
            "residual_rows_total": res_rows_total,
        })
    return rows


def resweep_eta(kv_dump_dir: str, group_meta: str,
                m_list: list[int], eta_list: list[float],
                eps_c: float = 0.9, out_csv: str | None = None,
                rV: int | None = None, c_b_kib: float = C_B_KIB,
                detail_csv: str | None = None) -> dict:
    """对 (m, η) 网格离线重算合并编码与字节记账（手册 §3-T12，E8 存储臂）。

    kv_dump_dir: T11 dump_kv 落盘根目录（{dump_dir}/{cohort_id}/...）；
    group_meta:  JSON 路径（格式见 _load_group_meta_arg）；
    eps_c:       手册签名保留参数（E3 冻结口径下 δC 为固定秩 round(η·r)，
                 不做能量截断；eps_c 仅记入输出供溯源，NOTES #33）；
    rV:          成员/主请求 Z^V 秩（kv_dump 不含 Z^V，按配置给；
                 缺省取 constants.CONFIGS["B"]["rV"]=128，rev4 操作点）；
    输出：out_csv 为 (m, η) 聚合三维表（E8 主表骨架）；detail_csv 为逐群组明细
    （缺省 = out_csv 同名加 _by_cohort 后缀）。analytic 列 = rev4 Eq. (11)
    预测值（供对比），含 β=1 与实测 β 回填两口径。
    """
    rV = CONFIGS["B"]["rV"] if rV is None else int(rV)
    gm = _load_group_meta_arg(group_meta)
    root = Path(kv_dump_dir)
    cohort_ids = gm["cohort_ids"]
    if cohort_ids is None:
        cohort_ids = sorted(p.name for p in root.iterdir()
                            if p.is_dir() and (p / "meta.json").exists())
    indep = gm["independent"] or {}
    n_indep = int(indep.get("n_requests", 0))
    indep_tokens = int(indep.get("n_tokens", 0))
    indep_bytes = int(indep.get("bytes", 0))

    detail: list[dict] = []
    for cid in cohort_ids:
        gdump = _load_group_dump(root / cid)
        for m in m_list:
            detail.extend(_resweep_group(gdump, int(m), [float(e) for e in eta_list], rV))

    # ---- 聚合：逐 (m, η) 池化（字节加总 / token 加总），另报逐组均值±std ----
    agg: list[dict] = []
    for m in m_list:
        for eta in eta_list:
            rows = [r for r in detail if r["m"] == m and r["eta"] == float(eta)]
            if not rows:
                continue
            tot_b = sum(r["group_total_bytes"] for r in rows)
            tot_t = sum(r["group_total_tokens"] for r in rows)
            merged = sum(r["n_merged"] for r in rows)
            n_members = sum(r["m"] for r in rows)
            beta_cohort = merged / max(n_members, 1)
            beta_full = merged / max(n_members + n_indep, 1)
            ceffs = [r["ceff_group_kib"] for r in rows]
            mean = sum(ceffs) / len(ceffs)
            std = math.sqrt(sum((x - mean) ** 2 for x in ceffs)
                            / max(len(ceffs) - 1, 1)) if len(ceffs) > 1 else 0.0
            ceff_pooled = tot_b / max(tot_t, 1) / 1024
            has_indep = n_indep > 0 and indep_tokens > 0
            ceff_full = ((tot_b + indep_bytes) / (tot_t + indep_tokens) / 1024
                         if has_indep else ceff_pooled)
            beta_meas = beta_full if has_indep else beta_cohort
            comp_bpt = {k: sum(r[f"comp_{k}_bytes"] for r in rows) / max(tot_t, 1) / 1024
                        for k in BYTE_COMPONENTS}
            rcs = [r["deltaC_rank_rc"] for r in rows if r["deltaC_rank_rc"] is not None]
            ana_b1 = analytic_ceff_kib(m, eta, beta=1.0, c_b_kib=c_b_kib)
            ana_bm = analytic_ceff_kib(m, eta, beta=beta_meas, c_b_kib=c_b_kib)
            agg.append({
                "m": m, "eta": float(eta), "eps_c": eps_c,
                "n_cohorts": len(rows),
                "g_analytic": merge_share_g(m, eta),
                "beta_measured_cohort": beta_cohort,
                "beta_measured_full": beta_full if has_indep else None,
                "ceff_group_mean_kib": mean,
                "ceff_group_std_kib": std,
                "ceff_cohort_pooled_kib": ceff_pooled,
                "ceff_full_kib": ceff_full if has_indep else None,
                **{f"comp_{k}_kib_per_token": comp_bpt[k] for k in BYTE_COMPONENTS},
                "deltaC_rank_rc_mean": (sum(rcs) / len(rcs)) if rcs else None,
                "ceff_analytic_beta1_kib": ana_b1,
                "ceff_analytic_beta_measured_kib": ana_bm,
                "ceff_abs_dev_beta_measured_kib": abs(ceff_full - ana_bm),
                "analytic_source": ("预测值（供对比）：rev4 Eq. (11)，"
                                    f"c_b={c_b_kib} KiB；β=1 与实测 β 回填两口径"),
            })

    if out_csv:
        _write_csv(out_csv, agg)
        det_path = detail_csv or str(Path(out_csv).with_suffix("")) + "_by_cohort.csv"
        _write_csv(det_path, detail)
    elif detail_csv:
        _write_csv(detail_csv, detail)
    return {"aggregate": agg, "detail": detail}


def _write_csv(path: str, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("")
        return
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


# ============================================================ E9 误判率统计 ----

def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score 区间（双侧，手册 §3-T12 指定）。n=0 返回 (nan, nan)。"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson 精确区间（参照列；0/96 上界 ≈0.0377，供与 Wilson 并列核对）。"""
    if n == 0:
        return (float("nan"), float("nan"))
    from scipy.stats import beta as beta_dist
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def _load_records(path: str) -> list[dict]:
    """读 JSONL 或 CSV 记录文件。"""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with open(p, newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]
    out = []
    for line in open(p):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _record_id(rec: dict) -> str:
    for key in ("pair_id", "sample_id", "request_id", "id"):
        if rec.get(key) is not None:
            return str(rec[key])
    raise KeyError(f"记录缺少 id 字段（pair_id/sample_id/request_id）：{rec}")


def _norm_label(rec: dict) -> str:
    for key in ("label", "false_merge_label", "similar"):
        v = rec.get(key)
        if v is None:
            continue
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("similar", "sim", "true", "1"):
                return "similar"
            if s in ("dissimilar", "diff", "false", "0"):
                return "dissimilar"
        else:
            return "similar" if bool(v) else "dissimilar"
    raise KeyError(f"标签记录缺少 label/false_merge_label 字段：{rec}")


def _norm_decision(rec: dict) -> str | None:
    """归一化判定结果为 "merged"/"fallback"；非判定记录（master）返回 None。"""
    v = rec.get("decision")
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("merged", "merge", "hit"):
            return "merged"
        if s in ("fallback", "rejected", "reject", "miss"):
            return "fallback"
    if rec.get("merge_hit") is not None:
        return "merged" if rec["merge_hit"] in (True, "true", "True", 1) else "fallback"
    if rec.get("group_role") is not None:
        role = str(rec["group_role"])
        if role == "master":
            return None
        if role in ("merged", "fallback"):
            return role
    raise KeyError(f"判定记录缺少 decision/merge_hit/group_role 字段：{rec}")


def false_merge_stats(decision_log: str, labels: str, out_csv: str | None = None,
                      z: float = Z95) -> dict:
    """E9 误判率统计（手册 §3-T12 / §5.3）。

    decision_log：每对一条记录（id + 判定 merged/fallback + 可选 s_bar/组归属）；
    labels：ground truth 标签（similar/dissimilar，来自负载构造，不经模型推断）。
    输出 false_merge_rate（dissimilar 被并入比例）、fallback_trigger_rate
    （dissimilar 正确回退比例）、miss_rate（similar 被拒比例）、混淆矩阵与
    Wilson 95% CI（另附 Clopper-Pearson 参照列）。
    对账断言：dissimilar 对上 false_merge_rate + fallback_trigger_rate = 1。
    """
    decs = _load_records(decision_log)
    label_map = {_record_id(r): _norm_label(r) for r in _load_records(labels)}
    confusion = {"similar": {"merged": 0, "fallback": 0},
                 "dissimilar": {"merged": 0, "fallback": 0}}
    s_bars_fp: list[float] = []
    n_decisions = 0
    for r in decs:
        decision = _norm_decision(r)
        if decision is None:
            continue                                   # master 非判定对
        rid = _record_id(r)
        if rid not in label_map:
            raise ValueError(f"判定记录 {rid} 无 ground truth 标签（对账要求完整配对）")
        confusion[label_map[rid]][decision] += 1
        n_decisions += 1
        if label_map[rid] == "dissimilar" and decision == "merged" \
                and r.get("s_bar") is not None:
            s_bars_fp.append(float(r["s_bar"]))

    tp = confusion["similar"]["merged"]
    fn = confusion["similar"]["fallback"]
    fp = confusion["dissimilar"]["merged"]
    tn = confusion["dissimilar"]["fallback"]
    n_dis, n_sim = fp + tn, tp + fn

    fmr = fp / n_dis if n_dis else None
    ftr = tn / n_dis if n_dis else None
    miss = fn / n_sim if n_sim else None
    if n_dis:
        assert abs((fmr or 0.0) + (ftr or 0.0) - 1.0) < 1e-9, \
            f"对账失败：false_merge_rate({fmr}) + fallback_trigger_rate({ftr}) != 1"

    def _ci(k: int, n: int) -> dict:
        wl, wh = wilson_ci(k, n, z)
        cl, ch = clopper_pearson_ci(k, n)
        return {"k": k, "n": n, "ci95_wilson": [wl, wh], "ci95_clopper_pearson": [cl, ch]}

    metrics = {
        "false_merge_rate": {"estimate": fmr, **_ci(fp, n_dis)},
        "fallback_trigger_rate": {"estimate": ftr, **_ci(tn, n_dis)},
        "miss_rate": {"estimate": miss, **_ci(fn, n_sim)},
    }
    result = {
        "n_pairs": n_decisions, "n_similar": n_sim, "n_dissimilar": n_dis,
        "confusion_matrix": confusion,
        "false_merge_rate": fmr, "fallback_trigger_rate": ftr, "miss_rate": miss,
        "metrics": metrics,
        "false_merge_s_bars": s_bars_fp,               # §5.3：误判对逐个 s̄ 列出
    }
    if out_csv:
        rows = []
        for name, mt in metrics.items():
            rows.append({
                "section": "metric", "metric": name, "estimate": mt["estimate"],
                "k": mt["k"], "n": mt["n"],
                "ci95_wilson_low": mt["ci95_wilson"][0],
                "ci95_wilson_high": mt["ci95_wilson"][1],
                "ci95_clopper_pearson_low": mt["ci95_clopper_pearson"][0],
                "ci95_clopper_pearson_high": mt["ci95_clopper_pearson"][1],
            })
        for truth, cols in confusion.items():
            for decision, cnt in cols.items():
                rows.append({"section": "confusion", "metric": f"{truth}/{decision}",
                             "estimate": cnt, "k": "", "n": "",
                             "ci95_wilson_low": "", "ci95_wilson_high": "",
                             "ci95_clopper_pearson_low": "",
                             "ci95_clopper_pearson_high": ""})
        _write_csv(out_csv, rows)
    return result


# ============================================================ 误判质量损失上限 ----

def token_f1(prediction: str, reference: str) -> float:
    """LongBench 官方 qa_f1 口径（复用 eval/datasets.py）；两侧皆空定义为 1.0。"""
    if not _normalize_answer(prediction) and not _normalize_answer(reference):
        return 1.0
    return _qa_f1_single(prediction, reference)


def mismerge_quality_bound(mismerged_pairs: list, harness, out_csv: str | None = None,
                           max_new_tokens: int | None = None) -> dict:
    """误判合并的质量损失上限（手册 §3-T12 / §5.3 测量项 4）。

    mismerged_pairs：元素为 dict——{"pair_id": str, "members": [member, ...],
    "forced": bool（缺省 False）, "s_bar": float（可选）}；member 为 dict，
    至少含 "request_id"，可含 "gold_answers": list[str]。
    harness：可注入解码后端，协议为
        harness.decode_member(member, state) -> str
    state ∈ {"merged", "independent"}，分别返回该成员在合并态 / 独立压缩态下
    的贪婪解码文本（真实路径由 E9 脚本用 CohortHarness 实现；单测用假 harness）。
    max_new_tokens：可选透传（harness 支持 decode_member(member, state,
    max_new_tokens=...) 时生效）。

    输出：逐成员 token-F1（vs gold，取多 gold 最大值）差 = F1_indep − F1_merged
    （正值 = 合并致损）与双臂互比 token-F1；真实误判（forced=false）与强制合成
    检查（forced=true）分列，各报最坏值/均值。
    """
    rows: list[dict] = []
    for pair in mismerged_pairs:
        forced = bool(pair.get("forced", False))
        for member in pair["members"]:
            kwargs = ({"max_new_tokens": max_new_tokens}
                      if max_new_tokens is not None else {})
            try:
                out_m = harness.decode_member(member, "merged", **kwargs)
                out_i = harness.decode_member(member, "independent", **kwargs)
            except TypeError:
                out_m = harness.decode_member(member, "merged")
                out_i = harness.decode_member(member, "independent")
            golds = list(member.get("gold_answers") or [])
            f1_m = max((token_f1(out_m, g) for g in golds), default=None)
            f1_i = max((token_f1(out_i, g) for g in golds), default=None)
            rows.append({
                "pair_id": str(pair.get("pair_id")),
                "request_id": str(member.get("request_id")),
                "forced": forced,
                "s_bar": pair.get("s_bar"),
                "token_f1_merged": f1_m,
                "token_f1_independent": f1_i,
                "token_f1_drop": (f1_i - f1_m) if f1_m is not None else None,
                "arm_token_f1": token_f1(out_m, out_i),
            })

    def _summarize(sub: list[dict]) -> dict:
        drops = [r["token_f1_drop"] for r in sub if r["token_f1_drop"] is not None]
        arms = [r["arm_token_f1"] for r in sub]
        return {
            "n_members": len(sub),
            "worst_token_f1_drop": max(drops) if drops else None,
            "mean_token_f1_drop": (sum(drops) / len(drops)) if drops else None,
            "min_arm_token_f1": min(arms) if arms else None,
            "mean_arm_token_f1": (sum(arms) / len(arms)) if arms else None,
        }

    real = _summarize([r for r in rows if not r["forced"]])
    forced = _summarize([r for r in rows if r["forced"]])
    result = {"real": real, "forced": forced, "rows": rows,
              # §6.2 汇总字段 mismerge_quality_worst：真实误判优先，无真实误判时
              # 取强制合成检查（"最坏情况"的直接测量）
              "mismerge_quality_worst": (real["worst_token_f1_drop"]
                                         if real["worst_token_f1_drop"] is not None
                                         else forced["worst_token_f1_drop"])}
    if out_csv:
        _write_csv(out_csv, rows)
    return result
