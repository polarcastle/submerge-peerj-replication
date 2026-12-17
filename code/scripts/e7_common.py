"""E7 四个驱动脚本的公共工具（增补手册 §5.1 / §6）。

内容：
  - 环境变量与自检（check_supplement --verify 等价调用）；
  - cohort 负载加载与按 cohort_id 重组（组内按 member_idx 排序）；
  - rev4 Eq. (11) 解析模型与预测值表（§6.3 标注规范：预测值列名/表注
    必须含"预测值（供对比）"并注明来源式）；内置复算断言防止手册誊抄错误；
  - 逐成员 prefill 日志的离线分档聚合（嵌套截取：规模 m 组 = 组锚 + 前 m-1
    个非组锚成员——T11 组锚为满编组内谱能量最大者，不一定是成员 0，离线分档
    必须把组锚计入组内以保证共享基摊销记账完整；此口径在此显式记录）；
  - token-F1（与 scripts/e3_merge.py 同口径，Counter 空白分词）。
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WORKLOAD_PATH = "data/cohort/workload.jsonl"
MAIN_LOG_NAME = "e7_main_log.jsonl"

# ---------------------------------------------------------------- 解析模型 ----
# rev4 Eq. (11)：c_eff = c_b + c0·[β(ρK·g(m,η) + ρV) + (1-β)ρ]，g = (1+(m-1)η)/m
C0_KIB = 32.0          # c0 = 32 KiB/token（rev4 Sec 4.2，c0=32768 B）
CB_KIB = 0.5           # 共享基全负载摊销拟合值 c_b ≈ 0.5 KiB
RHO_K = 0.1875         # ρK = rK_bar/(2 d_h) = 96/512
RHO_V = 0.25           # ρV = 128/512
RHO = 0.4375           # ρ = ρK + ρV
ETA_DEFAULT = 0.15
M_TIERS = [2, 4, 8, 16, 32]

# 预测值（供对比）：rev4 Eq. (11)，β=1, η=0.15, c_b≈0.5 —— 仅供对比，非实测
CEFF_PRED_BETA1 = {2: 11.95, 4: 10.68, 8: 10.04, 16: 9.72, 32: 9.56}
G_ANALYTIC = {2: 0.575, 4: 0.363, 8: 0.256, 16: 0.203, 32: 0.177}
# 预测值（供对比）：rev4 Table 5，6.5 GiB KV 预算 / 8K 序列
CONCURRENCY_PRED = {1: 57, 2: 70, 4: 78, 8: 83, 16: 86, 32: 87}
CEFF_COMPRESS_ONLY_PRED = 14.50   # 预测值（供对比，Eq. (11) β=0 仅压缩）

# §6.3 列名标注（含"预测值（供对比）"与来源式）
CEFF_BETA1_COL = "ceff_beta1_预测值（供对比，Eq.(11)，β=1）_KiB"
CEFF_REFIT_COL = "ceff_实测β回填解析（Eq.(11)）_KiB"
CONC_PRED_COL = "concurrency_预测值（供对比，Table 5）"


def g_m(m: int, eta: float = ETA_DEFAULT) -> float:
    return (1.0 + (m - 1) * eta) / m


def ceff_analytic(m: int, beta: float = 1.0, eta: float = ETA_DEFAULT,
                  cb: float = CB_KIB) -> float:
    """Eq. (11) 解析 c_eff（KiB/token）。beta=实测合并命中率回填。"""
    return cb + C0_KIB * (beta * (RHO_K * g_m(m, eta) + RHO_V) + (1 - beta) * RHO)


def assert_prediction_consistency() -> None:
    """复算校验：硬编码预测列必须与 Eq. (11) 公式一致（防手册誊抄错误）。"""
    for m, v in G_ANALYTIC.items():
        assert abs(g_m(m) - v) <= 1e-3, f"g({m}) 复算 {g_m(m):.4f} != 手册 {v}"
    for m, v in CEFF_PRED_BETA1.items():
        c = ceff_analytic(m, 1.0)
        assert abs(c - v) <= 0.01, f"c_eff({m},β=1) 复算 {c:.3f} != 手册 {v}"
    assert abs(ceff_analytic(1, 0.0) - CEFF_COMPRESS_ONLY_PRED) <= 0.06, \
        f"仅压缩复算 {ceff_analytic(1, 0.0):.3f} != 手册 {CEFF_COMPRESS_ONLY_PRED}"


# ---------------------------------------------------------------- 环境/自检 ----

def setup_env() -> None:
    os.environ.setdefault("HF_HOME", str((REPO_ROOT / "data/hf_cache").resolve()))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def run_supplement_checks() -> None:
    """每个 E7 脚本启动序列：check_supplement --verify 等价断言 + 预测列复算。"""
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "check_supplement.py"),
                        "--verify"], capture_output=True, text=True)
    if r.stdout.strip():
        print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise SystemExit("check_supplement --verify 失败，中止")
    assert_prediction_consistency()
    print("[e7] supplement checks + Eq.(11) 预测列复算 OK", flush=True)


# ---------------------------------------------------------------- 负载 ----

def load_workload(path: str = WORKLOAD_PATH):
    """加载 workload.jsonl 并按 cohort_id 重组（组内按 member_idx 排序）。

    返回 (cohorts, independents)：cohorts 为按 cohort_id 排序的嵌套列表
    （规模 m 的组 = 成员 0..m-1，但离线分档见 tier_members 的组锚口径）；
    independents 为 role="independent" 请求列表。
    """
    reqs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    cohorts: dict[str, list] = {}
    indeps: list = []
    for r in reqs:
        if r.get("role") == "independent" or not r.get("cohort_id"):
            indeps.append(r)
        else:
            cohorts.setdefault(r["cohort_id"], []).append(r)
    out = [sorted(v, key=lambda x: x["member_idx"])
           for _, v in sorted(cohorts.items())]
    return out, indeps


# ---------------------------------------------------------------- 日志聚合 ----

def read_prefill_records(log_path: str | Path) -> list[dict]:
    """读逐成员 JSONL 日志中 phase="prefill" 的记录（同名后者覆盖兜底）。"""
    p = Path(log_path)
    recs: dict[tuple, dict] = {}
    if not p.exists():
        return []
    for line in open(p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if r.get("phase", "prefill") != "prefill":
            continue
        key = (r.get("cohort_id"), r.get("group_size_m"), r.get("member_idx"),
               r.get("eta"), r.get("sample_id"))
        recs[key] = r
    return list(recs.values())


def tier_members(cohort_recs: dict[int, dict], m: int):
    """规模 m 离线分档：组锚 + 按 member_idx 的前 m-1 个非组锚成员。

    T11 组锚 = 满编组内谱能量最大者（不必为成员 0）；组锚记录携带
    shared_basis_amortized（共享基 Q_s 摊销），分档必须把它计入组内，
   否则五分量记账缺失共享基。返回 (members, master_rec) 或 None（成员不足）。
    """
    master = next((r for r in cohort_recs.values() if r["group_role"] == "master"), None)
    if master is None:
        return None
    non_master = sorted((r for r in cohort_recs.values() if r["group_role"] != "master"),
                        key=lambda r: r["member_idx"])
    if len(non_master) < m - 1:
        return None
    return [master] + non_master[: m - 1], master


FIVE_COMPONENTS = ("shared_basis_amortized", "master_cache", "deltaC_factors",
                   "residual_delta", "value_latent")


def aggregate_tiers(records: list[dict], m_list: list[int], m_full: int):
    """从满编 m_full 的逐成员日志离线截取各 m 档聚合（手册 §5.1 (a)(b)）。

    只用 group_size_m == m_full 的 cohort 记录（其他档的物理记录——如并发探针
    补跑——组锚口径不同，不混入）。独立请求（role="independent"）逐档相同，
    计入全负载 c_eff 与 β 分母。

    返回 (tiers, indep_stats, sbar_all)：tiers[m] 为该档聚合 dict；
    sbar_all 为满编档全部非组锚成员的 s̄ 列表（直方图用）。
    """
    by_cohort: dict[str, dict[int, dict]] = {}
    indep: list[dict] = []
    for r in records:
        if r.get("role") == "independent":
            indep.append(r)
            continue
        if not r.get("cohort_id") or r.get("group_size_m") != m_full:
            continue
        by_cohort.setdefault(r["cohort_id"], {})[r["member_idx"]] = r

    indep_bytes = sum(int(r["req_bytes"]) for r in indep)
    indep_tokens = sum(int(r["input_len"]) for r in indep)
    indep_stats = {"n": len(indep), "bytes": indep_bytes, "tokens": indep_tokens,
                   "bytes_per_token": indep_bytes / indep_tokens if indep_tokens else None}

    sbar_all = [float(r["s_bar"]) for cr in by_cohort.values() for r in cr.values()
                if r["group_role"] != "master" and r.get("s_bar") is not None]

    tiers: dict[int, dict] = {}
    for m in m_list:
        groups, n_merged, n_coarse = [], 0, 0
        sbars: list[float] = []
        for cid, cr in sorted(by_cohort.items()):
            res = tier_members(cr, m)
            if res is None:
                continue
            members, master = res
            g_bytes = sum(int(x["req_bytes"]) for x in members)
            g_tokens = sum(int(x["input_len"]) for x in members)
            five = {k: sum(int(x["bytes_breakdown"].get(k, 0)) for x in members)
                    for k in FIVE_COMPONENTS}
            nm = [x for x in members if x["group_role"] != "master"]
            g_merged = sum(1 for x in nm if x["merge_hit"])
            g_coarse = sum(1 for x in nm if x.get("coarse_recall_pass"))
            n_merged += g_merged
            n_coarse += g_coarse
            sbars.extend(float(x["s_bar"]) for x in nm if x.get("s_bar") is not None)
            groups.append({"cohort_id": cid, "task": master.get("task"),
                           "master_idx": master["member_idx"],
                           "bytes": g_bytes, "tokens": g_tokens,
                           "n_merged": g_merged, "n_members": len(members),
                           "five": five,
                           "kv_equiv_bytes_per_token": g_bytes / max(g_tokens, 1)})
        n_members = sum(g["n_members"] for g in groups)
        n_nonmaster = sum(g["n_members"] - 1 for g in groups)
        tot_bytes = sum(g["bytes"] for g in groups)
        tot_tokens = sum(g["tokens"] for g in groups)
        five_sum = {k: sum(g["five"][k] for g in groups) for k in FIVE_COMPONENTS}
        beta_cohort = n_merged / n_nonmaster if n_nonmaster else None
        fine_pass = n_merged / n_coarse if n_coarse else None
        coarse_recall = n_coarse / n_nonmaster if n_nonmaster else None
        n_full = n_members + indep_stats["n"]
        beta_full = n_merged / n_full if n_full else None
        ceff_group = tot_bytes / tot_tokens / 1024 if tot_tokens else None
        ceff_full = ((tot_bytes + indep_bytes) / (tot_tokens + indep_tokens) / 1024
                     if tot_tokens + indep_tokens else None)
        tiers[m] = {
            "m": m, "n_groups": len(groups), "n_members": n_members,
            "n_nonmaster": n_nonmaster, "n_merged": n_merged,
            "n_coarse_pass": n_coarse,
            "coarse_recall": coarse_recall, "fine_pass": fine_pass,
            "beta_cohort": beta_cohort, "beta_full": beta_full,
            "s_bar_mean": (sum(sbars) / len(sbars)) if sbars else None,
            "s_bar_p5": _percentile(sbars, 5), "s_bars": sbars,
            "bytes": tot_bytes, "tokens": tot_tokens,
            "five": five_sum,
            "ceff_group_only_kib": ceff_group,
            "ceff_full_kib": ceff_full,
            "groups": groups,
        }
    return tiers, indep_stats, sbar_all


def _percentile(xs: list[float], q: float):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ---------------------------------------------------------------- 输出工具 ----

def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[e7] wrote {p} ({len(rows)} rows)", flush=True)


def dump_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[e7] wrote {p}", flush=True)


def token_f1(pred: str, ref: str) -> float:
    """与 scripts/e3_merge.py 同口径的 token-F1（Counter 空白分词）。"""
    pt, rt = pred.split(), ref.split()
    if not pt or not rt:
        return 0.0
    n = sum((Counter(pt) & Counter(rt)).values())
    if n == 0:
        return 0.0
    p, r = n / len(pt), n / len(rt)
    return 2 * p * r / (p + r)


S_BAR_HIST_EDGES = [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.997,
                    0.998, 0.999, 0.9995, 1.0001]


def sbar_histogram(s_bars: list[float]) -> dict:
    """逐请求 s̄ 分布直方图（供 Fig 6 图注引用；τ=0.997 附近加密分箱）。"""
    edges = S_BAR_HIST_EDGES
    counts = [0] * (len(edges) - 1)
    for s in s_bars:
        for i in range(len(counts)):
            if edges[i] <= s < edges[i + 1]:
                counts[i] += 1
                break
    return {
        "note": ("满编组全部非组锚成员的逐成员 s̄（跨层加权主夹角相似度，"
                 "rev4 Eq. (6)）分布；τ=0.997。供 Fig 6 图注引用。"),
        "edges": edges, "counts": counts, "n": len(s_bars),
        "mean": (sum(s_bars) / len(s_bars)) if s_bars else None,
        "p5": _percentile(s_bars, 5),
        "min": min(s_bars) if s_bars else None,
        "max": max(s_bars) if s_bars else None,
    }
