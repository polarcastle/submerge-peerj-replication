#!/usr/bin/env python
"""E8 结论生成（增补手册 §5.2 通过判据 2/3 + §8.3 分支模板）。

读 e8_eta_sweep.csv（存储臂）与 e8_eta_quality.csv（质量臂汇总行），生成
results/e8_eta_cohort/e8_conclusion.md：
  - 判据 1：12 个 (m, η) 组合的实测 c_eff 与质量齐全，缺失即非零退出（禁止
    带缺失出结论）；
  - 判据 2：按实测质量差 ±0.02 阈值自动选择分支模板并填数——
      分支 A：大群组（m≥X）需将 η 上调至 η*，存储代价 +Y KiB/token
              （与 Fig 5 解析代价一致/不一致，|Δ实测 − Δ解析| ≤ 0.3 判一致）；
      分支 B：η=0.15 在 m≤32 质量无损，无需上调；
    （两个方向均可接受；扫描范围内无可行 η 时如实写"超出扫描范围"）；
  - 判据 3：c_eff 随 η 单调性检查（与 Fig 5 解析单调性一致性评述；非单调
    如实报告并提示排查 δC 因子记账）。

质量判据口径：逐 (m,η) 的 delta_score_norm_mean（merge 臂 − FullKV 臂，
Rouge 类任务归一到 [0,1]；rev4 Table 3 的 ±0.02 口径），同时并列
token-F1(vs FullKV) 均值供交叉核对；尾部（min/max）入表，不只报均值。

用法：
  python scripts/e8_make_conclusion.py \
    --sweep results/e8_eta_cohort/e8_eta_sweep.csv \
    --quality results/e8_eta_cohort/e8_eta_quality.csv \
    --out results/e8_eta_cohort/e8_conclusion.md
"""
import argparse
from pathlib import Path

import e8e9_common as X

from submerge.analysis.eta_sweep import analytic_ceff_kib  # noqa: E402

TOL = 0.02          # 质量判据（rev4 口径）
MONO_TOL = 1e-9     # 单调性容差
FIG5_CONSIST_KIB = 0.3  # 与 Fig 5/Eq.(11) 解析代价的一致性阈值（E7 模型精度口径）


def load_sweep(path: Path) -> dict[tuple, dict]:
    out = {}
    for r in X.read_csv(path):
        ceff = r.get("ceff_full_kib") or r.get("ceff_cohort_pooled_kib")
        out[(int(r["m"]), float(r["eta"]))] = {
            "ceff_kib": float(ceff) if ceff not in (None, "") else None,
            "ceff_scope": "full" if r.get("ceff_full_kib") not in (None, "") else "cohort",
            "g_analytic": float(r["g_analytic"]),
            "analytic_beta1_kib": float(r["ceff_analytic_beta1_kib"]),
            "beta_cohort": float(r["beta_measured_cohort"]),
        }
    return out


def load_quality(path: Path) -> dict[tuple, dict]:
    out = {}
    for r in X.read_csv(path):
        if r.get("row_type") != "summary":
            continue
        key = (int(r["m"]), float(r["eta"]))
        out[key] = {
            "n": int(r["n_samples"]),
            "delta_mean": (float(r["delta_score_norm_mean"])
                           if r.get("delta_score_norm_mean") not in (None, "") else None),
            "delta_min": (float(r["delta_score_norm_min"])
                          if r.get("delta_score_norm_min") not in (None, "") else None),
            "delta_max": (float(r["delta_score_norm_max"])
                          if r.get("delta_score_norm_max") not in (None, "") else None),
            "f1_mean": (float(r["token_f1_merge_vs_fullkv_mean"])
                        if r.get("token_f1_merge_vs_fullkv_mean") not in (None, "") else None),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/e8_eta_cohort/e8_eta_sweep.csv")
    ap.add_argument("--quality", default="results/e8_eta_cohort/e8_eta_quality.csv")
    ap.add_argument("--out", default="results/e8_eta_cohort/e8_conclusion.md")
    ap.add_argument("--m_list", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--eta_list", type=float, nargs="+",
                    default=[0.05, 0.10, 0.15, 0.20])
    ap.add_argument("--eta_default", type=float, default=0.15)
    ap.add_argument("--tol", type=float, default=TOL)
    args = ap.parse_args()

    X.run_supplement_checks()
    sweep = load_sweep(Path(args.sweep))
    quality = load_quality(Path(args.quality))

    # ---- 判据 1：完整性 ----
    grid = [(m, e) for m in args.m_list for e in args.eta_list]
    missing_s = [k for k in grid if k not in sweep or sweep[k]["ceff_kib"] is None]
    missing_q = [k for k in grid if k not in quality or quality[k]["delta_mean"] is None]
    if missing_s or missing_q:
        raise SystemExit(f"三维表不齐（判据 1 不满足）：缺存储 {missing_s}；缺质量 {missing_q}")

    eta0 = args.eta_default
    etas = sorted(args.eta_list)

    def passes(m, eta) -> bool:
        return abs(quality[(m, eta)]["delta_mean"]) <= args.tol

    # ---- 判据 3：单调性 ----
    mono_lines, mono_ok = [], True
    for m in args.m_list:
        seq = [(e, sweep[(m, e)]["ceff_kib"]) for e in etas]
        viol = [(seq[i - 1], seq[i]) for i in range(1, len(seq))
                if seq[i][1] < seq[i - 1][1] - MONO_TOL]
        if viol:
            mono_ok = False
            mono_lines.append(f"- m={m}：**非单调** {viol}——如实报告；"
                              f"按手册 §5.2 提示排查 δC 因子记账")
        else:
            mono_lines.append(f"- m={m}：c_eff 随 η 单调不减 "
                              f"({', '.join(f'{e:.2f}→{c:.3f}' for e, c in seq)} KiB/token)")

    # ---- 判据 2：分支选择 ----
    fail0 = [m for m in args.m_list if not passes(m, eta0)]
    lines = []
    if not fail0:
        branch = "B"
        max_m = max(args.m_list)
        conclusion = (
            f"**分支 B（无需上调 η）**：η=0.15 在 m≤{max_m} 范围内质量无损"
            f"（逐组合 |merge−FullKV| 归一化质量差均值 ≤ ±{args.tol}），无需上调；"
            f"论文脚注可保留为保守提示或改写为实测否定。")
        sec47 = (
            "Second, although larger cohorts are more diverse, η=0.15 remains "
            f"quality-neutral up to m̄={max_m} in our measurements (E8), so no "
            "upward adjustment is needed in this range; the Fig. 5 cost map "
            "still bounds regimes beyond it.")
    else:
        branch = "A"
        x = min(fail0)
        eta_star = next((e for e in etas if e > eta0
                         and all(passes(m, e) for m in fail0)), None)
        if eta_star is None:
            conclusion = (
                f"**分支 A（需上调 η，但扫描范围内无可行值）**：m∈{fail0} 在 "
                f"η=0.15 质量差超 ±{args.tol}，且 η≤{max(etas)} 内无任何档位使全部"
                f"失败组合回到容差内——如实报告：大群组所需 η 超出本次扫描范围，"
                f"建议扩大扫描或按 §8.4 流程处理。")
            sec47 = ("（无可填模板：扫描范围内无可行 η*，需先补扫描再回填 "
                     "§8.3 分支 A 句）")
            cost_lines = ["- 存储代价：无法给出（无可行 η*）"]
        else:
            cost_lines, d_meas_all, d_ana_all = [], [], []
            for m in fail0:
                d_meas = sweep[(m, eta_star)]["ceff_kib"] - sweep[(m, eta0)]["ceff_kib"]
                d_ana = (analytic_ceff_kib(m, eta_star, beta=1.0)
                         - analytic_ceff_kib(m, eta0, beta=1.0))
                d_meas_all.append(d_meas)
                d_ana_all.append(d_ana)
                ok = abs(d_meas - d_ana) <= FIG5_CONSIST_KIB
                cost_lines.append(
                    f"- m={m}：实测 +{d_meas:.3f} KiB/token，解析（Eq. (11) 预测值"
                    f"（供对比））+{d_ana:.3f}——与 Fig 5 解析代价"
                    f"{'一致' if ok else '**不一致**'}（阈值 {FIG5_CONSIST_KIB} KiB/token）")
            y = sum(d_meas_all) / len(d_meas_all)
            y_ana = sum(d_ana_all) / len(d_ana_all)
            consist = all(abs(a - b) <= FIG5_CONSIST_KIB
                          for a, b in zip(d_meas_all, d_ana_all))
            conclusion = (
                f"**分支 A（需上调 η）**：大群组（m≥{x}）需将 η 上调至 "
                f"{eta_star:.2f} 才能将质量差控制在 ±{args.tol} 内，存储代价为 "
                f"+{y:.2f} KiB/token（失败组合均值；与 Fig 5 的解析代价 +{y_ana:.2f} "
                f"{'一致' if consist else '不一致'}）。")
            sec47 = (
                f"Second, larger cohorts are more diverse: at m̄≥{x} the residual "
                f"rate must be raised to η={eta_star:.2f} to keep quality within "
                f"the ±{args.tol} band, costing +{y:.2f} KiB/token—"
                f"{'consistent with' if consist else 'in tension with'} the cost "
                "mapped in Fig. 5.")

    # ---- 三维表（实测 + 预测值（供对比）分列） ----
    tbl = ["| m | η | g(m,η)（解析） | 实测 c_eff (KiB/token) | 口径 | "
           "预测值（供对比，Eq. (11)，β=1） | 质量差均值（归一化） | 质量差 [min,max] | "
           "token-F1 均值 | n |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for m in args.m_list:
        for e in etas:
            s, q = sweep[(m, e)], quality[(m, e)]
            tbl.append(
                f"| {m} | {e:.2f} | {s['g_analytic']:.3f} | {s['ceff_kib']:.3f} | "
                f"{s['ceff_scope']} | {s['analytic_beta1_kib']:.2f} | "
                f"{q['delta_mean']:+.4f} | [{q['delta_min']:+.4f},{q['delta_max']:+.4f}] | "
                f"{q['f1_mean'] if q['f1_mean'] is None else round(q['f1_mean'], 4)} | "
                f"{q['n']} |")

    md = f"""# E8 大群组残差率 η 自适应——实测结论（手册 §5.2 判据 2/3）

输入：`{args.sweep}`（存储臂，离线重算）、`{args.quality}`（质量臂，在线重跑 +
FullKV 同题对照）。质量判据：|merge−FullKV| 归一化任务指标差 ≤ ±{args.tol}
（Rouge 类任务 ×100 尺度已归一到 [0,1]）；质量差均值为主口径，尾部 [min,max] 并列。
预测列仅为供对比的 rev4 Eq. (11) 解析值（β=1，c_b≈0.5 KiB），非实测。

## 三维表（实测）

{chr(10).join(tbl)}

## c_eff 随 η 单调性（判据 3，Fig 5 一致性）

{chr(10).join(mono_lines)}

总体：{'与 Fig 5 解析单调性一致。' if mono_ok else '**观察到非单调，见上；已按手册提示记录排查方向（δC 因子记账）。**'}

## 结论（判据 2，分支 {"B" if branch == "B" else "A"}）

{conclusion}

## §8.3 Sec 4.7 第二款告诫改写稿（对应分支，E7 依赖的格子标【待回填(E7)】)

> First, the cohort-scale measurements validate Eq. (11) within 【待回填(E7)】 KiB/token. {sec47}
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"[e8_conclusion] 分支 {branch} -> {out}", flush=True)
    print(conclusion, flush=True)


if __name__ == "__main__":
    main()
