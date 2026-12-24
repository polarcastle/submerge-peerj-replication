#!/usr/bin/env python
"""Theorem 1 扰动假设的合成扫描：回答"2√r‖E‖₂ 的系数假设在典型情形下是否现实"。

**合成实验，不是实测**：用衰减谱构造二阶矩 M_a = K_aᵀK_a，叠加三类扰动，
统计 ‖E‖_F ≤ 2√r‖E‖₂（假设 A）成立的比例，以及 ‖E‖_F/(√r‖E‖₂) 的分布。

三类扰动：
  full_rank   随机对称满秩扰动（最不利情形）
  low_rank    rank-k 对称扰动，k ∈ {1,2,4,8}
  row_sparse  K_b = K_a + Δ，Δ 仅 m 行非零（对应"少量 token 不同"的释义/局部编辑），
              此时 E = K_aᵀΔ + ΔᵀK_a + ΔᵀΔ 天然低秩

用法：python3 scripts/rev7_theorem1_scan.py --out results_rev7/env/theorem1_scan.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rev7_bound_check import theorem1_terms, _matmul, _transpose


def lcg_matrix(rows, cols, seed):
    state = seed
    out = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            state = (1103515245 * state + 12345) % (2 ** 31)
            row.append((state / 2 ** 31) * 2 - 1)
        out.append(row)
    return out


def decayed_keys(d, t, beta, seed):
    """构造谱指数衰减的 K：K = U diag(exp(-beta i))，模拟实测的谱衰减形态。"""
    raw = lcg_matrix(t, d, seed)
    scales = [math.exp(-beta * i) for i in range(d)]
    return [[raw[i][j] * scales[j] for j in range(d)] for i in range(t)]


def sym(m):
    d = len(m)
    return [[(m[i][j] + m[j][i]) / 2.0 for j in range(d)] for i in range(d)]


def scale_sym(m, target_norm, current_norm):
    if current_norm == 0:
        return m
    f = target_norm / current_norm
    return [[v * f for v in row] for row in m]


def run_case(kind, param, d, r, ratio, trials, beta=0.18):
    """ratio = 目标 ‖E‖₂ / δ，用于保持谱隙条件。"""
    ratios, holds, covered_fro = [], 0, 0
    for trial in range(trials):
        seed = 1000 + 97 * trial + int(10 * param)
        t = 4 * d
        ka = decayed_keys(d, t, beta, seed)
        ma = _matmul(_transpose(ka), ka)

        if kind == "row_sparse":
            m = int(param)
            delta_rows = lcg_matrix(m, d, seed + 7)
            db = [[0.0] * d for _ in range(t)]
            for i in range(m):
                db[i] = [0.3 * v for v in delta_rows[i]]
            kb = [[ka[i][j] + db[i][j] for j in range(d)] for i in range(t)]
            mb = _matmul(_transpose(kb), kb)
            e = [[mb[i][j] - ma[i][j] for j in range(d)] for i in range(d)]
        else:
            if kind == "full_rank":
                raw = lcg_matrix(d, d, seed + 11)
                e = sym(raw)
            else:
                k = int(param)
                u = lcg_matrix(d, k, seed + 13)
                e = sym(_matmul(u, _transpose(u)))
            mb = [[ma[i][j] + e[i][j] for j in range(d)] for i in range(d)]

        # 先用单位幅度扰动求 δ 与 ‖E‖₂，再按目标 ratio 缩放
        probe = theorem1_terms(ma, mb, r)
        delta = probe["spectral_gap_delta"]
        if delta <= 0 or probe["norm_E_2"] == 0:
            continue
        e_scaled = scale_sym(e, ratio * delta, probe["norm_E_2"])
        mb = [[ma[i][j] + e_scaled[i][j] for j in range(d)] for i in range(d)]
        out = theorem1_terms(ma, mb, r)
        ratios.append(out["frobenius_over_sqrt_r_spectral"])
        holds += int(out["assumption_A_holds"])
        if out["bound_frobenius"] is not None and out["one_minus_s"] <= out["bound_frobenius"] + 1e-12:
            covered_fro += 1
    n = len(ratios)
    if not n:
        return {"n": 0}
    s = sorted(ratios)
    return {
        "n": n,
        "assumption_A_rate": holds / n,
        "ratio_median": s[n // 2],
        "ratio_p95": s[min(n - 1, int(0.95 * (n - 1)))],
        "ratio_max": s[-1],
        "frobenius_bound_coverage": covered_fro / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_rev7/env/theorem1_scan.json")
    ap.add_argument("--d", type=int, default=24)
    ap.add_argument("--trials", type=int, default=12)
    args = ap.parse_args()

    d, trials = args.d, args.trials
    report = {"status": "synthetic_not_measured", "d": d, "trials": trials,
              "note": "缩比合成谱（指数衰减），用于判断假设 A 的现实性；不能替代真实 KV 二阶矩的实测",
              "cases": {}}
    for r in (2, 4, 8):
        if r >= d:
            continue
        for ratio in (0.05, 0.15):
            key = f"r={r},|E|2/delta={ratio}"
            report["cases"][key] = {
                "full_rank": run_case("full_rank", 0, d, r, ratio, trials),
                **{f"low_rank_k={k}": run_case("low_rank", k, d, r, ratio, trials)
                   for k in (1, 2, 4)},
                **{f"row_sparse_m={m}": run_case("row_sparse", m, d, r, ratio, trials)
                   for m in (1, 2, 4)},
            }

    flat = [(k, name, v) for k, group in report["cases"].items() for name, v in group.items() if v.get("n")]
    report["summary"] = {
        "full_rank_assumption_A_min": min((v["assumption_A_rate"] for _, n, v in flat if n == "full_rank"), default=None),
        "row_sparse_assumption_A_min": min((v["assumption_A_rate"] for _, n, v in flat if n.startswith("row_sparse")), default=None),
        "low_rank_assumption_A_min": min((v["assumption_A_rate"] for _, n, v in flat if n.startswith("low_rank")), default=None),
        "worst_ratio": max((v["ratio_max"] for _, _, v in flat), default=None),
        "frobenius_bound_coverage_min": min((v["frobenius_bound_coverage"] for _, _, v in flat), default=None),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf8")

    for key, group in report["cases"].items():
        print(f"\n{key}")
        for name, v in group.items():
            if not v.get("n"):
                continue
            print(f"  {name:18s} A_rate={v['assumption_A_rate']:.2f} "
                  f"ratio_med={v['ratio_median']:.2f} ratio_max={v['ratio_max']:.2f} "
                  f"fro_cov={v['frobenius_bound_coverage']:.2f}")
    print("\nsummary:", json.dumps(report["summary"], indent=2))
    print("report:", out)


if __name__ == "__main__":
    main()
