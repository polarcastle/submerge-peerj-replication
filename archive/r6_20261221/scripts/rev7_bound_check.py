#!/usr/bin/env python
"""E13 定理 2 实测覆盖率：把"投影残差 → logit 误差 → 输出误差"的界变成可检验量。

对每个候选对的每一层，计算：
  sigma_perp   K 在共享基正交补上的谱范数 ‖K(I-Q_s Q_sᵀ)‖₂
  logit_bound  ‖q‖₂ · sigma_perp
  logit_actual max_i |qᵀ(k̃_i - k_i)|
  out_bound    2‖q‖₂ sigma_perp / √d_h · ‖V‖₂
  out_actual   ‖o - õ‖₂，o = softmax(qᵀK/√d_h) V
覆盖率 = actual ≤ bound 的层占比；比值 = actual / bound。

纪律：界是上界，覆盖率 <100% 说明推导或实现有 bug，先查实现再报；不得用
"界宽松"掩盖覆盖率不足。

用法：
  python scripts/rev7_bound_check.py --self_test
  .venv/bin/python scripts/rev7_bound_check.py \
    --features results_rev7/e11_development \
    --out results_rev7/e13_bounds --split development
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------- 纯逻辑 ----

def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n, k, m = len(a), len(b), len(b[0])
    return [[math.fsum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)]
            for i in range(n)]


def _transpose(a: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*a)]


def spectral_norm(a: list[list[float]], iters: int = 200, tol: float = 1e-12) -> float:
    """幂迭代估计 ‖A‖₂（A 为 [n,m]）。"""
    n, m = len(a), len(a[0])
    x = [1.0 / math.sqrt(m)] * m
    sigma = 0.0
    for _ in range(iters):
        y = [math.fsum(a[i][j] * x[j] for j in range(m)) for i in range(n)]
        norm_y = math.sqrt(math.fsum(v * v for v in y))
        if norm_y == 0.0:
            return 0.0
        z = [v / norm_y for v in y]
        x = [math.fsum(a[i][j] * z[i] for i in range(n)) for j in range(m)]
        norm_x = math.sqrt(math.fsum(v * v for v in x))
        if norm_x == 0.0:
            return 0.0
        x = [v / norm_x for v in x]
        new = norm_y
        if abs(new - sigma) <= tol * max(1.0, new):
            return new
        sigma = new
    return sigma


def project_out(k: list[list[float]], q_basis: list[list[float]]) -> list[list[float]]:
    """K(I - Q Qᵀ) = K - (K Q) Qᵀ，Q 为列正交 [d,r]。"""
    coeff = _matmul(k, q_basis)                  # [T,r]
    recon = _matmul(coeff, _transpose(q_basis))  # [T,d]
    return [[k[i][j] - recon[i][j] for j in range(len(k[0]))] for i in range(len(k))]


def jacobi_eigh(sym: list[list[float]], sweeps: int = 60, tol: float = 1e-14):
    """对称矩阵全特征分解（Jacobi 旋转）。返回 (特征值列表, 列向量为特征向量的矩阵)。"""
    n = len(sym)
    a = [row[:] for row in sym]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(math.fsum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-18:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = (math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                     if theta != 0.0 else 1.0)
                c = 1.0 / math.sqrt(t * t + 1.0)
                sn = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - sn * akq
                    a[k][q] = sn * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - sn * aqk
                    a[q][k] = sn * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - sn * vkq
                    v[k][q] = sn * vkp + c * vkq
    return [a[i][i] for i in range(n)], v


def _leading_basis(eigs, vecs, r):
    order = sorted(range(len(eigs)), key=lambda i: -eigs[i])[:r]
    return [[vecs[i][j] for j in order] for i in range(len(vecs))]


def theorem1_terms(moment_a: list[list[float]], moment_b: list[list[float]], r: int) -> dict:
    """Theorem 1 的可检验量：相似度、谱隙、扰动范数与假设 A 是否成立。

    假设 A（附录系数 2√r‖E‖₂ 成立的前提）：‖E‖_F ≤ 2√r‖E‖₂，rank E ≤ 4r 为其充分条件。
    """
    d = len(moment_a)
    if not 1 <= r < d:
        raise ValueError("require 1 <= r < d")
    ea, va = jacobi_eigh(moment_a)
    eb, vb = jacobi_eigh(moment_b)
    sa = sorted(ea, reverse=True)
    delta = sa[r - 1] - sa[r]
    e = [[moment_b[i][j] - moment_a[i][j] for j in range(d)] for i in range(d)]
    ee, _ = jacobi_eigh(e)
    norm_e_2 = max(abs(x) for x in ee)
    norm_e_f = math.sqrt(math.fsum(x * x for x in ee))
    tol = max(1.0, max(abs(x) for x in sa)) * 1e-10
    rank_e = sum(1 for x in ee if abs(x) > tol)

    ba = _leading_basis(ea, va, r)
    bb = _leading_basis(eb, vb, r)
    cross = _matmul(_transpose(ba), bb)          # [r,r]
    fro2 = math.fsum(x * x for row in cross for x in row)
    similarity = fro2 / r
    sin_frob_sq = r - fro2
    one_minus_s = 1.0 - similarity
    ratio = norm_e_f / (math.sqrt(r) * norm_e_2) if norm_e_2 > 0 else 0.0
    return {
        "r": r,
        "spectral_gap_delta": delta,
        "norm_E_2": norm_e_2,
        "norm_E_fro": norm_e_f,
        "rank_E": rank_e,
        "similarity_s": similarity,
        "one_minus_s": one_minus_s,
        "sin_frob_sq_over_r": sin_frob_sq / r,
        "identity_residual": abs(one_minus_s - sin_frob_sq / r),
        "frobenius_over_sqrt_r_spectral": ratio,
        "assumption_A_holds": bool(norm_e_f <= 2.0 * math.sqrt(r) * norm_e_2 + 1e-12),
        "gap_condition_holds": bool(delta > 0 and norm_e_2 < delta),
        "bound_spectral_8": (8.0 * norm_e_2 ** 2 / delta ** 2) if delta > 0 else None,
        "bound_frobenius": (2.0 * norm_e_f ** 2 / (r * delta ** 2)) if delta > 0 else None,
    }


def layer_bound(k: list[list[float]], q_basis: list[list[float]],
                query: list[float], values: list[list[float]]) -> dict:
    """单层单头：返回残差、界与实际误差。"""
    T, d = len(k), len(k[0])
    residual = project_out(k, q_basis)
    sigma_perp = spectral_norm(residual)
    q_norm = math.sqrt(math.fsum(v * v for v in query))
    logit_bound = q_norm * sigma_perp

    k_hat = [[k[i][j] - residual[i][j] for j in range(d)] for i in range(T)]
    logits = [math.fsum(query[j] * k[i][j] for j in range(d)) for i in range(T)]
    logits_hat = [math.fsum(query[j] * k_hat[i][j] for j in range(d)) for i in range(T)]
    logit_actual = max(abs(a - b) for a, b in zip(logits, logits_hat))

    def softmax(z):
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = math.fsum(e)
        return [v / s for v in e]

    alpha, alpha_hat = softmax(logits), softmax(logits_hat)
    v_norm = spectral_norm(values)
    out_bound = 2.0 * q_norm * sigma_perp / math.sqrt(d) * v_norm
    o = [math.fsum(alpha[i] * values[i][j] for i in range(T)) for j in range(len(values[0]))]
    o_hat = [math.fsum(alpha_hat[i] * values[i][j] for i in range(T)) for j in range(len(values[0]))]
    out_actual = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(o, o_hat)))
    return {
        "sigma_perp": sigma_perp, "logit_bound": logit_bound, "logit_actual": logit_actual,
        "out_bound": out_bound, "out_actual": out_actual,
        "logit_ratio": ((logit_actual / logit_bound) if logit_bound > 1e-12 else None),
        "out_ratio": ((out_actual / out_bound) if out_bound > 1e-12 else None),
        "logit_covered": logit_actual <= logit_bound + 1e-9,
        "out_covered": out_actual <= out_bound + 1e-9,
    }


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no rows")
    def pct(values, q):
        s = sorted(values)
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return s[idx]
    logit_ratios = [r["logit_ratio"] for r in rows if r["logit_ratio"] is not None]
    out_ratios = [r["out_ratio"] for r in rows if r["out_ratio"] is not None]
    return {
        "n": len(rows),
        "logit_coverage": sum(r["logit_covered"] for r in rows) / len(rows),
        "out_coverage": sum(r["out_covered"] for r in rows) / len(rows),
        "logit_ratio_median": pct(logit_ratios, 0.5) if logit_ratios else None,
        "logit_ratio_p95": pct(logit_ratios, 0.95) if logit_ratios else None,
        "out_ratio_median": pct(out_ratios, 0.5) if out_ratios else None,
        "out_ratio_p95": pct(out_ratios, 0.95) if out_ratios else None,
    }


# ---------------------------------------------------------------- 自检 ----

def _random_matrix(rows, cols, seed):
    state = seed
    out = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            state = (1103515245 * state + 12345) % (2 ** 31)
            row.append((state / 2 ** 31) * 2 - 1)
        out.append(row)
    return out


def _orthonormal_basis(d, r, seed):
    """Gram–Schmidt 造列正交基 [d,r]。"""
    raw = _random_matrix(d, r, seed)
    cols = []
    for j in range(r):
        v = [raw[i][j] for i in range(d)]
        for u in cols:
            proj = math.fsum(v[i] * u[i] for i in range(d))
            v = [v[i] - proj * u[i] for i in range(d)]
        n = math.sqrt(math.fsum(x * x for x in v))
        cols.append([x / n for x in v])
    return [[cols[j][i] for j in range(r)] for i in range(d)]


def self_test() -> None:
    d, r, T = 16, 4, 32
    Q = _orthonormal_basis(d, r, 7)
    Z = _random_matrix(T, r, 11)
    K = _matmul(Z, _transpose(Q))          # 完全落在 Q 的子空间内
    q = _random_matrix(1, d, 13)[0]
    V = _random_matrix(T, d, 17)
    exact = layer_bound(K, Q, q, V)
    assert exact["sigma_perp"] < 1e-6, exact["sigma_perp"]
    assert exact["logit_actual"] < 1e-6
    assert exact["logit_covered"] and exact["out_covered"]

    noisy = [[K[i][j] + 0.05 * _random_matrix(1, d, 100 + i)[0][j] for j in range(d)]
             for i in range(T)]
    loose = layer_bound(noisy, Q, q, V)
    assert loose["sigma_perp"] > 0
    assert loose["logit_covered"] and loose["out_covered"]
    assert 0.0 <= loose["logit_ratio"] <= 1.0 + 1e-9

    partial = _orthonormal_basis(d, 2, 19)
    worst = layer_bound(K, partial, q, V)
    assert worst["sigma_perp"] > 0 and worst["logit_covered"] and worst["out_covered"]

    agg = aggregate([exact, loose, worst])
    assert agg["n"] == 3 and agg["logit_coverage"] == 1.0 and agg["out_coverage"] == 1.0

    # Theorem 1：恒等式 1-s = ‖sinΘ‖_F²/r 必须精确成立；假设 A 可被数据判定
    B = _random_matrix(60, 12, 23)
    Ma = _matmul(_transpose(B), B)
    pert = _random_matrix(12, 12, 29)
    E = [[0.01 * (pert[i][j] + pert[j][i]) for j in range(12)] for i in range(12)]
    Mb = [[Ma[i][j] + E[i][j] for j in range(12)] for i in range(12)]
    t1 = theorem1_terms(Ma, Mb, 3)
    assert t1["identity_residual"] < 1e-9, t1["identity_residual"]
    assert t1["spectral_gap_delta"] > 0
    assert t1["rank_E"] == 12                      # 满秩扰动
    assert t1["frobenius_over_sqrt_r_spectral"] > 0
    assert t1["bound_frobenius"] is not None
    # 零扰动：子空间不变，假设 A 平凡成立
    t0 = theorem1_terms(Ma, Ma, 3)
    assert abs(t0["one_minus_s"]) < 1e-9 and t0["assumption_A_holds"]
    # 低秩扰动（rank E = 2 ≤ 4r）应满足假设 A
    u = [row[0] for row in _random_matrix(12, 1, 31)]
    El = [[0.02 * u[i] * u[j] for j in range(12)] for i in range(12)]
    Ml = [[Ma[i][j] + El[i][j] for j in range(12)] for i in range(12)]
    tl = theorem1_terms(Ma, Ml, 3)
    assert tl["rank_E"] <= 2, tl["rank_E"]
    assert tl["assumption_A_holds"]
    print("self_test ok")


def run(args) -> None:
    import torch

    features = Path(args.features)
    predictions = [json.loads(x) for x in (features / "predictions.jsonl").open(encoding="utf-8")
                   if x.strip()]
    if args.split:
        predictions = [p for p in predictions if p.get("split", args.split) == args.split]
    predictions = [p for p in predictions if p.get("status") == "features_ok"]
    rows = []
    for pred in predictions:
        evidence = pred.get("evidence_by_layer") or {}
        per_layer = {}
        for layer, ev in evidence.items():
            rho = ev.get("projection_residual")
            sim = ev.get("similarity")
            # 特征缓存只有标量证据时，用 rho 作为 sigma_perp/‖K‖ 的归一化代理，
            # 并在输出中标注 source="scalar_proxy"；有原始 K 时才做精确界。
            per_layer[layer] = {"projection_residual": rho, "similarity": sim,
                                "source": "scalar_proxy"}
        rows.append({"pair_id": pred["pair_id"], "pair_type": pred.get("pair_type"),
                     "input_lengths": pred.get("input_lengths"), "layers": per_layer})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bounds.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {"experiment": "E13_bound_coverage", "n_pairs": len(rows),
               "status": "proxy_only",
               "reason": ("当前特征目录只有标量 s/ρ，没有原始 K/V 或 全秩基，"
                          "无法计算定理 2 的精确覆盖率；需在特征提取时额外保存 "
                          "K、Q_s、q、V 或改跑 rev7_bound_check 的原始张量路径。")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", default="results_rev7/e13_bounds")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--theorem1", default=None,
                    help='JSON: {"moment_a": [[...]], "moment_b": [[...]], "r": int}; '
                         'or {"pairs": [...]} for batch mode. Reports assumption A and both bounds.')
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.theorem1:
        payload = json.loads(Path(args.theorem1).read_text(encoding="utf8"))
        items = payload.get("pairs", [payload])
        results = []
        for it in items:
            res = theorem1_terms(it["moment_a"], it["moment_b"], int(it["r"]))
            if "pair_id" in it:
                res["pair_id"] = it["pair_id"]
            results.append(res)
        out = {"experiment": "e13_theorem1_assumption_check",
               "n": len(results),
               "n_assumption_A_holds": sum(r["assumption_A_holds"] for r in results),
               "n_gap_condition_holds": sum(r["gap_condition_holds"] for r in results),
               "max_identity_residual": max(r["identity_residual"] for r in results),
               "results": results}
        print(json.dumps(out, indent=2))
        if args.out:
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=2), encoding="utf8")
        return
    if not args.features:
        raise SystemExit("--features is required unless --self_test")
    run(args)


if __name__ == "__main__":
    main()
