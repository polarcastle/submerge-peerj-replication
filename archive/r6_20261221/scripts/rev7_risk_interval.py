#!/usr/bin/env python
"""判据风险区间与样本量门槛复算器（供 E11-test / E9 使用）。

目的：把"零误并是否足以支撑 X% 风险"变成可复算的数字，避免把双尾区间
当作单尾证据。

函数：
  wilson_upper(events, n, confidence, sides)   上界
  required_n(target, confidence, sides)         零事件下达到 target 所需 n
  clopper_pearson_upper(events, n, confidence)  精确二项上界（保守）

用法：
  python scripts/rev7_risk_interval.py --self_test
  python scripts/rev7_risk_interval.py --report 0 96 --target 0.01
  python scripts/rev7_risk_interval.py --report 0 139 --target 0.01 --sides two
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _z(confidence: float, sides: int) -> float:
    """正态分位数；不依赖 scipy（本环境无 numpy/scipy）。"""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0,1)")
    if sides == 2:
        alpha = (1.0 - confidence) / 2.0
    elif sides == 1:
        alpha = 1.0 - confidence
    else:
        raise ValueError("sides must be 1 or 2")
    # Acklam 逆正态近似
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    p = 1.0 - alpha
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def wilson_upper(events: int, n: int, confidence: float = 0.95, sides: int = 2) -> float:
    if n <= 0 or events < 0 or events > n:
        raise ValueError("require 0 <= events <= n and n > 0")
    z = _z(confidence, sides)
    phat = events / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return min(1.0, centre + half)


def wilson_lower(events: int, n: int, confidence: float = 0.95, sides: int = 2) -> float:
    if n <= 0 or events < 0 or events > n:
        raise ValueError("require 0 <= events <= n and n > 0")
    z = _z(confidence, sides)
    phat = events / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half)


def clopper_pearson_upper(events: int, n: int, confidence: float = 0.95) -> float:
    """精确二项单侧上界；零事件时 = 1 - alpha**(1/n)，无需 scipy。"""
    if n <= 0 or events < 0 or events > n:
        raise ValueError("require 0 <= events <= n and n > 0")
    if events == n:
        return 1.0
    alpha = 1.0 - confidence
    if events == 0:
        return 1.0 - alpha ** (1.0 / n)
    # 一般情形用二分法反解 Beta 分位
    lo, hi = events / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _beta_cdf(mid, events + 1, n - events) < 1 - alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _beta_cdf(x: float, a: float, b: float, terms: int = 400) -> float:
    """正则化不完全 Beta（连分式，足够本用途）。"""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(terms):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1e-30 if abs(d) < 1e-30 else d
        d = 1.0 / d
        c = 1.0 + num / c
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= c * d
    return front * (f - 1.0)


def required_n(target: float, confidence: float = 0.95, sides: int = 1,
               max_n: int = 100000) -> int | None:
    """零事件下，使 Wilson 上界 <= target 的最小 n。"""
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0,1)")
    n = 2
    while n <= max_n:
        if wilson_upper(0, n, confidence, sides) <= target:
            return n
        n += 1
    return None


def report(events: int, n: int, target: float | None = None) -> dict:
    out = {
        "events": events, "n": n,
        "observed_rate": events / n,
        "wilson_upper_one_sided_95": wilson_upper(events, n, 0.95, 1),
        "wilson_upper_two_sided_95": wilson_upper(events, n, 0.95, 2),
        "wilson_lower_two_sided_95": wilson_lower(events, n, 0.95, 2),
        "clopper_pearson_upper_95": clopper_pearson_upper(events, n, 0.95),
    }
    if target is not None:
        out["target"] = target
        out["required_n_zero_event_one_sided"] = required_n(target, 0.95, 1)
        out["required_n_zero_event_two_sided"] = required_n(target, 0.95, 2)
        out["meets_target_one_sided"] = out["wilson_upper_one_sided_95"] <= target
    return out


def self_test() -> None:
    # 已知锚点
    assert abs(wilson_upper(0, 96, 0.95, 1) - 0.02740) < 5e-4
    assert abs(wilson_upper(0, 96, 0.95, 2) - 0.03850) < 5e-4
    assert abs(clopper_pearson_upper(0, 96, 0.95) - (1 - 0.05 ** (1 / 96))) < 1e-9
    assert wilson_upper(0, 400, 0.95, 1) < 0.01
    assert wilson_upper(96, 96, 0.95, 1) == 1.0
    # 单调性
    assert wilson_upper(0, 100, 0.95, 1) > wilson_upper(0, 300, 0.95, 1)
    # 样本量门槛：Wilson 单尾 1% 需 n=268；精确 Clopper–Pearson 需 n=299
    n1 = required_n(0.01, 0.95, 1)
    n2 = required_n(0.01, 0.95, 2)
    assert n1 == 268, n1
    assert n2 is not None and n2 > n1
    assert clopper_pearson_upper(0, 298, 0.95) > 0.01
    assert clopper_pearson_upper(0, 299, 0.95) <= 0.01
    # 非零事件
    rep = report(3, 400, target=0.01)
    assert rep["observed_rate"] == 0.0075
    assert rep["meets_target_one_sided"] is False
    assert 0.0 < rep["wilson_lower_two_sided_95"] < rep["observed_rate"]
    print(f"self_test ok (n_required one-sided={n1}, two-sided={n2})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", nargs=2, type=int, metavar=("EVENTS", "N"))
    ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--sides", type=int, default=1, choices=[1, 2])
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.report:
        raise SystemExit("--report EVENTS N or --self_test")
    print(json.dumps(report(args.report[0], args.report[1], args.target),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
