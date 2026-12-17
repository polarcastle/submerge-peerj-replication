#!/usr/bin/env python
"""判据配对比较的独立复算器：McNemar 精确检验 + 源组聚类 bootstrap。

为什么要单独一个脚本：
  `submerge/analysis/criterion_metrics.py` 依赖 numpy/scipy；在只装了标准库的
  环境里无法复核已发表结果。本脚本用标准库重实现同一口径，便于第三方复算，
  也便于在没有 numpy 的机器上核对 `bootstrap.json`。

口径：
  - 正确性：accepted == safe 记为正确；
  - McNemar：只统计不一致对（a 对 b 错 / a 错 b 对），双侧精确二项检验；
  - 聚类：共享任一 source_group_id 的 pair 并入同一簇（并查集），按簇重采样；
  - 差值为 b − a（与 criterion_metrics.paired_cluster_bootstrap 约定一致）。

用法：
  python scripts/rev7_paired_analysis.py --self_test
  python scripts/rev7_paired_analysis.py \
    --decisions results_rev7/e11_criterion/test/decisions.jsonl \
    --method-a rev6_two_stage --method-b rc_psm --n-boot 1000
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------- 统计 ----

def binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """精确二项双侧 p 值（不超过观测概率的样本概率之和）。"""
    if n == 0:
        return 1.0
    if not 0 <= k <= n:
        raise ValueError("k must be in [0,n]")
    probs = [math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    observed = probs[k]
    return min(1.0, sum(x for x in probs if x <= observed + 1e-15))


def mcnemar(safe: list[bool], a: list[bool], b: list[bool]) -> dict:
    if not (len(safe) == len(a) == len(b)) or not safe:
        raise ValueError("inputs must be aligned and non-empty")
    a_ok = [x == s for x, s in zip(a, safe)]
    b_ok = [x == s for x, s in zip(b, safe)]
    n_01 = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)   # 仅 a 正确
    n_10 = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)   # 仅 b 正确
    disc = n_01 + n_10
    return {
        "n": len(safe),
        "n_01_a_correct_only": n_01,
        "n_10_b_correct_only": n_10,
        "n_discordant": disc,
        "p_value_exact": binom_two_sided(n_10, disc) if disc else 1.0,
        "correct_difference_b_minus_a": (n_10 - n_01) / len(safe),
        "discordant_odds_b_over_a": (n_10 / n_01) if n_01 else None,
    }


def _clusters(records: list[dict]) -> dict[str, str]:
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for rec in records:
        groups = list(rec.get("source_group_ids") or rec.get("source_doc_ids") or [])
        if not groups:
            raise ValueError(f"record {rec.get('pair_id')} has no source groups")
        find(groups[0])
        for g in groups[1:]:
            union(groups[0], g)
    roots = {g: find(g) for g in list(parent)}
    names = {r: f"cluster_{i:05d}" for i, r in enumerate(sorted(set(roots.values())))}
    out = {}
    for rec in records:
        groups = rec.get("source_group_ids") or rec.get("source_doc_ids")
        out[rec["pair_id"]] = names[roots[find(groups[0])]]
    return out


def _metrics(safe, acc) -> tuple[float | None, float | None]:
    n_pos = sum(safe)
    n_neg = len(safe) - n_pos
    tp = sum(1 for s, x in zip(safe, acc) if s and x)
    fp = sum(1 for s, x in zip(safe, acc) if (not s) and x)
    return (tp / n_pos if n_pos else None), (fp / n_neg if n_neg else None)


def cluster_bootstrap(records: list[dict], a: list[bool], b: list[bool],
                      n_boot: int = 1000, seed: int = 42,
                      confidence: float = 0.95) -> dict:
    if not (len(records) == len(a) == len(b)) or not records:
        raise ValueError("inputs must be aligned and non-empty")
    clusters = _clusters(records)
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        grouped[clusters[rec["pair_id"]]].append(i)
    names = sorted(grouped)
    safe = [bool(r["safe"]) for r in records]
    rng = random.Random(seed)
    diffs_recall, diffs_fmr = [], []
    for _ in range(n_boot):
        pick = [names[rng.randrange(len(names))] for _ in names]
        idx = [i for name in pick for i in grouped[name]]
        sa = [safe[i] for i in idx]
        ma = _metrics(sa, [a[i] for i in idx])
        mb = _metrics(sa, [b[i] for i in idx])
        if ma[0] is not None and mb[0] is not None:
            diffs_recall.append(mb[0] - ma[0])
        if ma[1] is not None and mb[1] is not None:
            diffs_fmr.append(mb[1] - ma[1])

    def interval(values):
        if not values:
            return {"mean_difference": None, "ci": None, "n_valid": 0}
        values = sorted(values)
        lo_q = (1 - confidence) / 2
        hi_q = 1 - lo_q
        lo = values[min(len(values) - 1, max(0, int(round(lo_q * (len(values) - 1)))))]
        hi = values[min(len(values) - 1, max(0, int(round(hi_q * (len(values) - 1)))))]
        return {"mean_difference": sum(values) / len(values), "ci": [lo, hi],
                "n_valid": len(values),
                "ci_excludes_zero": bool(lo > 0 or hi < 0)}

    return {"n_boot": n_boot, "n_clusters": len(names), "seed": seed,
            "convention": "accepted_b_minus_accepted_a",
            "confidence": confidence,
            "safe_recall": interval(diffs_recall),
            "fmr": interval(diffs_fmr)}


def analyze(records: list[dict], method_a: str, method_b: str,
            n_boot: int = 1000, seed: int = 42) -> dict:
    rows = [r for r in records if r.get("safe") is not None]
    if not rows:
        raise ValueError("no labeled decisions")
    safe = [bool(r["safe"]) for r in rows]
    a = [bool(r[method_a]) for r in rows]
    b = [bool(r[method_b]) for r in rows]
    base = {}
    for name, acc in ((method_a, a), (method_b, b)):
        recall, fmr = _metrics(safe, acc)
        base[name] = {"safe_recall": recall, "fmr": fmr,
                      "n_accepted": sum(acc),
                      "n_accepted_unsafe": sum(1 for s, x in zip(safe, acc) if (not s) and x)}
    return {
        "experiment": "paired_criterion_comparison",
        "method_a": method_a, "method_b": method_b,
        "n_pairs": len(rows), "n_safe": sum(safe), "n_unsafe": len(rows) - sum(safe),
        "methods": base,
        "mcnemar": mcnemar(safe, a, b),
        "bootstrap": cluster_bootstrap(rows, a, b, n_boot=n_boot, seed=seed),
    }


def self_test() -> None:
    # McNemar 手算锚点：b 在 9 对里只在 1 对上更差、2 对上更好
    safe = [True] * 6 + [False] * 4
    a = [True, True, True, True, False, False, True, False, False, False]
    b = [True, True, False, False, True, False, True, False, False, False]
    res = mcnemar(safe, a, b)
    assert res["n_discordant"] == 3, res
    assert res["n_01_a_correct_only"] == 2 and res["n_10_b_correct_only"] == 1
    assert abs(res["correct_difference_b_minus_a"] - (-0.1)) < 1e-12
    assert 0.0 <= res["p_value_exact"] <= 1.0
    assert binom_two_sided(0, 0) == 1.0

    records = [{"pair_id": f"p{i}", "safe": safe[i],
                "source_group_ids": [f"g{i}"]} for i in range(10)]
    boot = cluster_bootstrap(records, a, b, n_boot=200, seed=1)
    assert boot["n_clusters"] == 10
    assert boot["convention"] == "accepted_b_minus_accepted_a"
    assert boot["safe_recall"]["n_valid"] > 0

    # 完全相同的两臂：差值为 0（可能因簇内无正例而无有效样本）
    same = cluster_bootstrap(records, a, a, n_boot=100, seed=2)
    if same["safe_recall"]["n_valid"]:
        assert same["safe_recall"]["mean_difference"] == 0.0
        lo, hi = same["safe_recall"]["ci"]
        assert lo <= 0.0 <= hi

    out = analyze([{"pair_id": r["pair_id"], "safe": r["safe"],
                    "source_group_ids": r["source_group_ids"],
                    "a": a[i], "b": b[i]} for i, r in enumerate(records)], "a", "b", 100)
    assert out["n_pairs"] == 10 and out["n_safe"] == 6
    print("self_test ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default=None)
    ap.add_argument("--method-a", default="rev6_two_stage")
    ap.add_argument("--method-b", default="rc_psm")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.decisions:
        raise SystemExit("--decisions is required unless --self_test")
    records = [json.loads(x) for x in Path(args.decisions).open(encoding="utf-8") if x.strip()]
    result = analyze(records, args.method_a, args.method_b, args.n_boot, args.seed)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "paired_analysis.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
