"""按源文档聚类的连续配对指标 bootstrap。"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .criterion_metrics import source_group_clusters


def paired_numeric_bootstrap(records: list[dict], field_a: str, field_b: str,
                             statistic: str = "difference", n_boot: int = 1000,
                             seed: int = 42) -> dict:
    if not records:
        raise ValueError("paired numeric records must be non-empty")
    if statistic not in ("difference", "ratio"):
        raise ValueError("statistic must be difference or ratio")
    clusters = source_group_clusters(records)
    grouped: dict[str, list[int]] = defaultdict(list)
    a = np.asarray([float(r[field_a]) for r in records], dtype=float)
    b = np.asarray([float(r[field_b]) for r in records], dtype=float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("paired numeric values must be finite")
    if statistic == "ratio" and (np.any(a == 0) or np.any(b == 0)):
        raise ValueError("ratio inputs must be non-zero")
    for i, rec in enumerate(records):
        grouped[clusters[rec["pair_id"]]].append(i)
    names = sorted(grouped)

    def compute(idx) -> float:
        if statistic == "difference":
            return float(np.mean(b[idx] - a[idx]))
        denominator = float(np.sum(a[idx]))
        if denominator == 0:
            raise ValueError("ratio bootstrap denominator is zero")
        return float(np.sum(b[idx]) / denominator)

    all_idx = np.arange(len(records))
    observed = compute(all_idx)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sampled = rng.choice(len(names), size=len(names), replace=True)
        idx = np.concatenate([grouped[names[i]] for i in sampled])
        values.append(compute(idx))
    return {
        "statistic": statistic, "convention": "b_over_a" if statistic == "ratio" else "b_minus_a",
        "field_a": field_a, "field_b": field_b, "observed": observed,
        "bootstrap_mean": float(np.mean(values)),
        "ci95": [float(x) for x in np.percentile(values, [2.5, 97.5])],
        "n_boot": n_boot, "n_clusters": len(names), "seed": seed,
    }


def paired_records(rows_a: list[dict], rows_b: list[dict]) -> list[dict]:
    by_a = {r["pair_id"]: r for r in rows_a}
    by_b = {r["pair_id"]: r for r in rows_b}
    if len(by_a) != len(rows_a) or len(by_b) != len(rows_b):
        raise ValueError("duplicate pair_id in paired input")
    common = sorted(set(by_a) & set(by_b))
    if not common:
        raise ValueError("no common pairs for numeric comparison")
    output = []
    for pair_id in common:
        a, b = by_a[pair_id], by_b[pair_id]
        if a.get("source_group_ids") != b.get("source_group_ids"):
            raise ValueError(f"source groups differ for {pair_id}")
        output.append({"pair_id": pair_id, "source_group_ids": a["source_group_ids"],
                       "a": a, "b": b})
    return output
