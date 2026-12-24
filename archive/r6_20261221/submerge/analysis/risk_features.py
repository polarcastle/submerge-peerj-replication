"""E13 风险特征的描述性统计与聚类相关性区间。"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .criterion_metrics import source_group_clusters

FEATURES = ("similarity", "projection_residual", "spectral_gap")


def pair_feature_row(rec: dict) -> dict:
    evidence = rec["evidence_by_layer"]
    if not evidence:
        raise ValueError("pair has no layer evidence")
    row = {"pair_id": rec["pair_id"], "pair_type": rec["pair_type"],
           "source_group_ids": rec["source_group_ids"],
           "merge_induced_loss": float(rec["merge_induced_loss"]),
           "total_loss_vs_fullkv": float(rec["total_loss_vs_fullkv"]),
           "safe": bool(rec["safe"]),
           "input_length_mean": float(np.mean(rec["input_lengths"]))}
    for feature in FEATURES:
        values = [e[feature] for e in evidence.values() if e.get(feature) is not None]
        if not values:
            raise ValueError(f"pair {rec['pair_id']} lacks {feature}")
        row[feature] = float(np.mean(values))
    return row


def quantile_edges(values: list[float], n_bins: int = 4) -> list[float]:
    if not values or n_bins <= 0:
        raise ValueError("quantile values and n_bins must be positive")
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("quantile values must be finite")
    return np.quantile(array, np.arange(1, n_bins) / n_bins).tolist()


def assign_bins(values: list[float], edges: list[float]) -> list[int]:
    return np.searchsorted(np.asarray(edges), np.asarray(values), side="right").tolist()


def correlation_summary(rows: list[dict], feature: str, target: str = "merge_induced_loss") -> dict:
    x = np.asarray([r[feature] for r in rows], dtype=float)
    y = np.asarray([r[target] for r in rows], dtype=float)
    if len(rows) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return {"spearman": None, "pearson": None, "n": len(rows)}
    return {"spearman": float(spearmanr(x, y).statistic),
            "pearson": float(pearsonr(x, y).statistic), "n": len(rows)}


def cluster_spearman_bootstrap(rows: list[dict], feature: str, target: str = "merge_induced_loss",
                               n_boot: int = 1000, seed: int = 42) -> dict:
    if not rows:
        raise ValueError("bootstrap rows must be non-empty")
    clusters = source_group_clusters(rows)
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[clusters[row["pair_id"]]].append(i)
    names = sorted(grouped)
    x = np.asarray([r[feature] for r in rows], dtype=float)
    y = np.asarray([r[target] for r in rows], dtype=float)
    observed = correlation_summary(rows, feature, target)["spearman"]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sampled = rng.choice(len(names), size=len(names), replace=True)
        idx = np.concatenate([grouped[names[i]] for i in sampled])
        if np.all(x[idx] == x[idx][0]) or np.all(y[idx] == y[idx][0]):
            continue
        values.append(float(spearmanr(x[idx], y[idx]).statistic))
    return {"feature": feature, "target": target, "observed": observed,
            "bootstrap_mean": float(np.mean(values)) if values else None,
            "ci95": [float(x) for x in np.percentile(values, [2.5, 97.5])] if values else None,
            "n_boot": n_boot, "n_valid": len(values), "n_clusters": len(names), "seed": seed}


def bin_summaries(rows: list[dict], feature: str, edges: list[float]) -> list[dict]:
    bins = assign_bins([r[feature] for r in rows], edges)
    output = []
    for index in range(len(edges) + 1):
        selected = [r for r, b in zip(rows, bins) if b == index]
        output.append({
            "feature": feature, "bin": index, "n": len(selected),
            "feature_mean": float(np.mean([r[feature] for r in selected])) if selected else None,
            "unsafe_rate": float(np.mean([not r["safe"] for r in selected])) if selected else None,
            "merge_induced_loss_mean": float(np.mean([r["merge_induced_loss"] for r in selected])) if selected else None,
            "total_loss_mean": float(np.mean([r["total_loss_vs_fullkv"] for r in selected])) if selected else None,
        })
    return output
