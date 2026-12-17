"""rev7 E11 判据指标、源文档聚类 bootstrap 与配对检验。"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def decision_metrics(safe: list[bool], accepted: list[bool]) -> dict:
    if len(safe) != len(accepted) or not safe:
        raise ValueError("safe and accepted must be non-empty and aligned")
    n_safe = sum(safe)
    n_unsafe = len(safe) - n_safe
    accepted_safe = sum(s and a for s, a in zip(safe, accepted))
    accepted_unsafe = sum((not s) and a for s, a in zip(safe, accepted))
    return {
        "n": len(safe), "n_safe": n_safe, "n_unsafe": n_unsafe,
        "n_accepted": sum(accepted), "n_accepted_safe": accepted_safe,
        "n_accepted_unsafe": accepted_unsafe,
        "fmr": accepted_unsafe / n_unsafe if n_unsafe else None,
        "safe_recall": accepted_safe / n_safe if n_safe else None,
        "fallback_rate": 1.0 - sum(accepted) / len(accepted),
        "miss_rate": 1.0 - accepted_safe / n_safe if n_safe else None,
    }


def pr_auc(scores: list[float], safe: list[bool]) -> float | None:
    if len(scores) != len(safe) or not scores or not any(safe):
        return None
    values = np.asarray(scores)
    labels = np.asarray(safe, dtype=bool)
    n_pos = labels.sum()
    tp = fp = 0
    previous_recall = 0.0
    average_precision = 0.0
    for score in sorted(set(values), reverse=True):
        at_value = values == score
        tp += int(labels[at_value].sum())
        fp += int((~labels[at_value]).sum())
        recall = tp / n_pos
        average_precision += (recall - previous_recall) * tp / (tp + fp)
        previous_recall = recall
    return float(average_precision)


def roc_auc(scores: list[float], safe: list[bool]) -> float | None:
    from scipy.stats import rankdata
    if len(scores) != len(safe) or not scores:
        return None
    labels = np.asarray(safe, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(np.asarray(scores), method="average")
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def calibrate_two_min_thresholds(samples: list[dict], score_a: str, score_b: str,
                                 max_fmr: float = 0.01) -> dict:
    """两个“越大越安全”判据的联合校准；仅在 calibration 样本上调用。"""
    if not samples or not (0.0 <= max_fmr <= 1.0):
        raise ValueError("samples must be non-empty and max_fmr in [0,1]")
    a = np.asarray([float(s[score_a]) for s in samples])
    b = np.asarray([float(s[score_b]) for s in samples])
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("scores must be finite")
    safe = np.asarray([bool(s["safe"]) for s in samples])
    n_safe, n_unsafe = int(safe.sum()), int((~safe).sum())
    base_a = np.unique(a)
    base_b = np.unique(b)
    values_a = np.unique(np.concatenate(([base_a[0] - 1e-9], base_a,
                                         np.nextafter(base_a, np.inf), [base_a[-1] + 1e-9])))
    values_b = np.unique(np.concatenate(([base_b[0] - 1e-9], base_b,
                                         np.nextafter(base_b, np.inf), [base_b[-1] + 1e-9])))
    best = None
    for tau_a in values_a:
        eligible = np.flatnonzero(a >= tau_a)
        ordered = eligible[np.argsort(b[eligible], kind="stable")]
        sorted_b = b[ordered]
        sorted_safe = safe[ordered]
        start = np.searchsorted(sorted_b, values_b, side="left")
        safe_start = np.searchsorted(sorted_b[sorted_safe], values_b, side="left")
        counts = len(sorted_b) - start
        accepted_safe = len(sorted_b[sorted_safe]) - safe_start
        accepted_unsafe = counts - accepted_safe
        recall = accepted_safe / n_safe if n_safe else np.zeros(len(values_b))
        fmr = accepted_unsafe / n_unsafe if n_unsafe else np.zeros(len(values_b))
        for j, tau_b in enumerate(values_b):
            if fmr[j] > max_fmr:
                continue
            key = (float(recall[j]), int(counts[j]), -float(tau_a), -float(tau_b))
            if best is None or key > best["key"]:
                best = {"key": key, "tau_a": float(tau_a), "tau_b": float(tau_b),
                        "safe_recall": float(recall[j]), "fmr": float(fmr[j]),
                        "n_accepted": int(counts[j])}
    if best is None:
        return {"tau_a": math.inf, "tau_b": math.inf, "safe_recall": 0.0,
                "fmr": 0.0, "n_accepted": 0}
    best.pop("key")
    best["score_a"] = score_a
    best["score_b"] = score_b
    return best


def source_group_clusters(records: list[dict]) -> dict[str, str]:
    """将共享任一源文档的请求对并入同一 bootstrap 连通组。"""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for rec in records:
        groups = list(rec.get("source_group_ids") or rec.get("source_doc_ids") or [])
        if not groups:
            raise ValueError("each record needs source groups or document IDs")
        find(groups[0])
        for group in groups[1:]:
            union(groups[0], group)
    roots = {group: find(group) for group in list(parent)}
    cluster_names = {root: f"cluster_{i:05d}" for i, root in enumerate(sorted(set(roots.values())))}
    return {rec["pair_id"]: cluster_names[roots[find((rec.get("source_group_ids")
                  or rec.get("source_doc_ids"))[0])]] for rec in records}


def paired_cluster_bootstrap(records: list[dict], accepted_a: list[bool], accepted_b: list[bool],
                             n_boot: int = 1000, seed: int = 42) -> dict:
    """以源文档连通组为重采样单位，返回 B−A 的 SafeRecall/FMR 差及区间。"""
    if not (len(records) == len(accepted_a) == len(accepted_b)) or not records:
        raise ValueError("bootstrap inputs must be aligned and non-empty")
    clusters = source_group_clusters(records)
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        grouped[clusters[rec["pair_id"]]].append(i)
    names = sorted(grouped)
    rng = np.random.default_rng(seed)
    safe = np.asarray([bool(r["safe"]) for r in records])
    a = np.asarray(accepted_a, dtype=bool)
    b = np.asarray(accepted_b, dtype=bool)
    differences = {"safe_recall": [], "fmr": []}
    for _ in range(n_boot):
        sampled = rng.choice(len(names), size=len(names), replace=True)
        idx = np.concatenate([grouped[names[i]] for i in sampled])
        ma = decision_metrics(safe[idx].tolist(), a[idx].tolist())
        mb = decision_metrics(safe[idx].tolist(), b[idx].tolist())
        for key in differences:
            if ma[key] is not None and mb[key] is not None:
                differences[key].append(mb[key] - ma[key])
    result = {"n_boot": n_boot, "n_clusters": len(names), "seed": seed,
              "convention": "accepted_b_minus_accepted_a"}
    for key, values in differences.items():
        if values:
            result[key] = {"mean_difference": float(np.mean(values)),
                           "ci95": [float(x) for x in np.percentile(values, [2.5, 97.5])],
                           "n_valid": len(values)}
        else:
            result[key] = {"mean_difference": None, "ci95": None, "n_valid": 0}
    return result


def mcnemar_exact(safe: list[bool], accepted_a: list[bool], accepted_b: list[bool]) -> dict:
    """以决策是否正确进行 McNemar 精确二项检验，并报告不一致对效应量。"""
    from scipy.stats import binomtest
    if not (len(safe) == len(accepted_a) == len(accepted_b)) or not safe:
        raise ValueError("McNemar inputs must be aligned and non-empty")
    correct_a = np.asarray(accepted_a) == np.asarray(safe)
    correct_b = np.asarray(accepted_b) == np.asarray(safe)
    n_01 = int((correct_a & ~correct_b).sum())
    n_10 = int((~correct_a & correct_b).sum())
    discordant = n_01 + n_10
    p = float(binomtest(n_10, discordant, 0.5).pvalue) if discordant else 1.0
    return {"n_01_a_correct_only": n_01, "n_10_b_correct_only": n_10,
            "n_discordant": discordant, "p_value_exact": p,
            "correct_difference_b_minus_a": (n_10 - n_01) / len(safe),
            "discordant_odds_b_over_a": (n_10 / n_01 if n_01 else (math.inf if n_10 else None))}
