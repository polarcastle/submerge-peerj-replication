"""Paired CourseQA quality, logical-byte and decision statistics."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .criterion_metrics import mcnemar_exact, paired_cluster_bootstrap
from .paired_numeric import paired_numeric_bootstrap
from .eta_sweep import token_f1, wilson_ci


def _finite(value, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def build_paired_rows(records_by_arm: dict[str, list[dict]]) -> list[dict]:
    required = ("fullkv", "svd_only", "submerge")
    if any(name not in records_by_arm for name in required):
        raise ValueError("FullKV, independent SVD and SubMerge arms are required")
    indexed = {}
    for arm, records in records_by_arm.items():
        by_id = {}
        for record in records:
            sample_id = record["sample_id"]
            if sample_id in by_id:
                raise ValueError(f"duplicate {arm} sample: {sample_id}")
            by_id[sample_id] = record
        indexed[arm] = by_id
    sample_ids = set(indexed["fullkv"])
    if any(set(indexed[arm]) != sample_ids for arm in required):
        raise ValueError("quality arms have different sample IDs")
    rows = []
    for sample_id in sorted(sample_ids):
        base = indexed["fullkv"][sample_id]
        svd = indexed["svd_only"][sample_id]
        merged = indexed["submerge"][sample_id]
        selected = [base, svd, merged] + [indexed[arm][sample_id] for arm in sorted(indexed)
                                          if arm not in required and sample_id in indexed[arm]]
        if any(record["prompt_sha256"] != base["prompt_sha256"] \
               or record["prompt_tokens"] != base["prompt_tokens"] for record in selected):
            raise ValueError(f"prompt protocol differs for {sample_id}")
        source_groups = list(base["source_group_ids"])
        if any(list(record["source_group_ids"]) != source_groups for record in selected):
            raise ValueError(f"source groups differ for {sample_id}")
        row = {
            "pair_id": sample_id, "sample_id": sample_id, "question_id": base["question_id"],
            "course_id": base["course_id"], "split": base["split"],
            "question_type": base["question_type"], "difficulty": base["difficulty"],
            "length_target": base["length_target"], "source_group_ids": source_groups,
            "fullkv_score": _finite(base["task_score"], "FullKV score"),
            "svd_score": _finite(svd["task_score"], "SVD score"),
            "submerge_score": _finite(merged["task_score"], "SubMerge score"),
            "independent_bytes": _finite(svd["req_bytes"], "independent bytes"),
            "submerge_bytes": _finite(merged["req_bytes"], "SubMerge bytes"),
            "fullkv_bytes": _finite(base["req_bytes"], "FullKV bytes"),
            "submerge_exact_vs_svd": merged["output_token_ids"] == svd["output_token_ids"],
            "submerge_exact_vs_fullkv": merged["output_token_ids"] == base["output_token_ids"],
            "svd_exact_vs_fullkv": svd["output_token_ids"] == base["output_token_ids"],
            "submerge_token_f1_vs_svd": token_f1(merged["output_text"], svd["output_text"]),
            "submerge_token_f1_vs_fullkv": token_f1(merged["output_text"], base["output_text"]),
            "svd_token_f1_vs_fullkv": token_f1(svd["output_text"], base["output_text"]),
        }
        for arm in sorted(indexed):
            if arm in required:
                continue
            if sample_id not in indexed[arm]:
                raise ValueError(f"optional arm {arm} lacks {sample_id}")
            row[f"{arm}_score"] = _finite(indexed[arm][sample_id]["task_score"], f"{arm} score")
            row[f"{arm}_bytes"] = _finite(indexed[arm][sample_id]["req_bytes"], f"{arm} bytes")
            row[f"{arm}_token_f1_vs_fullkv"] = token_f1(
                indexed[arm][sample_id]["output_text"], base["output_text"])
        rows.append(row)
    if not rows:
        raise ValueError("no paired CourseQA rows")
    return rows


def paired_summary(rows: list[dict], *, n_boot: int = 2000, seed: int = 42,
                   noninferiority_margin: float = 0.02) -> dict:
    if n_boot < 1 or noninferiority_margin < 0:
        raise ValueError("invalid bootstrap count or non-inferiority margin")
    quality = paired_numeric_bootstrap(rows, "svd_score", "submerge_score",
                                       statistic="difference", n_boot=n_boot, seed=seed)
    ratio = paired_numeric_bootstrap(rows, "independent_bytes", "submerge_bytes",
                                     statistic="ratio", n_boot=n_boot, seed=seed)
    full_quality = paired_numeric_bootstrap(rows, "fullkv_score", "submerge_score",
                                            statistic="difference", n_boot=n_boot, seed=seed)
    saving = {"observed": 1.0 - ratio["observed"],
              "ci95": [1.0 - ratio["ci95"][1], 1.0 - ratio["ci95"][0]],
              "n_boot": n_boot, "seed": seed, "n_clusters": ratio["n_clusters"],
              "convention": "one_minus_sum_submerge_over_sum_independent"}
    result = {
        "n_samples": len(rows), "n_boot": n_boot, "seed": seed,
        "submerge_minus_svd_qa_f1": quality,
        "submerge_minus_fullkv_qa_f1": full_quality,
        "logical_saving_vs_svd": saving,
        "noninferiority_margin": noninferiority_margin,
        "noninferiority_pass": quality["ci95"][0] > -noninferiority_margin,
        "logical_saving_pass": saving["ci95"][0] > 0.0,
        "output_agreement_threshold": 0.90,
        "output_agreement_gate_pass": min(row["submerge_token_f1_vs_svd"] for row in rows) >= 0.90,
        "exact_token_match_vs_svd": sum(row["submerge_exact_vs_svd"] for row in rows) / len(rows),
        "exact_token_match_vs_fullkv": sum(row["submerge_exact_vs_fullkv"] for row in rows) / len(rows),
        "mean_scores": {name: float(np.mean([row[f"{name}_score"] for row in rows]))
                        for name in sorted({key[:-6] for key in rows[0] if key.endswith("_score")})},
    }
    return result


def stratified_summary(rows: list[dict], fields: tuple[str, ...] = (
        "course_id", "question_type", "difficulty", "length_target")) -> dict:
    output = {}
    for field in fields:
        grouped = defaultdict(list)
        for row in rows:
            grouped[str(row[field])].append(row)
        output[field] = {}
        for value, selected in sorted(grouped.items()):
            output[field][value] = {
                "n": len(selected),
                "submerge_minus_svd_qa_f1": float(np.mean(
                    [row["submerge_score"] - row["svd_score"] for row in selected])),
                "submerge_minus_fullkv_qa_f1": float(np.mean(
                    [row["submerge_score"] - row["fullkv_score"] for row in selected])),
                "logical_saving_vs_svd": 1.0 - sum(row["submerge_bytes"] for row in selected) /
                    sum(row["independent_bytes"] for row in selected),
                "min_token_f1_vs_svd": min(row["submerge_token_f1_vs_svd"] for row in selected),
            }
    return output


def wilson_interval(events: int, total: int) -> dict:
    if not 0 <= events <= total:
        raise ValueError("events must be between zero and total")
    if total == 0:
        return {"events": events, "total": total, "rate": None, "wilson95": None}
    low, high = wilson_ci(events, total)
    return {"events": events, "total": total, "rate": events / total,
            "wilson95": [float(low), float(high)]}


def decision_comparison(records: list[dict], decisions_a: list[bool], decisions_b: list[bool],
                        *, n_boot: int = 2000, seed: int = 42) -> dict:
    output = paired_cluster_bootstrap(records, decisions_a, decisions_b, n_boot=n_boot, seed=seed)
    output["mcnemar_exact"] = mcnemar_exact(records, decisions_a, decisions_b)
    return output


def holm_adjust(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() \
            or np.any(values < 0) or np.any(values > 1):
        raise ValueError("p-values must be finite values in [0,1]")
    n = len(values)
    order = np.argsort(values)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (n - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def optimization_gates(comparison: dict, control_records: list[dict],
                       arm_summaries: dict[str, dict], *, peak_limit_mib: int = 14336) -> dict:
    primary = comparison.get("primary", {})
    expected_arms = ("fullkv", "svd_only", "submerge", "merge_reference", "kivi2", "kivi4")
    complete = all(arm_summaries.get(arm, {}).get("status") == "course_qa_quality_arm_complete"
                   and arm_summaries[arm].get("n_samples") == comparison.get("n_samples")
                   and arm_summaries[arm].get("test_tuning_allowed") is False
                   for arm in expected_arms)
    peaks = [arm_summaries[arm].get("gpu_memory_used_mib_max") for arm in expected_arms
             if arm in arm_summaries]
    peaks = [_finite(value, "whole-card peak") for value in peaks if value is not None]
    cross_document = [row for row in control_records if row.get("pair_type") == "C8_unrelated_document"]
    cross_tenant = [row for row in control_records if row.get("pair_type") == "C6_cross_tenant"
                    and not row.get("is_master", False)]
    controls_pass = bool(cross_document and cross_tenant) \
        and all(not row["merge_hit"] for row in control_records) \
        and all(row["policy_reject"] for row in cross_tenant)
    gates = {
        "all_six_arms_complete": complete,
        "logical_saving_ci_above_zero": primary.get("logical_saving_pass") is True,
        "quality_noninferiority": primary.get("noninferiority_pass") is True,
        "output_agreement": primary.get("output_agreement_gate_pass") is True,
        "negative_controls": controls_pass,
        "whole_card_memory": bool(peaks) and max(peaks) <= peak_limit_mib,
    }
    return {"improvement_gate_pass": all(gates.values()), "gates": gates,
            "n_control_records": len(control_records),
            "whole_card_peak_mib_max": max(peaks) if peaks else None,
            "formal_claim_allowed": False,
            "physical_memory_saving_claimed": False}
