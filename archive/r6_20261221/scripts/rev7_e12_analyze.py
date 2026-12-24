#!/usr/bin/env python
"""rev7 E12：逐臂记账、聚类配对区间与聚合 Pareto 分析。"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from submerge.analysis.paired_numeric import paired_numeric_bootstrap, paired_records

COMPARISONS = (
    ("rev6_global", "dual_partial"),
    ("dual_full", "dual_partial"),
    ("layer_angle", "dual_partial"),
    ("layer_residual", "dual_partial"),
    ("dual_partial", "oracle_partial"),
)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _prepare(rows: list[dict], plans: dict[str, dict]) -> list[dict]:
    output = []
    seen = set()
    for row in rows:
        if row.get("status") != "e12_measured_frozen_plan":
            continue
        key = (row["pair_id"], row["arm"])
        if key in seen:
            raise ValueError(f"duplicate E12 result: {key}")
        seen.add(key)
        if row["pair_id"] not in plans:
            raise ValueError(f"result pair is absent from plan: {row['pair_id']}")
        group_independent = int(row["group_total_bytes"] - row["member_stored_bytes"]
                                + row["member_independent_bytes"])
        if group_independent <= 0:
            raise ValueError(f"non-positive independent group bytes: {row['pair_id']}")
        output.append({**row, "source_group_ids": plans[row["pair_id"]]["source_group_ids"],
                       "group_independent_bytes": group_independent})
    by_pair = defaultdict(set)
    for row in output:
        by_pair[row["pair_id"]].add(row["group_independent_bytes"])
    inconsistent = {pair: values for pair, values in by_pair.items() if len(values) != 1}
    if inconsistent:
        raise ValueError(f"independent group bytes differ across arms: {list(inconsistent)[:5]}")
    return output


def _percentile(values, q) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def _metrics(rows: list[dict]) -> dict:
    member_independent = sum(r["member_independent_bytes"] for r in rows)
    member_stored = sum(r["member_stored_bytes"] for r in rows)
    group_independent = sum(r["group_independent_bytes"] for r in rows)
    group_stored = sum(r["group_total_bytes"] for r in rows)
    fractions = [float(r["member_merge_fraction"]) for r in rows]
    return {
        "n": len(rows),
        "fallback_pairs": sum(x == 0 for x in fractions),
        "partial_merge_pairs": sum(0 < x < 1 for x in fractions),
        "full_merge_pairs": sum(x == 1 for x in fractions),
        "mean_layer_merge_fraction": float(np.mean(fractions)) if fractions else None,
        "member_independent_bytes": member_independent,
        "member_stored_bytes": member_stored,
        "member_byte_saving": 1.0 - member_stored / member_independent if member_independent else None,
        "group_independent_bytes": group_independent,
        "group_total_bytes": group_stored,
        "group_byte_saving": 1.0 - group_stored / group_independent if group_independent else None,
        "mean_quality_svd_only": float(np.mean([r["quality_svd_only"] for r in rows])) if rows else None,
        "mean_quality_vs_fullkv": float(np.mean([r["quality_vs_fullkv"] for r in rows])) if rows else None,
        "mean_merge_induced_loss": float(np.mean([r["merge_induced_loss"] for r in rows])) if rows else None,
        "mean_total_loss_vs_fullkv": float(np.mean([r["total_loss_vs_fullkv"] for r in rows])) if rows else None,
        "n_safe": sum(bool(r["safe"]) for r in rows),
        "safe_rate": float(np.mean([bool(r["safe"]) for r in rows])) if rows else None,
        "mean_reconstruct_ms": float(np.mean([r["reconstruct_overhead_ms"] for r in rows])) if rows else None,
        "p95_reconstruct_ms": _percentile([r["reconstruct_overhead_ms"] for r in rows], 95),
        "mean_tpot_ms": float(np.mean([r["tpot_ms"] for r in rows])) if rows else None,
        "mean_prefill_ms": float(np.mean([r["prefill_ms"] for r in rows])) if rows else None,
        "mean_merge_ms": float(np.mean([r["merge_ms"] for r in rows])) if rows else None,
        "mean_e11_certification_ms": float(np.mean([r["e11_certification_ms"] for r in rows])) if rows else None,
        "max_peak_memory_mib": max((r["peak_memory_mib"] for r in rows if r["peak_memory_mib"] is not None),
                                   default=None),
    }


def _comparison(rows_a: list[dict], rows_b: list[dict], n_boot: int, seed: int) -> dict:
    pairs = paired_records(rows_a, rows_b)
    records = [{"pair_id": p["pair_id"], "source_group_ids": p["source_group_ids"],
                "a": p["a"], "b": p["b"]} for p in pairs]
    output = {"n_pairs": len(records)}
    fields = (
        ("member_stored_bytes", "ratio", "member_byte_ratio"),
        ("group_total_bytes", "ratio", "group_byte_ratio"),
        ("quality_vs_fullkv", "difference", "quality_difference"),
        ("merge_induced_loss", "difference", "merge_induced_loss_difference"),
        ("safe", "difference", "safe_rate_difference"),
        ("reconstruct_overhead_ms", "difference", "reconstruct_difference_ms"),
        ("tpot_ms", "difference", "tpot_difference_ms"),
    )
    for field, statistic, name in fields:
        values = [{"pair_id": r["pair_id"], "source_group_ids": r["source_group_ids"],
                   "a": r["a"][field], "b": r["b"][field]} for r in records]
        output[name] = paired_numeric_bootstrap(values, "a", "b", statistic=statistic,
                                                 n_boot=n_boot, seed=seed)
    return output


def _pareto(metrics: dict[str, dict]) -> list[str]:
    points = {}
    for arm, row in metrics.items():
        if row["n"] and row["group_independent_bytes"] and row["mean_quality_vs_fullkv"] is not None:
            points[arm] = (row["group_total_bytes"] / row["group_independent_bytes"],
                           row["mean_quality_vs_fullkv"])
    output = []
    for arm, (x, y) in points.items():
        dominated = any(other != arm and ox <= x and oy >= y and (ox < x or oy > y)
                        for other, (ox, oy) in points.items())
        if not dominated:
            output.append(arm)
    return sorted(output)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: row.get(k) for k in fields} for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans", default="results_rev7/e12_partial_development/plans.jsonl")
    parser.add_argument("--results", action="append", default=None)
    parser.add_argument("--oracle_results", default=None)
    parser.add_argument("--out_dir", default="results_rev7/e12_partial_development/analysis")
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require_complete", action="store_true")
    args = parser.parse_args()
    plan_rows = _read_jsonl(Path(args.plans))
    plans = {r["pair_id"]: r for r in plan_rows}
    if len(plans) != len(plan_rows) or not plans:
        raise ValueError("plans must be non-empty and unique")
    result_paths = [Path(x) for x in (args.results or
                    ["results_rev7/e12_partial_development/results.jsonl"])]
    if args.oracle_results:
        result_paths.append(Path(args.oracle_results))
    raw_rows = [row for path in result_paths for row in _read_jsonl(path)]
    rows = _prepare(raw_rows, plans)
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    arm_metrics = {arm: _metrics(values) for arm, values in sorted(by_arm.items())}
    complete_arms = sorted(arm for arm, values in by_arm.items()
                           if {r["pair_id"] for r in values} == set(plans))
    incomplete_arms = sorted(set(by_arm) - set(complete_arms))
    six_arm_complete = "oracle_partial" in complete_arms and len(complete_arms) >= 6
    if args.require_complete and (incomplete_arms or len(complete_arms) != len(by_arm)):
        raise SystemExit(f"incomplete arms: {incomplete_arms}")
    status = ("complete_six_arm" if six_arm_complete else
              "incomplete_snapshot" if incomplete_arms else "complete_non_oracle")
    comparisons = []
    for a, b in COMPARISONS:
        if a not in by_arm or b not in by_arm:
            continue
        comparisons.append({"arm_a": a, "arm_b": b,
                            **_comparison(by_arm[a], by_arm[b], args.n_boot, args.seed)})
    by_type = defaultdict(list)
    for row in rows:
        by_type[(row["pair_type"], row["arm"])].append(row)
    type_metrics = [{"pair_type": pair_type, "arm": arm, **_metrics(values)}
                    for (pair_type, arm), values in sorted(by_type.items())]
    layer_rows = []
    for arm, values in sorted(by_arm.items()):
        layers = sorted({int(layer) for r in values for layer in r["layer_mask"]})
        for layer in layers:
            layer_rows.append({"arm": arm, "layer": layer, "n": len(values),
                               "merge_count": sum(bool(r["layer_mask"][str(layer)]) for r in values),
                               "merge_rate": float(np.mean([bool(r["layer_mask"][str(layer)])
                                                            for r in values]))})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metric_fields = ["arm"] + list(next(iter(arm_metrics.values()))) if arm_metrics else ["arm", "n"]
    _write_csv(out / "arm_metrics.csv",
               [{"arm": arm, **row} for arm, row in arm_metrics.items()], metric_fields)
    type_fields = ["pair_type", "arm"] + list(next(iter(arm_metrics.values()))) if arm_metrics else ["pair_type", "arm", "n"]
    _write_csv(out / "metrics_by_type.csv", type_metrics, type_fields)
    _write_csv(out / "layer_mask_stats.csv", layer_rows, ["arm", "layer", "n", "merge_count", "merge_rate"])
    summary = {
        "status": status, "n_pairs_in_plan": len(plans), "n_results": len(rows),
        "arms": sorted(by_arm), "complete_arms": complete_arms, "incomplete_arms": incomplete_arms,
        "result_counts_by_arm": {arm: len(values) for arm, values in sorted(by_arm.items())},
        "six_arm_complete": six_arm_complete,
        "claim_scope": ("six-arm paired analysis" if six_arm_complete else
                        "partial/non-oracle analysis only; no six-arm or Pareto superiority claim"),
        "arm_metrics": arm_metrics, "aggregate_pareto_arms": _pareto(arm_metrics),
        "comparisons": comparisons,
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in result_paths},
        "n_boot": args.n_boot, "seed": args.seed,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": status, "n_results": len(rows), "complete_arms": complete_arms,
                      "incomplete_arms": incomplete_arms,
                      "aggregate_pareto_arms": summary["aggregate_pareto_arms"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
