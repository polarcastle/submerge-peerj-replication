#!/usr/bin/env python
"""分析 E12 单层 oracle 覆盖率、双质量门槛归因及 dual_partial 掩码差异。"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _gate_attribution(rows: list[dict], quality_budget: float,
                      total_quality_budget: float) -> dict:
    measured = [r for r in rows if r["status"] == "e12_single_layer_intervention"]
    merge_ok = [r for r in measured if r["merge_induced_loss"] <= quality_budget]
    total_ok = [r for r in measured if r["total_loss_vs_fullkv"] <= total_quality_budget]
    svd_viable = [r for r in measured if r["quality_svd_only"] >= 1.0 - total_quality_budget]
    return {
        "quality_budget": quality_budget, "total_quality_budget": total_quality_budget,
        "n_measured": len(measured),
        "n_policy_rejected": sum(r["status"] == "policy_rejected" for r in rows),
        "n_merge_ok": len(merge_ok), "n_total_ok": len(total_ok),
        "n_safe": sum(r["merge_induced_loss"] <= quality_budget
                      and r["total_loss_vs_fullkv"] <= total_quality_budget for r in measured),
        "n_merge_ok_total_exceeds": sum(r["merge_induced_loss"] <= quality_budget
                                        and r["total_loss_vs_fullkv"] > total_quality_budget
                                        for r in measured),
        "n_merge_exceeds_total_ok": sum(r["merge_induced_loss"] > quality_budget
                                        and r["total_loss_vs_fullkv"] <= total_quality_budget
                                        for r in measured),
        "n_both_exceeds": sum(r["merge_induced_loss"] > quality_budget
                              and r["total_loss_vs_fullkv"] > total_quality_budget
                              for r in measured),
        "n_svd_below_total_floor": len(measured) - len(svd_viable),
        "svd_viable_subset": {
            "n": len(svd_viable),
            "n_safe": sum(r["merge_induced_loss"] <= quality_budget
                          and r["total_loss_vs_fullkv"] <= total_quality_budget
                          for r in svd_viable),
            "n_merge_exceeds": sum(r["merge_induced_loss"] > quality_budget
                                   for r in svd_viable),
            "n_merge_ok_total_exceeds": sum(r["merge_induced_loss"] <= quality_budget
                                             and r["total_loss_vs_fullkv"] > total_quality_budget
                                             for r in svd_viable),
        },
        "semantics": "single-layer gate attribution, not joint-layer safety or deployable merge coverage",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle_dir", default="results_rev7/e12_oracle_development")
    parser.add_argument("--plans", default="results_rev7/e12_partial_development/plans.jsonl")
    parser.add_argument("--out", default=None)
    parser.add_argument("--require_complete", action="store_true")
    args = parser.parse_args()
    oracle_dir = Path(args.oracle_dir)
    status = json.loads((oracle_dir / "summary.json").read_text())
    if args.require_complete and status["status"] != "e12_oracle_complete":
        raise SystemExit(f"oracle is incomplete: {status['status']}")
    interventions = _read_jsonl(oracle_dir / "oracle_interventions.jsonl")
    masks = {r["pair_id"]: {int(layer): bool(keep) for layer, keep in r["layer_mask"].items()}
             for r in _read_jsonl(oracle_dir / "oracle_masks.jsonl")}
    plans = {r["pair_id"]: r for r in _read_jsonl(Path(args.plans))}
    layers = sorted({int(r["layer"]) for r in interventions})
    by_layer = []
    for layer in layers:
        rows = [r for r in interventions if int(r["layer"]) == layer]
        measured = [r for r in rows if r["status"] == "e12_single_layer_intervention"]
        by_layer.append({
            "layer": layer, "n": len(rows), "n_measured": len(measured),
            "n_policy_rejected": sum(r["status"] == "policy_rejected" for r in rows),
            "n_safe": sum(bool(r.get("safe_layer")) for r in rows),
            "safe_rate": sum(bool(r.get("safe_layer")) for r in rows) / len(rows) if rows else None,
            "safe_rate_measured": sum(bool(r.get("safe_layer")) for r in measured) / len(measured)
                                  if measured else None,
        })
    comparisons = []
    for pair_id, mask in sorted(masks.items()):
        if pair_id not in plans:
            raise ValueError(f"oracle pair missing from plans: {pair_id}")
        dual = {int(layer): bool(keep)
                for layer, keep in plans[pair_id]["masks"]["dual_partial"].items()}
        if set(dual) != set(mask):
            raise ValueError(f"oracle/plan layer mismatch: {pair_id}")
        oracle_true = sum(mask.values())
        dual_true = sum(dual.values())
        both = sum(mask[layer] and dual[layer] for layer in mask)
        dual_only = sum(dual[layer] and not mask[layer] for layer in mask)
        oracle_only = sum(mask[layer] and not dual[layer] for layer in mask)
        comparisons.append({"pair_id": pair_id, "n_oracle_true": oracle_true,
                            "n_dual_true": dual_true, "n_intersection": both,
                            "n_dual_only": dual_only, "n_oracle_only": oracle_only,
                            "exact_match": mask == dual})
    out = Path(args.out) if args.out else oracle_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "by_layer.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(by_layer[0]))
        writer.writeheader()
        writer.writerows(by_layer)
    with (out / "mask_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(comparisons[0]) if comparisons else ["pair_id"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparisons)
    summary = {
        "status": "oracle_analysis_complete" if status["status"] == "e12_oracle_complete"
                  else "oracle_analysis_snapshot",
        "oracle_status": status["status"],
        "n_interventions": len(interventions), "n_complete_masks": len(masks),
        "n_safe_interventions": sum(bool(r.get("safe_layer")) for r in interventions),
        "n_policy_rejected_interventions": sum(r["status"] == "policy_rejected" for r in interventions),
        "gate_attribution": _gate_attribution(
            interventions, float(status["quality_budget"]), float(status["total_quality_budget"])),
        "by_layer": by_layer,
        "mask_comparison": {
            "n_pairs": len(comparisons),
            "exact_match_pairs": sum(r["exact_match"] for r in comparisons),
            "oracle_true_layers": sum(r["n_oracle_true"] for r in comparisons),
            "dual_true_layers": sum(r["n_dual_true"] for r in comparisons),
            "intersection_layers": sum(r["n_intersection"] for r in comparisons),
            "dual_only_layers": sum(r["n_dual_only"] for r in comparisons),
            "oracle_only_layers": sum(r["n_oracle_only"] for r in comparisons),
            "semantics": "dual_only/oracle_only are mask differences, not proof of global layer-combination optimality",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
