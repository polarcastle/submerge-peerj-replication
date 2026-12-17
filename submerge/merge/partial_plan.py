"""rev7 E12：由 E11 逐层证据生成固定消融臂的合并掩码。"""
from __future__ import annotations

import math

ARM_NAMES = ("rev6_global", "layer_angle", "layer_residual",
             "dual_full", "dual_partial", "oracle_partial")
MEASURED_ARMS = tuple(name for name in ARM_NAMES if name != "oracle_partial")


def _complete_mask(mask: dict[int, bool], layers: list[int]) -> dict[int, bool]:
    if set(mask) != set(layers):
        raise ValueError("layer mask must cover every evidence layer exactly once")
    return {layer: bool(mask[layer]) for layer in layers}


def build_arm_masks(record: dict, configs: dict, arms=MEASURED_ARMS,
                    oracle_mask: dict[int, bool] | None = None) -> dict[str, dict[int, bool]]:
    unknown = set(arms) - set(ARM_NAMES)
    if unknown:
        raise ValueError(f"unknown E12 arms: {sorted(unknown)}")
    evidence = {int(layer): values for layer, values in record["evidence_by_layer"].items()}
    layers = sorted(evidence)
    if not layers:
        raise ValueError("E12 requires at least one evidence layer")
    rc = configs["rc_psm"]
    rev6 = configs["rev6_two_stage"]
    policy_reject = record.get("decision") == "reject_isolation_policy"
    rev6_accept = bool(record["embedding_prompt"] >= rev6["tau_embedding"]
                       and record["similarity"] >= rev6["tau_similarity"])
    dual_accept = bool(record["similarity"] >= rc["tau_s"]
                       and record["projection_residual"] <= rc["tau_rho"])
    output = {}
    for arm in arms:
        if policy_reject:
            mask = {layer: False for layer in layers}
        elif arm == "rev6_global":
            mask = {layer: rev6_accept for layer in layers}
        elif arm == "layer_angle":
            mask = {layer: evidence[layer]["similarity"] >= rc["tau_s"] for layer in layers}
        elif arm == "layer_residual":
            mask = {layer: evidence[layer]["projection_residual"] <= rc["tau_rho"]
                    for layer in layers}
        elif arm == "dual_full":
            mask = {layer: dual_accept for layer in layers}
        elif arm == "dual_partial":
            mask = {layer: bool(evidence[layer]["similarity"] >= rc["tau_s"]
                                and evidence[layer]["projection_residual"] <= rc["tau_rho"])
                    for layer in layers}
        else:
            if oracle_mask is None:
                raise ValueError("oracle_partial requires measured per-layer oracle masks")
            mask = oracle_mask
        output[arm] = _complete_mask(mask, layers)
    return output


def mask_summary(mask: dict[int, bool]) -> dict:
    merged = [layer for layer, keep in mask.items() if keep]
    return {"n_layers": len(mask), "n_merged_layers": len(merged),
            "merged_layers": merged, "merge_fraction": len(merged) / max(len(mask), 1)}


def oracle_mask_from_interventions(rows: list[dict], layers: list[int],
                                   quality_budget: float = 0.02,
                                   total_quality_budget: float = 0.05) -> dict[int, bool]:
    if not (math.isfinite(quality_budget) and math.isfinite(total_quality_budget)
            and quality_budget >= 0 and total_quality_budget >= 0):
        raise ValueError("oracle quality budgets must be finite and non-negative")
    by_layer = {}
    for row in rows:
        layer = int(row["layer"])
        if layer in by_layer:
            raise ValueError("duplicate oracle intervention for one layer")
        by_layer[layer] = row
    if set(by_layer) != set(layers):
        raise ValueError("oracle interventions must cover every layer exactly once")
    mask = {}
    for layer in layers:
        row = by_layer[layer]
        if row.get("status") == "policy_rejected":
            mask[layer] = False
            continue
        if row.get("status") != "e12_single_layer_intervention":
            raise ValueError("oracle requires measured single-layer interventions")
        quality_svd = float(row["quality_svd_only"])
        quality_merge = float(row["quality_vs_fullkv"])
        if not (math.isfinite(quality_svd) and math.isfinite(quality_merge)):
            raise ValueError("oracle quality values must be finite")
        safe = bool(quality_svd - quality_merge <= quality_budget
                    and 1.0 - quality_merge <= total_quality_budget)
        if "safe_layer" in row and bool(row["safe_layer"]) != safe:
            raise ValueError("recorded safe_layer disagrees with the frozen quality rule")
        mask[layer] = safe
    return mask
