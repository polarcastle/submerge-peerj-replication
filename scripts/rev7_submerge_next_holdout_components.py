#!/usr/bin/env python
"""Decompose actual online packed-cohort bytes into shared and fallback layers."""
import argparse
import hashlib
import json
from pathlib import Path

from submerge.eval.pd_cohort_state import unpack_cohort_bundle

ARMS = ("independent", "aligned_fixed", "aligned_allocated")


def run(root: Path) -> dict:
    analysis = json.loads((root / "holdout_pd_analysis.json").read_text())
    pairs = []
    for pair in analysis["pairs"]:
        index = pair["pair_index"]
        plan = json.loads((root / "plans" / f"pair_{index}.json").read_text())
        arms = {}
        for arm in ARMS:
            arm_root = root / f"pd_{arm}_{index}_v3"
            state = json.loads((arm_root / "run_state.json").read_text())
            payload_path = arm_root / "packed_cohort_payload.bin"
            payload = payload_path.read_bytes()
            payload_sha256 = hashlib.sha256(payload).hexdigest()
            if payload_sha256 != state["compressed_control_channel"]["sha256"]:
                raise ValueError(f"packed payload hash mismatch: {arm}/{index}")
            header, layers = unpack_cohort_bundle(payload)
            records = []
            for layer_idx in sorted(layers):
                layer = layers[layer_idx]
                mode = layer.metadata["layer_mode"]
                if mode not in ("shared_key_subspace", "independent_svd_fallback"):
                    raise ValueError(f"unknown layer mode: {mode}")
                records.append({"layer_idx": layer_idx, "layer_mode": mode,
                                "member_bytes": int(layer.metadata["member_bytes"]),
                                "master_bytes": int(layer.metadata["master_bytes"]),
                                "stored_tensor_bytes": int(layer.stored_tensor_bytes())})
            admitted = [row for row in records if row["layer_mode"] == "shared_key_subspace"]
            fallback = [row for row in records if row["layer_mode"] == "independent_svd_fallback"]
            logical = state["packed_cohort_state"]
            if [row["layer_idx"] for row in admitted] != sorted(logical["merged_member_layers"]):
                raise ValueError(f"shared layers differ from run state: {arm}/{index}")
            if [row["layer_idx"] for row in fallback] != sorted(logical["fallback_layers"]):
                raise ValueError(f"fallback layers differ from run state: {arm}/{index}")
            member_bytes = sum(row["member_bytes"] for row in records)
            master_bytes = sum(row["master_bytes"] for row in records)
            if member_bytes != logical["logical_member_bytes"]:
                raise ValueError(f"member-byte reconciliation failed: {arm}/{index}")
            if master_bytes != logical["logical_master_bytes"]:
                raise ValueError(f"master-byte reconciliation failed: {arm}/{index}")
            if member_bytes + master_bytes != logical["logical_total_bytes"]:
                raise ValueError(f"total-byte reconciliation failed: {arm}/{index}")
            arms[arm] = {"payload_sha256": payload_sha256,
                         "admitted_member_bytes": sum(row["member_bytes"] for row in admitted),
                         "fallback_member_bytes": sum(row["member_bytes"] for row in fallback),
                         "total_member_bytes": member_bytes,
                         "total_master_bytes": master_bytes,
                         "total_logical_bytes": member_bytes + master_bytes,
                         "n_admitted_layers": len(admitted), "n_fallback_layers": len(fallback),
                         "layers": records}
        pairs.append({"pair_index": index, "topic": pair["topic"], "arms": arms,
                      "offline_admitted_budget_bytes": plan["admitted_budget_bytes"],
                      "offline_admitted_allocated_bytes": plan["admitted_allocated_bytes"],
                      "offline_within_admitted_budget": plan["within_admitted_budget"],
                      "online_allocated_admitted_within_offline_budget":
                          arms["aligned_allocated"]["admitted_member_bytes"] <= plan["admitted_budget_bytes"]})
    totals = {arm: {key: sum(pair["arms"][arm][key] for pair in pairs)
                    for key in ("admitted_member_bytes", "fallback_member_bytes",
                                "total_member_bytes", "total_master_bytes", "total_logical_bytes")}
              for arm in ARMS}
    fixed = totals["aligned_fixed"]["total_member_bytes"]
    allocated = totals["aligned_allocated"]["total_member_bytes"]
    return {"status": "submerge_next_holdout_components_pass",
            "source": "actual_online_packed_cohort_payload.bin",
            "accounting_scope": "member_bytes_by_actual_layer_mode; offline admitted-only planning cap is neither an online nor total-member cap",
            "n_pairs": len(pairs), "pairs": pairs, "aggregate_by_arm": totals,
            "n_pairs_online_allocated_within_offline_budget":
                sum(pair["online_allocated_admitted_within_offline_budget"] for pair in pairs),
            "allocated_vs_fixed_online_member_saving_bytes": fixed - allocated,
            "allocated_vs_fixed_online_member_saving_fraction": (fixed - allocated) / fixed}


def verify_packaged(root: Path) -> dict:
    recorded = json.loads((root / "holdout_component_analysis.json").read_text())
    analysis = json.loads((root / "holdout_pd_analysis.json").read_text())
    if recorded["n_pairs"] != len(analysis["pairs"]):
        raise ValueError("component-analysis pair count mismatch")
    totals = {arm: {key: 0 for key in ("admitted_member_bytes", "fallback_member_bytes",
                                      "total_member_bytes", "total_master_bytes", "total_logical_bytes")}
              for arm in ARMS}
    for pair, analysis_pair in zip(recorded["pairs"], analysis["pairs"]):
        index = pair["pair_index"]
        if index != analysis_pair["pair_index"]:
            raise ValueError("component-analysis pair order mismatch")
        plan = json.loads((root / "plans" / f"pair_{index}.json").read_text())
        if pair["offline_admitted_budget_bytes"] != plan["admitted_budget_bytes"] \
                or pair["offline_admitted_allocated_bytes"] != plan["admitted_allocated_bytes"] \
                or pair["offline_within_admitted_budget"] != plan["within_admitted_budget"]:
            raise ValueError(f"offline budget fields mismatch: {index}")
        online_within = pair["arms"]["aligned_allocated"]["admitted_member_bytes"] <= plan["admitted_budget_bytes"]
        if pair["online_allocated_admitted_within_offline_budget"] != online_within:
            raise ValueError(f"online/offline budget comparison mismatch: {index}")
        for arm in ARMS:
            row = pair["arms"][arm]
            state = json.loads((root / f"pd_{arm}_{index}_v3" / "run_state.json").read_text())
            logical = state["packed_cohort_state"]
            if row["payload_sha256"] != state["compressed_control_channel"]["sha256"]:
                raise ValueError(f"recorded payload hash mismatch: {arm}/{index}")
            layers = row["layers"]
            admitted = [layer for layer in layers if layer["layer_mode"] == "shared_key_subspace"]
            fallback = [layer for layer in layers if layer["layer_mode"] == "independent_svd_fallback"]
            if [layer["layer_idx"] for layer in admitted] != sorted(logical["merged_member_layers"]):
                raise ValueError(f"recorded shared layers mismatch: {arm}/{index}")
            if [layer["layer_idx"] for layer in fallback] != sorted(logical["fallback_layers"]):
                raise ValueError(f"recorded fallback layers mismatch: {arm}/{index}")
            recomputed = {
                "admitted_member_bytes": sum(layer["member_bytes"] for layer in admitted),
                "fallback_member_bytes": sum(layer["member_bytes"] for layer in fallback),
                "total_member_bytes": sum(layer["member_bytes"] for layer in layers),
                "total_master_bytes": sum(layer["master_bytes"] for layer in layers)}
            recomputed["total_logical_bytes"] = (recomputed["total_member_bytes"]
                                                   + recomputed["total_master_bytes"])
            for key, value in recomputed.items():
                if row[key] != value:
                    raise ValueError(f"component sum mismatch: {arm}/{index}/{key}")
                totals[arm][key] += value
            if row["total_member_bytes"] != logical["logical_member_bytes"] \
                    or row["total_master_bytes"] != logical["logical_master_bytes"] \
                    or row["total_logical_bytes"] != logical["logical_total_bytes"]:
                raise ValueError(f"run-state component reconciliation failed: {arm}/{index}")
    if totals != recorded["aggregate_by_arm"]:
        raise ValueError("aggregate component totals mismatch")
    fixed = totals["aligned_fixed"]["total_member_bytes"]
    allocated = totals["aligned_allocated"]["total_member_bytes"]
    if recorded["allocated_vs_fixed_online_member_saving_bytes"] != fixed - allocated:
        raise ValueError("aggregate member-byte saving mismatch")
    online_within = sum(pair["online_allocated_admitted_within_offline_budget"]
                        for pair in recorded["pairs"])
    if online_within != recorded["n_pairs_online_allocated_within_offline_budget"]:
        raise ValueError("online/offline budget aggregate mismatch")
    return {"status": "submerge_next_holdout_components_reproduction_pass",
            "aggregate_by_arm": totals,
            "n_pairs_online_allocated_within_offline_budget": online_within,
            "allocated_vs_fixed_online_member_saving_fraction": (fixed - allocated) / fixed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout_dir", required=True)
    parser.add_argument("--out")
    parser.add_argument("--verify_packaged", action="store_true")
    args = parser.parse_args()
    root = Path(args.holdout_dir)
    result = verify_packaged(root) if args.verify_packaged else run(root)
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result if args.verify_packaged else
                     {key: value for key, value in result.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
