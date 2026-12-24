#!/usr/bin/env python
"""Audit six held-out pairs across independent, fixed-aligned and allocated PD arms."""
import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import numpy as np

INTERVAL_METHOD = {
    "name": "cluster_percentile_bootstrap",
    "resampling_unit": "prompt_pair_cluster",
    "resamples": 10000,
    "seed": 20261224,
    "quantiles": [0.025, 0.975],
    "quantile_interpolation": "linear",
    "scope": "exploratory_descriptive_six_cluster_resampling"}


def agreement(actual, expected):
    return sum(a == b for a, b in zip(actual, expected)) / max(len(actual), len(expected), 1)


def interval(values, seed=20261224, resamples=10000):
    rng = random.Random(seed)
    means = [statistics.fmean(values[rng.randrange(len(values))]
                              for _ in range(len(values))) for _ in range(resamples)]
    return [float(value) for value in np.percentile(means, [2.5, 97.5], method="linear")]


def run(root: Path, out: Path, protocol_dir: str = "pd_protocols_v2",
        run_suffix: str = "_v3") -> dict:
    analysis = json.loads((root / "holdout_analysis.json").read_text())
    pairs = []
    all_timings = {name: {"ttft": [], "tpot": []} for name in
                   ("independent", "aligned_fixed", "aligned_allocated")}
    for pair in analysis["pairs"]:
        index = pair["pair_index"]
        plan_path = root / "plans" / f"pair_{index}.json"
        if hashlib.sha256(plan_path.read_bytes()).hexdigest() != pair["plan_sha256"]:
            raise ValueError(f"plan hash mismatch: {index}")
        plan = json.loads(plan_path.read_text())
        native_rows = [json.loads(line) for line in
                       (root / f"native_{index}" / "records.jsonl").read_text().splitlines()]
        native = [row["output_token_ids"] for row in native_rows]
        arms = {}
        for name in ("independent", "aligned_fixed", "aligned_allocated"):
            arm_root = root / f"pd_{name}_{index}{run_suffix}"
            state = json.loads((arm_root / "run_state.json").read_text())
            protocol_path = root / protocol_dir / f"{name}_{index}.json"
            protocol = json.loads(protocol_path.read_text())
            if state["protocol_sha256"] != hashlib.sha256(protocol_path.read_bytes()).hexdigest():
                raise ValueError(f"protocol hash mismatch: {name}/{index}")
            protocol_eta_matches_plan = None
            if name == "aligned_allocated":
                expected_full = plan["layer_eta"]
                expected_admitted = {str(layer): expected_full[str(layer)]
                                     for layer in plan["admitted_layers"]}
                protocol_eta_matches_plan = (
                    protocol.get("cohort_eta_by_layer") == expected_full
                    and plan["allocated_layer_eta"] == expected_admitted
                    and protocol.get("rate_plan_sha256") == pair["plan_sha256"])
                if not protocol_eta_matches_plan:
                    raise ValueError(f"allocated eta map differs from frozen full plan: {index}")
            outputs = state.get("decode_output_token_ids")
            records = [json.loads((arm_root / f"decode_record_{i}.json").read_text()) for i in (0, 1)]
            native_scores = [agreement(actual, expected) for actual, expected in zip(outputs, native)]
            native_exact = [sum(a == b for a, b in zip(actual, expected))
                            for actual, expected in zip(outputs, native)]
            logical = state["packed_cohort_state"]
            merged = logical["merged_member_layers"]
            mapping_checks = []
            for shadow in (arm_root / "consumer" / "shadow").glob("block_*/layer_*.json"):
                layer = json.loads(shadow.read_text())["layer"]
                if layer["merge"] and layer["merge"].get("alignment_summary") is not None:
                    mapping_checks.append(layer["merge"]["alignment_summary"]["mapping_sha256"]
                                          == plan["mapping_summary"]["mapping_sha256"])
                    if layer["rank_k"] != 160 or layer["rank_v"] != 224:
                        raise ValueError("holdout rank mismatch")
            arms[name] = {"native_agreement": native_scores,
                "native_exact_tokens": native_exact,
                "native_pair_pass": all(score >= 0.90 for score in native_scores),
                "total_payload_bytes": state["total_pd_payload_bytes"],
                "logical_master_bytes": logical["logical_master_bytes"],
                "logical_member_bytes": logical["logical_member_bytes"],
                "logical_total_bytes": logical["logical_total_bytes"],
                "merged_layers": merged, "fallback_layers": logical["fallback_layers"],
                "consumer_prefill_avoided": state["packed_cohort_consumer_audit"]["checks"]["consumer_prefill_avoided"],
                "dense_reference_released": state["packed_cohort_consumer_audit"]["checks"]["dense_reference_released"],
                "mapping_hash_matches_plan": all(mapping_checks),
                "protocol_eta_matches_frozen_full_plan": protocol_eta_matches_plan,
                "gpu_after_mib": state["gpu_memory_after_mib"]}
            for record in records:
                all_timings[name]["ttft"].append(record["ttft_ms"])
                all_timings[name]["tpot"].append(record["tpot_ms"])
        for name in ("aligned_fixed", "aligned_allocated"):
            if arms[name]["merged_layers"] != plan["admitted_layers"]:
                raise ValueError(f"online gate differs from plan: {index}/{name}")
        independent_outputs = json.loads((root / f"pd_independent_{index}{run_suffix}" / "run_state.json").read_text())["decode_output_token_ids"]
        for name in ("aligned_fixed", "aligned_allocated"):
            state_outputs = json.loads((root / f"pd_{name}_{index}{run_suffix}" / "run_state.json").read_text())["decode_output_token_ids"]
            arms[name]["independent_agreement"] = [agreement(a, b) for a, b in zip(state_outputs, independent_outputs)]
        pairs.append({"pair_index": index, "topic": pair["topic"], "arms": arms,
            "allocated_protocol_eta_matches_plan":
                arms["aligned_allocated"]["protocol_eta_matches_frozen_full_plan"],
            "allocated_vs_fixed_member_saving_fraction":
                (arms["aligned_fixed"]["logical_member_bytes"] - arms["aligned_allocated"]["logical_member_bytes"])
                / arms["aligned_fixed"]["logical_member_bytes"],
            "allocated_vs_independent_payload_saving_fraction":
                (arms["independent"]["total_payload_bytes"] - arms["aligned_allocated"]["total_payload_bytes"])
                / arms["independent"]["total_payload_bytes"]})
    timings = {name: {"ttft_ms_mean": statistics.fmean(values["ttft"]),
        "ttft_ms_sample_sd": statistics.stdev(values["ttft"]),
        "tpot_ms_mean": statistics.fmean(values["tpot"]),
        "tpot_ms_sample_sd": statistics.stdev(values["tpot"]),
        "n_request_observations": len(values["tpot"])} for name, values in all_timings.items()}
    mechanics = all(row["consumer_prefill_avoided"] and row["dense_reference_released"]
                    and row["mapping_hash_matches_plan"] and row["gpu_after_mib"] <= 64
                    for pair in pairs for row in pair["arms"].values()) \
        and all(pair["allocated_protocol_eta_matches_plan"] for pair in pairs)
    savings = [pair["allocated_vs_independent_payload_saving_fraction"] for pair in pairs]
    online_savings = [pair["allocated_vs_fixed_member_saving_fraction"] for pair in pairs]
    quality = {}
    for name in ("independent", "aligned_fixed", "aligned_allocated"):
        cluster_means = [statistics.fmean(pair["arms"][name]["native_agreement"]) for pair in pairs]
        quality[name] = {"mean_native_agreement": statistics.fmean(cluster_means),
            "mean_native_agreement_cluster_95_interval": interval(cluster_means),
            "pairs_passing_0.90": sum(pair["arms"][name]["native_pair_pass"] for pair in pairs),
            "pair_pass_cluster_95_interval": interval([
                float(pair["arms"][name]["native_pair_pass"]) for pair in pairs])}
    return {"status": "submerge_next_holdout_pd_mechanics_pass" if mechanics
            else "submerge_next_holdout_pd_mechanics_failed",
        "n_pairs": 6, "n_document_clusters": 6, "pairs": pairs, "timing_descriptive": timings,
        "native_quality_by_arm": quality,
        "interval_method": INTERVAL_METHOD,
        "all_allocated_protocol_eta_match_plan": all(pair["allocated_protocol_eta_matches_plan"]
                                                       for pair in pairs),
        "allocated_payload_saving_cluster_95_interval": interval(savings),
        "allocated_vs_fixed_online_member_saving_cluster_95_interval": interval(online_savings),
        "all_pairs_native_quality_pass": all(row["native_pair_pass"] for pair in pairs
                                             for row in pair["arms"].values()),
        "prompt_level_not_process_level_inference": True,
        "physical_allocator_saving_claimed": False, "production_performance_claimed": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout_dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = run(Path(args.holdout_dir), Path(args.out))
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
