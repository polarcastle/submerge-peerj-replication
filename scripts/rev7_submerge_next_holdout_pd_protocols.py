#!/usr/bin/env python
"""Freeze per-pair independent and policy-gated aligned PD protocols."""
import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout_dir", required=True)
    parser.add_argument("--analysis", required=True)
    args = parser.parse_args()
    root = Path(args.holdout_dir)
    analysis = json.loads(Path(args.analysis).read_text())
    out = root / "pd_protocols"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite PD protocols: {out}")
    out.mkdir()
    for pair in analysis["pairs"]:
        index = pair["pair_index"]
        spec_path = root / f"pair_{index}_{pair['topic']}.json"
        spec = json.loads(spec_path.read_text())
        spec_sha = hashlib.sha256(spec_path.read_bytes()).hexdigest()
        native_path = root / f"native_{index}" / "records.jsonl"
        native = [json.loads(line) for line in native_path.read_text().splitlines()]
        counts = [row["prompt_tokens"] for row in native]
        base = {"status": "frozen_before_inference", "frozen_on": "2026-12-24",
            "allow_concurrent_p_d": True,
            "workspace": "/home/msi/llm_svd/dist/SubMerge_PD_replication",
            "model": "/home/msi/models/Qwen3.5-4B-FP8",
            "representation": "packed_submerge_cohort", "rank_k": 160, "rank_v": 224,
            "kv_cache_dtype": "auto", "enable_prefix_caching": False,
            "kv_cache_memory_bytes": 268435456, "max_model_len": 2048,
            "gpu_memory_utilization": 0.45, "max_memory_before_peer_mib": 7600,
            "max_tokens": 8, "prompt_spec": str(spec_path), "prompt_spec_sha256": spec_sha,
            "prompt_token_counts": counts, "connector": "NixlConnector", "backend": "UCX",
            "kv_load_failure_policy": "fail", "startup_timeout_s": 300,
            "aggregate_records": str(native_path), "aggregate_request_indices": [0, 1],
            "memory_warning_threshold_mib": 14336,
            "physical_kv_reduction_claimed": False, "online_pd_performance_claim_allowed": False,
            "output_agreement_threshold": 0.90}
        independent = {**base, "protocol_id": f"holdout_pd_{index}_independent",
            "scope": "holdout_same_transport_independent", "cohort_tau": 1.0001,
            "cohort_eta": 0.15, "cohort_policy": "all_independent_fallback",
            "expect_merged_layers": False,
            "producer_port": 19000 + 20 * index, "consumer_port": 19001 + 20 * index,
            "producer_side_channel_port": 5900 + 20 * index,
            "consumer_side_channel_port": 5901 + 20 * index}
        plan_path = root / "plans" / f"pair_{index}.json"
        allocated = {**base, "protocol_id": f"holdout_pd_{index}_aligned_allocated",
            "scope": "holdout_policy_gated_aligned_budgeted",
            "cohort_tau": 0.90, "cohort_eta": 0.15,
            "cohort_eta_by_layer": pair["plan"]["layer_eta"],
            "rate_plan": str(plan_path), "rate_plan_sha256": pair["plan_sha256"],
            "cohort_alignment": "exact_token_sequence_match_v1",
            "cohort_policy": "principal_angle_aligned_longest_policy_gated_allocation",
            "require_fallback_layers": False,
            "producer_port": 19010 + 20 * index, "consumer_port": 19011 + 20 * index,
            "producer_side_channel_port": 5910 + 20 * index,
            "consumer_side_channel_port": 5911 + 20 * index}
        fixed = {**base, "protocol_id": f"holdout_pd_{index}_aligned_fixed",
            "scope": "holdout_policy_gated_aligned_fixed_eta_baseline",
            "cohort_tau": 0.90, "cohort_eta": 0.15,
            "cohort_alignment": "exact_token_sequence_match_v1",
            "cohort_policy": "principal_angle_aligned_longest_fixed_eta",
            "require_fallback_layers": False,
            "producer_port": 19005 + 20 * index, "consumer_port": 19006 + 20 * index,
            "producer_side_channel_port": 5905 + 20 * index,
            "consumer_side_channel_port": 5906 + 20 * index}
        (out / f"independent_{index}.json").write_text(json.dumps(independent, indent=2) + "\n")
        (out / f"aligned_fixed_{index}.json").write_text(json.dumps(fixed, indent=2) + "\n")
        (out / f"aligned_allocated_{index}.json").write_text(json.dumps(allocated, indent=2) + "\n")
    print(json.dumps({"status": "holdout_pd_protocols_frozen", "n_pairs": 6,
                      "arms": ["independent", "aligned_fixed", "aligned_allocated"]}, indent=2))


if __name__ == "__main__":
    main()
