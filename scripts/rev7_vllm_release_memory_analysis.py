#!/usr/bin/env python
"""Compute bounded memory observations from a retained/release cache comparison."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def analyze_release_memory(comparison: dict) -> dict:
    if comparison["status"] != "latent_pool_output_consistency_pass" \
            or not comparison["same_logical_bytes"]:
        raise ValueError("memory analysis requires output and logical-byte consistency")
    before = comparison["memory_observation"]["retained"]
    after = comparison["memory_observation"]["pooled"]
    allocated_delta = before["max_allocated_bytes"] - after["max_allocated_bytes"]
    reserved_delta = before["max_reserved_bytes"] - after["max_reserved_bytes"]
    cache_before = comparison["cache_metrics"]["retained"]
    cache_after = comparison["cache_metrics"]["pooled"]
    unchanged = all(cache_before[key] == cache_after[key]
                    for key in ("gpu_kv_cache_tokens", "kv_cache_gib", "attention_block_size"))
    return {
        "status": "limited_memory_observation_pass",
        "allocated_bytes_reduction_observed": allocated_delta,
        "reserved_bytes_reduction_observed": reserved_delta,
        "retained_dense_reference_bytes": before["dense_reference_bytes"],
        "pooled_dense_reference_bytes": after["dense_reference_bytes"],
        "dense_reference_bytes_released": before["dense_reference_bytes"] - after["dense_reference_bytes"],
        "raw_view_bytes_pooled_over_retained": comparison["raw_view_bytes_pooled_over_retained"],
        "raw_strided_span_bytes_pooled_over_retained": comparison.get(
            "raw_strided_span_bytes_pooled_over_retained"),
        "raw_strided_span_metric_scope": "per-layer address span including padding; not standalone allocator bytes",
        "n_full_attention_layers": comparison["cache_views"]["pooled"]["n_layers"],
        "n_binding_events": comparison["cache_views"]["pooled"]["n_binding_events"],
        "native_pool_capacity_unchanged": unchanged,
        "same_logical_bytes": comparison["same_logical_bytes"],
        "exact_match_rate": comparison["exact_match_rate"],
        "observed_process_memory_reduction": allocated_delta > 0 and reserved_delta > 0,
        "attribution": "combined latent pool and dense-reference release; not an isolated ablation",
        "scope": "per-layer write snapshots, not full-server peak or stable production memory savings",
        "whole_card_memory_saving_claimed": False,
        "stable_capacity_improvement_claimed": False,
        "physical_memory_saving_claimed": False,
        "task_quality_evaluated": False,
    }


def analyze_offline_three_arm(pool: dict, release: dict,
                               retained_views=None, pooled_views=None, released_views=None) -> dict:
    for comparison in (pool, release):
        if comparison["status"] != "offline_latent_pool_output_consistency_pass" \
                or not comparison["same_logical_bytes"] \
                or not comparison["same_prefill_schedule"]:
            raise ValueError("offline memory analysis requires matched-schedule output consistency")
    if pool["source_sha256"]["retained"] != release["source_sha256"]["retained"]:
        raise ValueError("offline three-arm comparisons must share the retained engine")
    if not release["dense_reference_released"]:
        raise ValueError("offline three-arm analysis requires a released arm")
    retained = pool["memory_observation"]["retained"]
    pooled = pool["memory_observation"]["pooled"]
    released = release["memory_observation"]["pooled"]

    def deltas(before, after):
        return {key: before[key] - after[key]
                for key in ("max_allocated_bytes", "max_reserved_bytes", "dense_reference_bytes")}

    def span_ratio(after_views):
        if retained_views is None or after_views is None \
                or retained_views.get("raw_strided_span_bytes_per_layer_sum") is None \
                or after_views.get("raw_strided_span_bytes_per_layer_sum") is None:
            return None
        return (after_views["raw_strided_span_bytes_per_layer_sum"]
                / retained_views["raw_strided_span_bytes_per_layer_sum"])

    return {
        "status": "limited_offline_three_arm_memory_observation_pass",
        "pool_vs_retained": deltas(retained, pooled),
        "release_vs_pool": deltas(pooled, released),
        "release_vs_retained": deltas(retained, released),
        "raw_strided_span_ratio_pool_vs_retained": span_ratio(pooled_views),
        "raw_strided_span_ratio_release_vs_retained": span_ratio(released_views),
        "same_prefill_schedule": True,
        "exact_match_rate": release["exact_match_rate"],
        "scope": "per-layer write snapshots from independent engines; not a synchronized full-server peak",
        "address_span_scope": "per-layer address span including padding; not standalone allocator bytes",
        "physical_memory_saving_claimed": False,
        "stable_capacity_improvement_claimed": False,
        "task_quality_evaluated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", default="results_rev7/e15_submerge_latent_binding/retained_128_vs_release.json")
    parser.add_argument("--out", default="results_rev7/e15_submerge_latent_binding/release_memory_analysis.json")
    parser.add_argument("--offline_pool_comparison")
    parser.add_argument("--retained_views_dir")
    parser.add_argument("--pooled_views_dir")
    parser.add_argument("--released_views_dir")
    args = parser.parse_args()
    source = Path(args.comparison)
    if args.offline_pool_comparison and not all(
            (args.retained_views_dir, args.pooled_views_dir, args.released_views_dir)):
        raise SystemExit("offline three-arm analysis requires all cache-view directories")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite memory analysis: {out}")
    if args.offline_pool_comparison:
        from scripts.rev7_vllm_latent_pool_compare import cache_view_metrics
        pool_source = Path(args.offline_pool_comparison)
        pool = json.loads(pool_source.read_text())
        release = json.loads(source.read_text())
        result = analyze_offline_three_arm(
            pool, release,
            cache_view_metrics(Path(args.retained_views_dir)),
            cache_view_metrics(Path(args.pooled_views_dir)),
            cache_view_metrics(Path(args.released_views_dir)))
        result["source"] = {"pool": str(pool_source), "release": str(source)}
        result["source_sha256"] = {
            "pool": hashlib.sha256(pool_source.read_bytes()).hexdigest(),
            "release": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    else:
        result = analyze_release_memory(json.loads(source.read_text()))
        result["source"] = str(source)
        result["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
