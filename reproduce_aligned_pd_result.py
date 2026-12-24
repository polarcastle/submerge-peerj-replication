#!/usr/bin/env python
"""Recompute PD-aligned payload, prefix, cohort, pool and validation results."""
import json
from pathlib import Path


def load(root: Path, name: str):
    return json.loads((root / "evidence" / "pd_aligned" / name).read_text())


def load_jsonl(root: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in
            (root / "evidence" / "pd_aligned" / name).read_text().splitlines() if line.strip()]


def reduction(baseline: float, treatment: float) -> float:
    return (baseline - treatment) / baseline


def reproduce(root: Path) -> dict:
    native = load(root, "native_bf16_summary.json")
    native_fp8 = load(root, "native_fp8_transfer_audit.json")
    independent = load(root, "independent_summary.json")
    independent_rounds = load_jsonl(root, "independent_rounds.jsonl")
    prefix = load(root, "native_prefix_summary.json")
    prefix_rounds = load_jsonl(root, "native_prefix_rounds.jsonl")
    packed_independent = load(root, "packed_independent_summary.json")
    packed_cohort = load(root, "packed_cohort_summary.json")
    pool = load(root, "pool224_summary.json")
    frozen = load(root, "validation_negative_audit.json")
    expected_complete = {
        "native_bf16": native["status"] == "pd_nixl_repeat_complete",
        "native_fp8": native_fp8["status"] == "pd_transfer_audit_pass",
        "independent": independent["status"] == "pd_nixl_repeat_complete",
        "native_prefix": prefix["status"] == "pd_nixl_repeat_complete",
        "packed_independent": packed_independent["status"] == "packed_cohort_pd_repeat_complete",
        "packed_cohort": packed_cohort["status"] == "packed_cohort_pd_repeat_complete",
        "pool224": pool["status"] == "pd_nixl_repeat_complete",
        "frozen_validation": frozen["status"] == "pd_validation_negative_replicated",
    }
    native_bytes = native["consumer_nixl_bytes_transferred"]["mean"]
    independent_nixl = independent["consumer_nixl_bytes_transferred"]["mean"]
    independent_total_values = [row["total_payload_bytes"] for row in independent_rounds]
    independent_total = independent_total_values[0]
    packed_increment = reduction(packed_independent["total_payload_bytes"]["mean"],
                                 packed_cohort["total_payload_bytes"]["mean"])
    prefix_reduction = reduction(native_bytes,
                                 prefix["consumer_nixl_bytes_transferred"]["mean"])
    pool_protocol = load(root, "pool224_protocol.json")
    native_protocol = load(root, "native_bf16_protocol.json")
    pool224_native_failure = load(root, "pool224_native_failure.json")
    checks = {
        **expected_complete,
        "ten_process_pairs_per_arm": all(item.get("n_independent_process_pairs",
            item.get("n_rounds")) == 10 for item in (native, independent, prefix,
                packed_independent, packed_cohort, pool)),
        "native_outputs_stable": native["outputs_stable_and_match_aggregate"] is True,
        "independent_outputs_stable": independent["outputs_stable_and_match_aggregate"] is True,
        "independent_payload_accounting": len(independent_rounds) == 10
            and len(set(independent_total_values)) == 1
            and all(row["total_payload_bytes"] == row["nixl_bytes"] + row["control_bytes"]
                    for row in independent_rounds),
        "independent_dense_references_released":
            all(row["dense_reference_bytes"] == 0 for row in independent_rounds),
        "independent_latent_exact": all(row["latent_transfer_exact"] for row in independent_rounds),
        "prefix_partial_hits": len(prefix_rounds) == 10
            and all(row["producer_local_hits"] == 1152
                    and row["consumer_local_hits"] == 1152 for row in prefix_rounds),
        "packed_outputs_stable": packed_independent["outputs_stable_and_match_native"] is True
            and packed_cohort["outputs_stable_and_match_native"] is True,
        "frozen_outputs_stable": frozen["checks"]["frozen_outputs_stable"] is True
            and frozen["frozen_quality_gate_pass"] is False,
        "native_small_pool_failed": pool224_native_failure["status"] == "pd_nixl_smoke_failed",
        "compressed_small_pool_passed": pool["outputs_stable_and_match_aggregate"] is True,
        "pool_sizes_ordered": int(pool_protocol["kv_cache_memory_bytes"])
            < int(native_protocol["kv_cache_memory_bytes"]),
    }
    metrics = {
        "independent_vs_native_bf16": reduction(native_bytes, independent_total),
        "independent_vs_native_fp8": reduction(
            native_fp8["bytes_transferred"]["mean"], independent_total),
        "prefix_vs_native_bf16": prefix_reduction,
        "packed_cohort_vs_same_transport_independent": packed_increment,
        "pool224_reserved_reduction_per_engine": reduction(
            native_protocol["kv_cache_memory_bytes"], pool_protocol["kv_cache_memory_bytes"]),
        "native_bf16_payload_bytes": native_bytes,
        "independent_total_payload_bytes": independent_total,
        "native_prefix_payload_bytes": prefix["consumer_nixl_bytes_transferred"]["mean"],
        "packed_independent_payload_bytes": packed_independent["total_payload_bytes"]["mean"],
        "packed_cohort_payload_bytes": packed_cohort["total_payload_bytes"]["mean"],
        "frozen_validation_payload_bytes": sum(frozen["frozen_total_payload_bytes"])
            / len(frozen["frozen_total_payload_bytes"]),
    }
    return {"status": "submerge_aligned_pd_reproduction_pass" if all(checks.values())
            else "submerge_aligned_pd_reproduction_failed", "checks": checks,
            "metrics": metrics, "physical_allocator_saving_claimed": False,
            "production_performance_claim_allowed": False}


def main() -> None:
    root = Path(__file__).resolve().parent
    result = reproduce(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "submerge_aligned_pd_reproduction_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
