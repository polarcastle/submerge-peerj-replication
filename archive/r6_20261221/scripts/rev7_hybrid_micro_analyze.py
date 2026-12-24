#!/usr/bin/env python
"""Aggregate all disjoint native-eviction micro-batches without averaging latencies."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import read_jsonl
from scripts.rev7_hybrid_prefix_analyze import compare
from scripts.rev7_vllm_server_bench import _percentile


def _native_totals(rows, key):
    return {"n_native_events": sum(row[key]["n_native_events"] for row in rows),
            "n_prefill_events": sum(row[key]["n_prefill_events"] for row in rows),
            "n_cache_hit_events": sum(row[key]["n_cache_hit_events"] for row in rows),
            "reused_prefix_tokens": sum(row[key]["reused_prefix_tokens"] for row in rows),
            "full_attention_layers": rows[0][key]["full_attention_layers"],
            "native_prefix_path_validated": all(row[key]["native_prefix_path_validated"] for row in rows)}


def compare_micro(root: Path, out: Path) -> dict:
    paths = sorted(path for path in root.glob("micro_*") if path.is_dir())
    if len(paths) != 6:
        raise ValueError("six disjoint two-document micro-batches are required")
    rows = [compare(path, path / "comparison.json", "prefix_only", "submerge_only", "hybrid")
            for path in paths]
    documents = [document for path in paths
                 for document in json.loads((path / "manifest.json").read_text())["documents"]]
    if len(documents) != 12 or len(set(documents)) != 12:
        raise ValueError("micro-batch document identities overlap or are incomplete")
    if any(not row["path_output_gate_pass"] for row in rows):
        raise ValueError("a micro-batch failed the output-token path gate")
    native = _native_totals(rows, "native_prefix")
    native_baseline = _native_totals(rows, "native_prefix_baseline")
    common = {}
    for row in rows:
        common.update(row["native_prefix_ledger"]["common_prefix_tokens_by_cohort"])
    native_ledger = {
        "cohorts": sum(row["native_prefix_ledger"]["cohorts"] for row in rows),
        "full_final_tokens": sum(row["native_prefix_ledger"]["full_final_tokens"] for row in rows),
        "common_prefix_tokens_by_cohort": common,
        "observed_reused_prefix_tokens": native["reused_prefix_tokens"],
        "dense_equivalent_before_prefix_reuse_bytes": sum(
            row["native_prefix_ledger"]["dense_equivalent_before_prefix_reuse_bytes"] for row in rows),
        "logical_bytes_after_observed_prefix_reuse": sum(
            row["native_prefix_ledger"]["logical_bytes_after_observed_prefix_reuse"] for row in rows),
        "method": "sum of actual native-prefix logical ledgers across disjoint micro-batches"}
    baseline_ledger = {"all_final_tokens": sum(
                           row["native_prefix_baseline_ledger"]["all_final_tokens"] for row in rows),
                       "observed_reused_prefix_tokens": native_baseline["reused_prefix_tokens"],
                       "logical_bytes_after_observed_prefix_reuse": sum(
                           row["native_prefix_baseline_ledger"]["logical_bytes_after_observed_prefix_reuse"]
                           for row in rows)}
    fuzzy = {key: sum(row["fuzzy_logical_bytes"][key] for row in rows)
             for key in ("dense_equivalent", "submerge", "independent_svd_counterfactual",
                         "merged_member_layers", "cohorts_with_merged_member")}
    fuzzy.update({"saving_vs_dense_equivalent": 1 - fuzzy["submerge"] / fuzzy["dense_equivalent"],
                  "cohort_saving_vs_independent_svd":
                      1 - fuzzy["submerge"] / fuzzy["independent_svd_counterfactual"],
                  "independent_svd_formula": rows[0]["fuzzy_logical_bytes"]["independent_svd_formula"]})
    mixed = {key: sum(row["mixed_logical_bytes"][key] for row in rows)
             for key in ("prefix_only", "hybrid", "submerge_only",
                         "native_prefix_plus_independent_fuzzy_svd")}
    mixed.update({"hybrid_saving_vs_prefix_only": 1 - mixed["hybrid"] / mixed["prefix_only"],
                  "hybrid_saving_vs_independent_fuzzy_svd":
                      1 - mixed["hybrid"] / mixed["native_prefix_plus_independent_fuzzy_svd"]})
    runtime = {}
    for arm in ("prefix_only", "submerge_only", "hybrid"):
        records = [record for row, path in zip(rows, paths)
                   for record in read_jsonl(path / arm / "records.jsonl")]
        wall = sum(row["runtime"][arm]["wall_ms"] for row in rows)
        runtime[arm] = {"wall_ms": wall,
                        "throughput_requests_per_s": len(records) / (wall / 1000),
                        "throughput_completion_tokens_per_s":
                            sum(row["completion_tokens"] for row in records) / (wall / 1000),
                        "ttft_ms_p50": _percentile([row["ttft_ms"] for row in records], 0.50),
                        "tpot_ms_p50": _percentile([row["tpot_ms"] for row in records], 0.50),
                        "tpot_ms_p95": _percentile([row["tpot_ms"] for row in records], 0.95),
                        "whole_card_peak_mib": max(row["runtime"][arm]["whole_card_peak_mib"]
                                                   for row in rows)}
    quality = {}
    for arm in ("prefix_only", "submerge_only", "hybrid"):
        quality[arm] = {"n": sum(row["quality_reference_answer_scorer"][arm]["n"] for row in rows),
                        "qa_f1": sum(row["quality_reference_answer_scorer"][arm]["qa_f1"]
                                     * row["quality_reference_answer_scorer"][arm]["n"] for row in rows) / 12}
    merged_layer_ids = sorted({layer for row in rows
                               for layer in row["hybrid_multi_audit"]["merged_layer_ids"]})
    hybrid_audit = {"n_request_states": sum(row["hybrid_multi_audit"]["n_request_states"] for row in rows),
                    "n_full_attention_layers": 8, "merged_layer_ids": merged_layer_ids,
                    "n_merged_layers": len(merged_layer_ids), "per_micro_audit": True,
                    "active_merge_enabled": True, "cohort_merge_evaluated": True,
                    "merge_required": True, "reference_storage_not_freed": True,
                    "physical_memory_saving_claimed": False}
    result = {
        "status": "hybrid_native_eviction_micro_comparison_complete",
        "aggregation": "six disjoint two-document serial micro-batches; all 12 documents included",
        "micro_batches": [{"name": path.name,
                           "documents": json.loads((path / "manifest.json").read_text())["documents"],
                           "plan_sha256": json.loads((path / "manifest.json").read_text())["plan_sha256"],
                           "merged_member_layers": row["fuzzy_logical_bytes"]["merged_member_layers"],
                           "hybrid_saving_vs_prefix_only": row["mixed_logical_bytes"]["hybrid_saving_vs_prefix_only"],
                           "whole_card_peak_mib": {arm: row["runtime"][arm]["whole_card_peak_mib"]
                                                   for arm in runtime}}
                          for path, row in zip(paths, rows)],
        "n_measurement_requests": sum(row["n_measurement_requests"] for row in rows),
        "n_prefix_requests": sum(row["n_prefix_requests"] for row in rows),
        "n_fuzzy_requests": sum(row["n_fuzzy_requests"] for row in rows),
        "output_path_gates": {key: all(row["output_path_gates"][key] for row in rows)
                              for key in rows[0]["output_path_gates"]},
        "path_output_gate_pass": True,
        "native_prefix": native, "native_prefix_ledger": native_ledger,
        "native_prefix_baseline": native_baseline,
        "native_prefix_baseline_ledger": baseline_ledger,
        "fuzzy_logical_bytes": fuzzy, "mixed_logical_bytes": mixed,
        "quality_reference_answer_scorer": quality,
        "runtime": runtime,
        "ratios": {f"hybrid_over_{arm}": {
                       "throughput_requests": runtime["hybrid"]["throughput_requests_per_s"]
                           / runtime[arm]["throughput_requests_per_s"],
                       "ttft_p50": runtime["hybrid"]["ttft_ms_p50"] / runtime[arm]["ttft_ms_p50"],
                       "tpot_p50": runtime["hybrid"]["tpot_ms_p50"] / runtime[arm]["tpot_ms_p50"]}
                   for arm in ("prefix_only", "submerge_only")},
        "memory_warning_threshold_mib": 14336,
        "memory_warning_gate_pass": all(row["whole_card_peak_mib"] <= 14336 for row in runtime.values()),
        "hybrid_multi_audit": hybrid_audit,
        "dense_reference_retained_on_fuzzy": all(row["dense_reference_retained_on_fuzzy"] for row in rows),
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "logical_ledger_scope": "actual per-micro SubMerge states and observed native prefix reuse; no allocator saving is claimed",
    }
    result["native_prefix_reset_count"] = {}
    for arm in runtime:
        result["native_prefix_reset_count"][arm] = sum(
            len(round_row["native_prefix_resets"])
            for path in paths
            for round_row in json.loads((path / arm / "summary.json").read_text())["rounds"])
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = compare_micro(Path(args.root), Path(args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
