#!/usr/bin/env python
"""Compare native prefix, SubMerge-only and explicitly audited hybrid vLLM arms."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.course_qa_quality import score_answer
from submerge.workloads.course_qa import read_jsonl


def _load_arm(root: Path, name: str) -> tuple[dict, list[dict]]:
    summary = json.loads((root / name / "summary.json").read_text())
    if summary["status"] != "production_server_smoke_pass":
        raise ValueError(f"incomplete serving arm: {name}")
    return summary, read_jsonl(root / name / "records.jsonl")


def _by_request(records: list[dict]) -> dict[str, dict]:
    output = {}
    for row in records:
        request_id = row["workload"]["request_id"]
        if request_id in output:
            raise ValueError(f"duplicate measurement request: {request_id}")
        output[request_id] = row
    return output


def _common_prefix(a: list[int], b: list[int]) -> int:
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def _native_prefix_bytes(workload: list[dict], max_tokens: int, reused_prefix_tokens: int,
                         kv_bytes_per_token: int) -> dict:
    grouped = defaultdict(list)
    for row in workload:
        if row["expected_path"] == "prefix_only":
            grouped[row["cohort_id"]].append(row)
    full_tokens = 0
    common = {}
    for cohort_id, rows in grouped.items():
        ids = [row["prompt_token_ids"] for row in rows]
        shared = ids[0]
        for current in ids[1:]:
            shared = shared[:_common_prefix(shared, current)]
        common[cohort_id] = len(shared)
        full_tokens += sum(row["prompt_tokens"] + max_tokens - 1 for row in rows)
    dense_bytes = full_tokens * kv_bytes_per_token
    return {"cohorts": len(grouped), "full_final_tokens": full_tokens,
            "common_prefix_tokens_by_cohort": common,
            "observed_reused_prefix_tokens": reused_prefix_tokens,
            "dense_equivalent_before_prefix_reuse_bytes": dense_bytes,
            "logical_bytes_after_observed_prefix_reuse": dense_bytes - reused_prefix_tokens * kv_bytes_per_token,
            "method": "dense-equivalent final tokens with observed hybrid prefix hits; logical, not allocator bytes"}


def compare(root: Path, out: Path, prefix_name: str, submerge_name: str,
            hybrid_name: str) -> dict:
    prefix, prefix_records = _load_arm(root, prefix_name)
    submerge, submerge_records = _load_arm(root, submerge_name)
    hybrid, hybrid_records = _load_arm(root, hybrid_name)
    if not hybrid.get("hybrid_execution_validated"):
        raise ValueError("hybrid execution audit did not pass")
    for field in ("model", "n_requests", "warmup_requests", "max_tokens", "ignore_eos",
                  "enable_chunked_prefill", "disable_thinking", "concurrency"):
        if len({prefix[field], submerge[field], hybrid[field]}) != 1:
            raise ValueError(f"arm protocol mismatch: {field}")
    if not prefix["enable_prefix_caching"] or not prefix.get("prefix_audit_only") \
            or submerge["enable_prefix_caching"] or not hybrid["enable_prefix_caching"] \
            or not hybrid["submerge_prefix_first"]:
        raise ValueError("prefix-first arms require actual-hit native-prefix audit and matching flags")
    workload = read_jsonl(root / "workload.jsonl")
    requests = {row["request_id"]: row for row in read_jsonl(root / "dataset/requests.jsonl")}
    by_arm = {"prefix_only": _by_request(prefix_records),
              "submerge_only": _by_request(submerge_records),
              "hybrid": _by_request(hybrid_records)}
    expected_ids = {row["request_id"] for row in workload if row["phase"] == "measurement"}
    if any(set(rows) != expected_ids for rows in by_arm.values()):
        raise ValueError("measurement request identities differ across arms")
    path_rows = []
    for row in workload:
        if row["phase"] != "measurement":
            continue
        request_id = row["request_id"]
        texts = {arm: by_arm[arm][request_id]["text"] for arm in by_arm}
        token_ids = {arm: by_arm[arm][request_id].get("output_token_ids") for arm in by_arm}
        if any(not isinstance(ids, list) or len(ids) != hybrid["max_tokens"]
               for ids in token_ids.values()):
            raise ValueError(f"missing or invalid output token IDs: {request_id}")
        path_rows.append({"request_id": request_id, "expected_path": row["expected_path"],
                          "hybrid_equals_prefix_text": texts["hybrid"] == texts["prefix_only"],
                          "hybrid_equals_submerge_text": texts["hybrid"] == texts["submerge_only"],
                          "hybrid_equals_prefix_tokens": token_ids["hybrid"] == token_ids["prefix_only"],
                          "hybrid_equals_submerge_tokens": token_ids["hybrid"] == token_ids["submerge_only"]})
    prefix_rows = [row for row in path_rows if row["expected_path"] == "prefix_only"]
    fuzzy_rows = [row for row in path_rows if row["expected_path"] == "submerge"]
    output_gates = {
        "native_prefix_hybrid_matches_native_prefix": all(
            row["hybrid_equals_prefix_text"] and row["hybrid_equals_prefix_tokens"]
            for row in prefix_rows),
        "fuzzy_hybrid_matches_submerge_only": all(
            row["hybrid_equals_submerge_text"] and row["hybrid_equals_submerge_tokens"]
            for row in fuzzy_rows),
    }
    shadow = hybrid["submerge_shadow_records"]
    fuzzy_dense = sum(int(row["layer"]["dense_reference_bytes"]) for row in shadow)
    fuzzy_compressed = sum(int(row["layer"]["compressed_bytes"]) for row in shadow)
    fuzzy_independent = sum(
        (row["layer"]["tokens"] * (row["layer"]["rank_k"] + row["layer"]["rank_v"])
         + (row["layer"]["rank_k"] + row["layer"]["rank_v"]) * 256) * 4 * 2
        for row in shadow)
    merged_layers = [row["layer"] for row in shadow if row["layer"]["role"] == "cohort_member"]
    merged_cohorts = sorted({row["cohort_id"] for row in merged_layers})
    native = _native_prefix_bytes(workload, hybrid["max_tokens"],
                                  hybrid["native_prefix"]["reused_prefix_tokens"], 32768)
    hybrid_total = native["logical_bytes_after_observed_prefix_reuse"] + fuzzy_compressed
    native_plus_independent_fuzzy = native["logical_bytes_after_observed_prefix_reuse"] + fuzzy_independent
    prefix_final_tokens = sum(row["prompt_tokens"] + hybrid["max_tokens"] - 1 for row in workload)
    prefix_reused = prefix["native_prefix"]["reused_prefix_tokens"]
    prefix_total = (prefix_final_tokens - prefix_reused) * 32768
    submerge_total = sum(int(row["layer"]["compressed_bytes"])
                         for row in submerge["submerge_shadow_records"])
    quality = {}
    for arm, rows in by_arm.items():
        scores = []
        for row in fuzzy_rows:
            request = requests[row["request_id"]]
            result = score_answer(rows[row["request_id"]]["text"], request["gold_answers"],
                                  request["construction"]["question_type"],
                                  numeric_tolerance=request["construction"].get("numeric_tolerance", 0.0))
            scores.append(result["qa_f1"])
        quality[arm] = {"n": len(scores), "qa_f1": sum(scores) / len(scores)}
    runtime = {}
    for name, summary in (("prefix_only", prefix), ("submerge_only", submerge), ("hybrid", hybrid)):
        runtime[name] = {"wall_ms": summary["wall_ms"],
                         "throughput_requests_per_s": summary["throughput_requests_per_s"],
                         "throughput_completion_tokens_per_s": summary["throughput_completion_tokens_per_s"],
                         "ttft_ms_p50": summary["ttft_ms"]["p50"],
                         "tpot_ms_p50": summary["tpot_ms"]["p50"],
                         "tpot_ms_p95": summary["tpot_ms"]["p95"],
                         "whole_card_peak_mib": summary["gpu_memory_used_mib_max"]}
    ratios = {}
    for baseline, baseline_summary in (("prefix_only", prefix), ("submerge_only", submerge)):
        ratios[f"hybrid_over_{baseline}"] = {
            "throughput_requests": hybrid["throughput_requests_per_s"] / baseline_summary["throughput_requests_per_s"],
            "ttft_p50": hybrid["ttft_ms"]["p50"] / baseline_summary["ttft_ms"]["p50"],
            "tpot_p50": hybrid["tpot_ms"]["p50"] / baseline_summary["tpot_ms"]["p50"]}
    result = {
        "status": "hybrid_prefix_comparison_complete",
        "n_measurement_requests": len(path_rows), "n_prefix_requests": len(prefix_rows),
        "n_fuzzy_requests": len(fuzzy_rows), "output_path_gates": output_gates,
        "path_output_gate_pass": all(output_gates.values()),
        "native_prefix": hybrid["native_prefix"], "native_prefix_ledger": native,
        "native_prefix_baseline": prefix["native_prefix"],
        "native_prefix_baseline_ledger": {
            "all_final_tokens": prefix_final_tokens,
            "observed_reused_prefix_tokens": prefix_reused,
            "logical_bytes_after_observed_prefix_reuse": prefix_total},
        "fuzzy_logical_bytes": {"dense_equivalent": fuzzy_dense, "submerge": fuzzy_compressed,
                                "saving_vs_dense_equivalent": 1.0 - fuzzy_compressed / fuzzy_dense,
                                "merged_member_layers": len(merged_layers),
                                "cohorts_with_merged_member": len(merged_cohorts),
                                "independent_svd_counterfactual": fuzzy_independent,
                                "cohort_saving_vs_independent_svd": 1.0 - fuzzy_compressed / fuzzy_independent,
                                "independent_svd_formula": "(T+head_dim)*(rK+rV)*4*2 bytes; BF16, 4 KV heads, head_dim=256"},
        "mixed_logical_bytes": {"prefix_only": prefix_total, "hybrid": hybrid_total,
                                "submerge_only": submerge_total,
                                "hybrid_saving_vs_prefix_only": 1.0 - hybrid_total / prefix_total,
                                "native_prefix_plus_independent_fuzzy_svd": native_plus_independent_fuzzy,
                                "hybrid_saving_vs_independent_fuzzy_svd":
                                    1.0 - hybrid_total / native_plus_independent_fuzzy},
        "quality_reference_answer_scorer": quality,
        "runtime": runtime, "ratios": ratios,
        "memory_warning_threshold_mib": 14336,
        "memory_warning_gate_pass": all(row["whole_card_peak_mib"] <= 14336
                                        for row in runtime.values()),
        "hybrid_multi_audit": hybrid["submerge_multi_audit"],
        "dense_reference_retained_on_fuzzy": hybrid["reference_storage_not_freed"],
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "logical_ledger_scope": "actual SubMerge shadow state plus dense-equivalent native-prefix final tokens; no allocator saving or fuzzy-prefill saving is claimed",
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prefix_name", default="prefix_only")
    parser.add_argument("--submerge_name", default="submerge_only")
    parser.add_argument("--hybrid_name", default="hybrid")
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refuse to overwrite hybrid comparison")
    result = compare(root, out, args.prefix_name, args.submerge_name, args.hybrid_name)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
