#!/usr/bin/env python
"""Recompute the native-eviction hybrid result from packaged raw records."""
import argparse
import json
import tempfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from submerge.serving.schema import token_ids_sha256
from submerge.workloads.course_qa import read_jsonl


def run(root: Path) -> dict:
    from scripts.rev7_hybrid_prefix_analyze import compare
    from scripts.rev7_vllm_submerge_multi_smoke import audit_multi_records
    from submerge.eval.hybrid_prefix import summarize_prefix_events
    from submerge.eval.vllm_request_registry import load_prompt_registry

    evidence = root / "evidence/hybrid_native_eviction/full"
    if (evidence / "micro_00").is_dir():
        return run_micro(evidence)
    with tempfile.TemporaryDirectory(prefix="submerge_hybrid_") as directory:
        comparison = compare(evidence, Path(directory) / "comparison.json",
                             "prefix_only", "submerge_only", "hybrid")
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    workload = read_jsonl(evidence / "workload.jsonl")
    fuzzy = [row for row in workload if row["expected_path"] == "submerge"]
    expected_targets = [token_ids_sha256(row["prompt_token_ids"]) for row in fuzzy]
    for arm in ("prefix_only", "submerge_only", "hybrid"):
        summary = json.loads((evidence / arm / "summary.json").read_text())
        resets = [event for rnd in summary["rounds"] for event in rnd["native_prefix_resets"]]
        if [event["target_sha256"] for event in resets] != expected_targets \
                or not all(event["success"] for event in resets):
            raise ValueError(f"native reset evidence mismatch in {arm}")
        command = summary["command"]
        if "--max-num-seqs" not in command or command[command.index("--max-num-seqs") + 1] != "1":
            raise ValueError(f"the audited serial server cap is missing in {arm}")
    prefix = json.loads((evidence / "prefix_only/summary.json").read_text())
    hybrid = json.loads((evidence / "hybrid/summary.json").read_text())
    for name, summary, misses in (("prefix_only", prefix, 18), ("hybrid", hybrid, 6)):
        events = read_jsonl(evidence / name / "shadow/prefix_events.jsonl")
        audit = summarize_prefix_events(events, layers, expected_prefill=misses,
                                       expected_hits=6)
        if audit["reused_prefix_tokens"] != summary["native_prefix"]["reused_prefix_tokens"]:
            raise ValueError(f"prefix token mismatch in {name}")
    raw_records = [json.loads(path.read_text())
                   for path in sorted((evidence / "hybrid/shadow").glob("block_*/layer_*.json"))]
    state_audit = audit_multi_records(
        raw_records, load_prompt_registry(evidence / "registry_final.json"), 128,
        cohort=True, expected_states=12, expected_prefill_count=12,
        expected_warmup_states=0, validate_native=False,
        full_attention_layers=layers, max_batch_size=1,
        require_merge=True, allow_retired_snapshots=True)
    if not comparison["path_output_gate_pass"] \
            or not comparison["memory_warning_gate_pass"] \
            or comparison["mixed_logical_bytes"]["hybrid_saving_vs_prefix_only"] <= 0 \
            or comparison["mixed_logical_bytes"]["hybrid_saving_vs_independent_fuzzy_svd"] <= 0:
        raise ValueError("hybrid output, memory or positive-saving gate failed")
    vector_path = evidence / "vector_index_context_only_canonical_summary.json"
    if not vector_path.is_file():
        vector_path = evidence / "vector_index_context_only_canonical/summary.json"
    if not vector_path.is_file():
        vector_path = evidence / "vector_index_context_only/summary.json"
    if not vector_path.is_file():
        vector_path = evidence / "vector_index/summary.json"
    vector = json.loads(vector_path.read_text())
    if vector["scale_benchmark"]["backends"]["python"]["recall_at_10"] != 1.0:
        raise ValueError("exact Python stress-test reference must have recall=1.0")
    if vector["coarse_member_recall_at_8"] != 1.0 \
            or vector["n_fuzzy_members_with_prior_candidate"] != 6 \
            or not vector["snapshot_search_results_identical"] \
            or vector["native_prefix_evictions"] != 12:
        raise ValueError("vector candidate persistence or recall check failed")
    return {
        "status": "hybrid_native_eviction_reproduction_pass",
        "n_documents": 12, "n_measurement_requests": 18,
        "n_fuzzy_requests": 12, "n_fuzzy_cohorts": 6,
        "n_merged_member_layers": comparison["fuzzy_logical_bytes"]["merged_member_layers"],
        "merged_layer_ids": state_audit["merged_layer_ids"],
        "output_path_gates": comparison["output_path_gates"],
        "native_prefix_reused_tokens": hybrid["native_prefix"]["reused_prefix_tokens"],
        "native_prefix_resets_per_arm": 12,
        "logical_bytes": comparison["mixed_logical_bytes"],
        "fuzzy_logical_bytes": comparison["fuzzy_logical_bytes"],
        "runtime": comparison["runtime"],
        "quality_reference_answer_scorer": comparison["quality_reference_answer_scorer"],
        "vector_retrieval": {"recall_at_8": vector["coarse_member_recall_at_8"],
                             "top1": vector["coarse_member_top1_accuracy"],
                             "real_candidate_query_latency_ms": vector["real_candidate_query_latency_ms"]},
        "synthetic_scale_recall_at_10": vector["scale_benchmark"]["backends"]["faiss"]["recall_at_10"],
        "synthetic_scale_python_recall_at_10": vector["scale_benchmark"]["backends"]["python"]["recall_at_10"],
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
    }


def run_micro(evidence: Path) -> dict:
    from scripts.rev7_hybrid_micro_analyze import compare_micro
    from scripts.rev7_vllm_submerge_multi_smoke import audit_multi_records
    from submerge.eval.hybrid_prefix import summarize_prefix_events
    from submerge.eval.vllm_request_registry import load_prompt_registry

    with tempfile.TemporaryDirectory(prefix="submerge_hybrid_micro_") as directory:
        comparison = compare_micro(evidence, Path(directory) / "comparison.json")
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    merged_ids = set()
    for path in sorted(evidence.glob("micro_*")):
        workload = read_jsonl(path / "workload.jsonl")
        fuzzy = [row for row in workload if row["expected_path"] == "submerge"]
        targets = [token_ids_sha256(row["prompt_token_ids"]) for row in fuzzy]
        for arm in ("prefix_only", "submerge_only", "hybrid"):
            summary = json.loads((path / arm / "summary.json").read_text())
            command = summary["command"]
            if command[command.index("--max-num-seqs") + 1] != "1":
                raise ValueError(f"nonserial server configuration in {path.name}/{arm}")
            resets = [event for rnd in summary["rounds"] for event in rnd["native_prefix_resets"]]
            if [event["target_sha256"] for event in resets] != targets \
                    or not all(event["success"] for event in resets):
                raise ValueError(f"reset sequence mismatch in {path.name}/{arm}")
        for arm, misses in (("prefix_only", 3), ("hybrid", 1)):
            summary = json.loads((path / arm / "summary.json").read_text())
            audit = summarize_prefix_events(
                read_jsonl(path / arm / "shadow/prefix_events.jsonl"), layers,
                expected_prefill=misses, expected_hits=1)
            if audit["reused_prefix_tokens"] != summary["native_prefix"]["reused_prefix_tokens"]:
                raise ValueError("per-micro prefix ledger mismatch")
        raw = [json.loads(file.read_text())
               for file in sorted((path / "hybrid/shadow").glob("block_*/layer_*.json"))]
        audit = audit_multi_records(
            raw, load_prompt_registry(path / "registry_final.json"), 128,
            cohort=True, expected_states=2, expected_prefill_count=2,
            expected_warmup_states=0, validate_native=False, full_attention_layers=layers,
            max_batch_size=1, require_merge=True, allow_retired_snapshots=True)
        merged_ids.update(audit["merged_layer_ids"])
    vector_path = evidence / "vector_index_context_only_canonical_summary.json"
    if not vector_path.is_file():
        vector_path = evidence / "vector_index_context_only_canonical/summary.json"
    if not vector_path.is_file():
        vector_path = evidence / "vector_index_context_only/summary.json"
    if not vector_path.is_file():
        vector_path = evidence / "vector_index/summary.json"
    vector = json.loads(vector_path.read_text())
    if vector["scale_benchmark"]["backends"]["python"]["recall_at_10"] != 1.0:
        raise ValueError("exact Python stress-test reference must have recall=1.0")
    if vector["coarse_member_recall_at_8"] != 1.0 \
            or vector["n_fuzzy_members_with_prior_candidate"] != 6 \
            or not vector["snapshot_search_results_identical"] \
            or vector["native_prefix_evictions"] != 12:
        raise ValueError("micro-batch vector persistence or recall failed")
    if not comparison["memory_warning_gate_pass"] \
            or comparison["mixed_logical_bytes"]["hybrid_saving_vs_prefix_only"] <= 0 \
            or comparison["mixed_logical_bytes"]["hybrid_saving_vs_independent_fuzzy_svd"] <= 0:
        raise ValueError("micro-batch memory or positive-saving gate failed")
    return {"status": "hybrid_native_eviction_micro_reproduction_pass",
            "aggregation": comparison["aggregation"], "n_documents": 12,
            "n_measurement_requests": 18, "n_fuzzy_requests": 12, "n_fuzzy_cohorts": 6,
            "n_merged_member_layers": comparison["fuzzy_logical_bytes"]["merged_member_layers"],
            "merged_layer_ids": sorted(merged_ids),
            "output_path_gates": comparison["output_path_gates"],
            "native_prefix_reused_tokens": comparison["native_prefix"]["reused_prefix_tokens"],
            "native_prefix_resets_per_arm": 12,
            "logical_bytes": comparison["mixed_logical_bytes"],
            "fuzzy_logical_bytes": comparison["fuzzy_logical_bytes"],
            "runtime": comparison["runtime"],
            "quality_reference_answer_scorer": comparison["quality_reference_answer_scorer"],
            "vector_retrieval": {"recall_at_8": vector["coarse_member_recall_at_8"],
                                 "top1": vector["coarse_member_top1_accuracy"],
                                 "candidate_fields": vector.get("candidate_fields", "context_question"),
                                 "canonicalize_instruction": vector.get("canonicalize_instruction", False),
                                 "baseline_comparison": vector.get("baseline_comparison"),
                                 "real_candidate_query_latency_ms": vector["real_candidate_query_latency_ms"]},
            "synthetic_scale_recall_at_10": vector["scale_benchmark"]["backends"]["faiss"]["recall_at_10"],
        "synthetic_scale_python_recall_at_10": vector["scale_benchmark"]["backends"]["python"]["recall_at_10"],
            "physical_memory_saving_claimed": False,
            "production_performance_claim_allowed": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = run(Path(args.root))
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
