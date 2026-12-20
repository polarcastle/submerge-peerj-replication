#!/usr/bin/env python
"""Recompute review-4 quality, runtime, retrieval and layer-screening evidence."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from reproduce_hybrid_result import run as reproduce_hybrid
from scripts.rev7_review4_layer_audit import audit_layers
from scripts.rev7_review4_quality import collect_quality
from scripts.rev7_review4_retrieval import distribution, load_vectors
from scripts.rev7_review4_sliced_runtime import collect_sliced_partial, collect_sliced_runtime
from submerge.eval.vllm_request_registry import load_prompt_registry
from submerge.workloads.course_qa import read_jsonl


def retrieval_registry(source: Path):
    requests = {}
    registrations = {}
    masks = {}
    targets = {}
    for index in range(6):
        root = source / f"micro_{index:02d}"
        for name in ("requests.jsonl", "prefix_requests.jsonl"):
            for row in read_jsonl(root / "dataset" / name):
                requests[row["request_id"]] = row
        for registration in load_prompt_registry(root / "registry_final.json").registrations:
            registrations[registration.envelope.request_id] = registration
        plan = read_jsonl(root / "plan/plans.jsonl")[0]
        for request_id, row in plan["members"].items():
            masks[request_id] = bool(row["layer_mask"] and any(row["layer_mask"].values()))
        member = next(key for key, value in plan["members"].items() if value["role"] == "member")
        targets[member] = plan["master_request_id"]
    return requests, registrations, masks, targets


def verify_retrieval(evidence: Path, source: Path) -> dict:
    saved = json.loads((evidence / "retrieval/summary.json").read_text())
    if saved["claim_scope"] != "closed-set candidate retrieval check on the same 12 synthetic-template documents":
        raise ValueError("retrieval claim is not restricted to the closed set")
    vectors_path = evidence / "retrieval/retrieval_vectors.json"
    vectors, _ = load_vectors(vectors_path)
    if len(vectors) != 24 or hashlib.sha256(vectors_path.read_bytes()).hexdigest() != saved["exported_vectors_sha256"]:
        raise ValueError("retrieval vector export mismatch")
    requests, registrations, masks, targets = retrieval_registry(source)
    original = {row["request_id"]: row for row in read_jsonl(
        source / "vector_index_context_only_canonical/plans.jsonl")}
    rows = saved["closed_set"]["rows"]
    for row in rows:
        query_id = row["request_id"]
        matches_original = row["candidate_ids"] == original[query_id]["candidate_ids"]
        if row["candidate_ids_match_original"] is not matches_original:
            raise ValueError("fresh/original candidate-order agreement flag is inconsistent")
        target = targets.get(query_id)
        if target is not None:
            if row["target_recall_at_8"] != (target in row["candidate_ids"]) \
                    or row["target_top1"] != (bool(row["candidate_ids"]) and row["candidate_ids"][0] == target):
                raise ValueError("target recovery was recomputed incorrectly")
        checks = []
        for candidate_id in row["candidate_ids"]:
            evaluation = load_prompt_registry(source / f"micro_{query_document_index(requests, query_id):02d}" / "registry_final.json").evaluate_pair(
                registrations[query_id].envelope.prompt_token_ids,
                registrations[candidate_id].envelope.prompt_token_ids)
            scope = bool(evaluation["allow_merge"])
            eligible = scope and masks.get(query_id, False)
            checks.append({"candidate_id": candidate_id, "scope_reason": evaluation["reason"],
                           "scope_pass": scope, "frozen_mask_pass": eligible,
                           "rc_psm_evaluated": scope})
        if checks != row["candidate_checks"]:
            raise ValueError("closed-set scope/frozen-mask checks differ")
    lodo = saved["leave_one_document_out"]["rows"]
    for row in lodo:
        query_doc = requests[row["request_id"]]["source_doc_id"]
        if row["excluded_document_id"] != query_doc \
                or any(requests[candidate]["source_doc_id"] == query_doc for candidate in row["candidate_ids"]):
            raise ValueError("leave-one-document-out retrieval leaked the query document")
        checks = []
        for candidate_id in row["candidate_ids"]:
            evaluation = load_prompt_registry(source / f"micro_{query_document_index(requests, row['request_id']):02d}" / "registry_final.json").evaluate_pair(
                registrations[row["request_id"]].envelope.prompt_token_ids,
                registrations[candidate_id].envelope.prompt_token_ids)
            scope = bool(evaluation["allow_merge"])
            checks.append({"candidate_id": candidate_id, "scope_reason": evaluation["reason"],
                           "scope_pass": scope, "frozen_mask_pass": scope and masks.get(row["request_id"], False),
                           "rc_psm_evaluated": scope})
        if row.get("native_prefix_cleared") is not True or checks != row["candidate_checks"]:
            raise ValueError("document-excluded scope/reset evidence differs from the registry")
        if row["final_eligible_candidates"]:
            raise ValueError("a document-excluded candidate passed scope/frozen-mask screening")
    members = [row for row in rows if row["expected_target"]]
    computed = {
        "closed_set_target_recall_at_8": statistics.mean(row["target_recall_at_8"] for row in members),
        "closed_set_target_top1": statistics.mean(row["target_top1"] for row in members),
        "closed_set_mean_candidate_count": statistics.mean(row["candidate_count"] for row in rows),
        "closed_set_candidate_ids_match_original": sum(row["candidate_ids_match_original"] for row in rows),
        "closed_set_final_eligible_member_count": sum(bool(row["eligible_after_scope_and_frozen_mask"]) for row in members),
        "lodo_queries_with_any_returned_candidate": sum(row["queries_with_false_candidate"] for row in lodo),
        "lodo_final_eligible_candidates": sum(len(row["final_eligible_candidates"]) for row in lodo),
    }
    if computed["closed_set_target_recall_at_8"] != saved["closed_set"]["target_recall_at_8"] \
            or computed["closed_set_target_top1"] != saved["closed_set"]["target_top1"] \
            or computed["closed_set_mean_candidate_count"] != saved["closed_set"]["mean_candidate_count"] \
            or computed["closed_set_candidate_ids_match_original"] != saved["closed_set"]["candidate_ids_match_original"] \
            or computed["closed_set_final_eligible_member_count"] != saved["closed_set"]["final_eligible_member_count"] \
            or computed["lodo_queries_with_any_returned_candidate"] != saved["leave_one_document_out"]["queries_with_any_returned_candidate"] \
            or computed["lodo_final_eligible_candidates"] != saved["leave_one_document_out"]["final_eligible_candidates"]:
        raise ValueError("retrieval summary differs from its per-request records")
    if saved["embedding"]["per_request_reencoded"]:
        latency = [row["embedding_plus_prepare_ms"] for row in rows]
        if any(value < 0 for value in latency) \
                or distribution(latency) != saved["embedding"]["embedding_plus_prepare_latency"]:
            raise ValueError("embedding-inclusive latency summary mismatch")
    return {"summary": computed, "saved": saved,
            "scope": "per-request candidate and scope/mask recomputation; BGE inference and vLLM are not rerun"}


def query_document_index(requests: dict, request_id: str) -> int:
    source_doc = requests[request_id]["source_doc_id"]
    parts = source_doc.split("_")
    return int(parts[1]) // 2


def run(root: Path) -> dict:
    evidence = root / "evidence/review4_closure"
    protocol = json.loads((evidence / "protocol.json").read_text())
    if protocol["status"] != "frozen_before_review4_closure_experiments":
        raise ValueError("review-4 protocol is not frozen")
    original = root / "evidence/hybrid_native_eviction/full"
    base = reproduce_hybrid(root)
    quality = collect_quality(original, evidence / "raw")
    saved_quality = json.loads((evidence / "quality_comparison.json").read_text())
    if quality != saved_quality:
        raise ValueError("quality comparison differs from the raw request records")
    sliced_protocol = json.loads((evidence / "sliced_protocol.json").read_text())
    if sliced_protocol["status"] != "frozen_before_sliced_runtime_repeat" \
            or sliced_protocol["trigger"]["whole_card_peak_mib"] != 14354:
        raise ValueError("sliced runtime protocol or trigger is missing")
    correction = json.loads((evidence / "sliced_protocol_correction.json").read_text())
    if correction["status"] != "sliced_protocol_provenance_correction" \
            or correction["source_protocol_sha256"] != hashlib.sha256(
                (evidence / "sliced_protocol.json").read_bytes()).hexdigest() \
            or correction["original_failed_arm_label"] != sliced_protocol["trigger"]["failed_arm"] \
            or correction["actual_failed_arm"] != "round_03/micro_03/hybrid" \
            or correction["experiment_inputs_or_schedule_changed"] is not False:
        raise ValueError("sliced protocol correction is inconsistent")
    failed = json.loads((evidence / "previous_failure/hybrid_summary.json").read_text())
    if hashlib.sha256((evidence / "previous_failure/hybrid_summary.json").read_bytes()).hexdigest() \
            != correction["actual_failed_summary_sha256"] \
            or failed["gpu_memory_used_mib_max"] != 14354 \
            or failed["hybrid_prefix_first"] is not True:
        raise ValueError("the actual hybrid warning-line failure cannot be verified")
    partial_runtime = collect_sliced_partial(original, evidence / "raw")
    full_sliced = partial_runtime["preflight"]["full_protocol_complete"]
    runtime = collect_sliced_runtime(original, evidence / "raw") if full_sliced else partial_runtime
    runtime_record = "runtime_repeats.json" if full_sliced else "runtime_partial_comparison.json"
    saved_runtime = json.loads((evidence / runtime_record).read_text())
    if runtime != saved_runtime:
        raise ValueError("runtime comparison differs from the raw request records")
    if full_sliced and not runtime["memory_warning_gate_pass"]:
        raise ValueError("completed runtime repetition failed the memory-warning gate")
    if not full_sliced:
        failed_path = evidence / "raw/repeats/round_02/micro_00_fuzzy/submerge_only/summary.json"
        failed = json.loads(failed_path.read_text())
        if runtime["full_protocol_complete"] or runtime["full_memory_warning_gate_pass"] \
                or runtime["failed_arm_peak_mib"] != 14354 \
                or runtime["failed_summary_sha256"] != hashlib.sha256(failed_path.read_bytes()).hexdigest():
            raise ValueError("partial runtime must preserve the actual memory-warning failure")
    layer_summary, layer_rows = audit_layers(original)
    saved_layers = json.loads((evidence / "layer_audit/summary.json").read_text())
    for key, value in layer_summary.items():
        if key != "calibration_scope" and saved_layers[key] != value:
            raise ValueError(f"layer-screening summary mismatch: {key}")
    if read_jsonl(evidence / "layer_audit/layer_rows.jsonl") != layer_rows:
        raise ValueError("layer rows differ from the original plans and state records")
    calibration = saved_layers["calibration_scope"]
    if calibration["n_pairs"] != 412 or calibration["new_document_id_overlap"] \
            or calibration["new_pair_id_overlap"]:
        raise ValueError("calibration isolation audit failed")
    retrieval = verify_retrieval(evidence, original)
    return {
        "status": "review4_closure_reproduction_pass" if full_sliced
            else "review4_closure_reproduction_partial_memory_blocked",
        "runtime_record": runtime_record,
        "original_hybrid_logical_bytes": base["logical_bytes"],
        "quality": quality["summary"],
        "quality_path_checks": quality["path_checks"],
        "prefill_logical_bytes": quality["prefill_logical_bytes"],
        "runtime": runtime,
        "layer_screening": {key: value for key, value in saved_layers.items() if key != "calibration_scope"},
        "calibration_scope": calibration,
        "retrieval": retrieval["summary"],
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
        "quality_preservation_or_noninferiority_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = run(Path(args.root))
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
