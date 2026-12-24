#!/usr/bin/env python
"""Measure BGE candidate recovery, prefix-first coordination and FAISS scale latency."""
import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from submerge.serving.candidate_index import CandidateIndex
from submerge.serving.coordinator import CacheCoordinator, CoordinatorConfig
from submerge.serving.metadata import MetadataStore
from submerge.serving.prefix_index import TokenPrefixIndex
from submerge.serving.schema import ContextChunk
from submerge.serving.state_pool import StatePool
from submerge.workloads.course_qa import canonical_instruction_text, read_jsonl


def _percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def _summary(values) -> dict:
    return {"median_ms": statistics.median(values), "p95_ms": _percentile(values, 0.95),
            "queries_per_s": len(values) / (sum(values) / 1000)}


def _scale_benchmark(out: Path, n_vectors: int, n_queries: int, dimension: int) -> dict:
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(n_vectors, dimension)).astype(np.float32)
    queries = rng.normal(size=(n_queries, dimension)).astype(np.float32)
    output = {"n_vectors": n_vectors, "n_queries": n_queries, "dimension": dimension,
              "synthetic_scale_vectors": True, "backends": {}}
    exact_ids = None
    for backend in ("python", "faiss"):
        index = CandidateIndex(backend=backend, index_version="hybrid_scale_v1")
        start = time.perf_counter()
        for position, vector in enumerate(vectors):
            index.upsert(f"v_{position:06d}", "scale", vector, field="context")
        build_ms = (time.perf_counter() - start) * 1000
        latencies = []
        found_ids = []
        for query in queries:
            start = time.perf_counter()
            found = index.search("scale", query, field="context", top_k=10)
            latencies.append((time.perf_counter() - start) * 1000)
            found_ids.append([candidate.entry_id for candidate in found])
        if backend == "python":
            exact_ids = found_ids
        recall = statistics.mean(len(set(found) & set(expected)) / len(expected)
                                 for found, expected in zip(found_ids, exact_ids))
        output["backends"][backend] = {"build_ms": build_ms,
                                       "first_query_ms": latencies[0],
                                       **_summary(latencies), "recall_at_10": recall,
                                       "snapshot_written": False}
    output["faiss_over_python_median_speedup"] = (
        output["backends"]["python"]["median_ms"] / output["backends"]["faiss"]["median_ms"])
    return output


def run(args) -> None:
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite vector-index experiment")
    out.mkdir(parents=True, exist_ok=True)
    fuzzy = {row["request_id"]: row for row in read_jsonl(Path(args.dataset) / "requests.jsonl")}
    base = {row["request_id"]: row for row in read_jsonl(Path(args.base_dataset) / "requests.jsonl")}
    prefix_path = Path(args.dataset) / "prefix_requests.jsonl"
    if prefix_path.is_file():
        base.update({row["request_id"]: row for row in read_jsonl(prefix_path)})
    registry = json.loads(Path(args.registry).read_text())["registrations"]
    envelopes = {row["envelope"]["request_id"]: row["envelope"] for row in registry}
    cohorts = {row["envelope"]["request_id"]: row["cohort_id"] for row in registry}
    from submerge.serving.schema import PromptEnvelope
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.embedding_model, device="cpu")
    requests = fuzzy | base
    ids = sorted(envelopes)
    texts = [requests[request_id]["prompt_text"] for request_id in ids]
    questions = [requests[request_id]["question_text"] for request_id in ids]
    if args.canonicalize_instruction:
        canonicalization = []
        for request_id, text in zip(ids, texts):
            canonical = canonical_instruction_text(text)
            canonicalization.append({"request_id": request_id,
                                     "input_prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                     "canonical_prompt_sha256": hashlib.sha256(canonical.encode()).hexdigest()})
        (out / "canonicalization.json").write_text(json.dumps(
            canonicalization, ensure_ascii=False, indent=2) + "\n")
        texts = [canonical_instruction_text(text) for text in texts]
    start = time.perf_counter()
    context_vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    context_encode_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    question_vectors = model.encode(questions, normalize_embeddings=True, show_progress_bar=False)
    question_encode_ms = (time.perf_counter() - start) * 1000
    np.savez(out / "embeddings.npz", request_ids=np.asarray(ids),
             context=np.asarray(context_vectors, dtype=np.float32),
             question=np.asarray(question_vectors, dtype=np.float32), allow_pickle=False)
    index = CandidateIndex(backend="faiss", index_version="hybrid_bge_v1")
    coordinator = CacheCoordinator(index, MetadataStore(), StatePool(),
                                   prefix_cache=TokenPrefixIndex(block_size=16),
                                   config=CoordinatorConfig(min_submerge_tokens=1,
                                                            candidate_timeout_s=None,
                                                            allow_active_submerge=False))
    plans = []
    candidate_latencies = []
    cold_pending = defaultdict(list)
    for request_id in ids:
        request = requests[request_id]
        original = PromptEnvelope.from_dict(envelopes[request_id])
        position = ids.index(request_id)
        envelope = replace(original,
                           context_chunks=(ContextChunk("shared_context", original.prompt_token_ids,
                                                        embedding=tuple(map(float, context_vectors[position]))),),
                           question_embedding=tuple(map(float, question_vectors[position])))
        if args.native_eviction and request_id in fuzzy:
            coordinator.prefix_cache.clear()
        candidate_envelope = replace(envelope, question_embedding=None) \
            if args.candidate_fields == "context" else envelope
        plan = coordinator.prepare(candidate_envelope)
        if args.cold_cohort and request_id in fuzzy:
            pending = cold_pending[cohorts[request_id]]
            pending.append(envelope)
            if len(pending) == 2:
                for member in pending:
                    coordinator.register(member, {"request_id": member.request_id}, 1,
                                         descriptor_handle="coarse_candidate_only", shareable=True)
            elif len(pending) > 2:
                raise ValueError("cold-cohort vector protocol supports pairs only")
        else:
            coordinator.register(envelope, {"request_id": request_id}, 1,
                                 descriptor_handle="coarse_candidate_only", shareable=True)
        query = {"compatibility_key": envelope.compatibility_key,
                 "context": context_vectors[position], "question": question_vectors[position]}
        start = time.perf_counter()
        found = coordinator._candidates(candidate_envelope)
        candidate_latencies.append((time.perf_counter() - start) * 1000)
        plans.append({"request_id": request_id, "cohort_id": cohorts[request_id],
                      "mode": plan.mode.value, "candidate_ids": list(plan.candidate_ids),
                      "reused_prefix_tokens": plan.reused_prefix_tokens, "reason": plan.reason,
                      "post_registration_candidate_ids": list(found),
                      "active_submerge_activated": False, "query": query})
    if args.cold_cohort and any(len(group) != 2 for group in cold_pending.values()):
        raise ValueError("each cold cohort must contain exactly two requests")
    snapshot = index.save_snapshot(out / "candidate_snapshot")
    restored = CandidateIndex.load_snapshot(out / "candidate_snapshot", backend="faiss")
    if restored.num_vectors != index.num_vectors:
        raise ValueError("restored vector count differs")
    snapshot_checks = []
    for plan in plans:
        query = plan.pop("query")
        key = query["compatibility_key"]
        original_context = [x.entry_id for x in index.search(
            key, query["context"], field="context", top_k=8)]
        restored_context = [x.entry_id for x in restored.search(
            key, query["context"], field="context", top_k=8)]
        original_question = [x.entry_id for x in index.search(
            key, query["question"], field="question", top_k=8)]
        restored_question = [x.entry_id for x in restored.search(
            key, query["question"], field="question", top_k=8)]
        snapshot_checks.append(original_context == restored_context
                               and original_question == restored_question)
    if not all(snapshot_checks):
        raise ValueError("restored vector search results differ")
    fuzzy_ids = set(fuzzy)
    fuzzy_plans = [row for row in plans if row["request_id"] in fuzzy_ids]
    if args.native_eviction and any(row["mode"] == "PREFIX_REUSE" for row in fuzzy_plans):
        raise ValueError("fuzzy request reused a native prefix after eviction")
    candidate_plans = [row for row in fuzzy_plans if row["candidate_ids"]]
    prefix_hits = [row for row in plans if row["mode"] == "PREFIX_REUSE"]
    scale = _scale_benchmark(out, args.n_vectors, args.n_queries,
                             int(context_vectors.shape[1]))
    member_checks = []
    fuzzy_order = {row["request_id"]: index for index, row in enumerate(
        read_jsonl(Path(args.dataset).parent / "workload.jsonl"))
        if row["expected_path"] == "submerge"}
    for row in fuzzy_plans:
        previous = [other for other in fuzzy_plans if other["cohort_id"] == row["cohort_id"]
                    and other["request_id"] != row["request_id"]
                    and fuzzy_order[other["request_id"]] < fuzzy_order[row["request_id"]]]
        if not previous:
            continue
        expected = previous[-1]["request_id"]
        member_checks.append({"request_id": row["request_id"], "expected_candidate": expected,
                              "recall_at_8": expected in row["candidate_ids"],
                              "top1": bool(row["candidate_ids"]) and row["candidate_ids"][0] == expected})
    result = {
        "status": "hybrid_vector_index_complete",
        "candidate_fields": args.candidate_fields,
        "canonicalize_instruction": args.canonicalize_instruction,
        "baseline_comparison": None if not args.baseline_summary else {
            "path": args.baseline_summary,
            "coarse_member_recall_at_8": json.loads(Path(args.baseline_summary).read_text())["coarse_member_recall_at_8"],
            "coarse_member_top1_accuracy": json.loads(Path(args.baseline_summary).read_text())["coarse_member_top1_accuracy"]},
        "cold_cohort_prepare_before_register": bool(args.cold_cohort),
        "native_prefix_evictions": len(fuzzy_plans) if args.native_eviction else 0,
        "native_eviction_preserves_ann_candidates": bool(args.native_eviction),
        "embedding_model": args.embedding_model, "embedding_device": "cpu",
        "embedding_max_seq_length": model.max_seq_length,
        "embedding_truncation": "BGE sees at most 512 tokens; this is coarse retrieval only",
        "embedding_encoding_ms": {"context": context_encode_ms, "question": question_encode_ms,
                                  "total": context_encode_ms + question_encode_ms,
                                  "n_requests": len(ids)},
        "n_requests": len(plans), "n_fuzzy_requests": len(fuzzy_plans),
        "n_prefix_hits": len(prefix_hits),
        "prefix_reused_tokens": sum(row["reused_prefix_tokens"] for row in prefix_hits),
        "n_fuzzy_shadow_candidates": len(candidate_plans),
        "coarse_candidate_coverage": len(candidate_plans) / len(fuzzy_plans),
        "n_fuzzy_members_with_prior_candidate": len(member_checks),
        "coarse_member_recall_at_8": statistics.mean(row["recall_at_8"] for row in member_checks)
            if member_checks else None,
        "coarse_member_top1_accuracy": statistics.mean(row["top1"] for row in member_checks)
            if member_checks else None,
        "member_checks": member_checks,
        "snapshot": snapshot, "snapshot_reload_validated": True,
        "snapshot_search_results_identical": True, "n_snapshot_query_checks": len(snapshot_checks),
        "real_candidate_query_latency_ms": {**_summary(candidate_latencies),
                                            "first_query_includes_index_build": True,
                                            "embedding_encoding_excluded": True},
        "scale_benchmark": scale,
        "active_submerge_activated": False,
        "candidate_similarity_is_not_merge_certification": True,
        "production_performance_claim_allowed": False,
    }
    with (out / "plans.jsonl").open("w", encoding="utf-8") as handle:
        for row in plans:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base_dataset", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cold_cohort", action="store_true")
    parser.add_argument("--native_eviction", action="store_true")
    parser.add_argument("--candidate_fields", choices=("context_question", "context"),
                        default="context_question")
    parser.add_argument("--baseline_summary", default=None)
    parser.add_argument("--canonicalize_instruction", action="store_true")
    parser.add_argument("--embedding_model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--n_vectors", type=int, default=10000)
    parser.add_argument("--n_queries", type=int, default=100)
    args = parser.parse_args()
    if args.cold_cohort and args.native_eviction:
        raise SystemExit("cold-cohort and native-eviction protocols are mutually exclusive")
    if args.n_vectors < 64 or args.n_queries < 1:
        raise SystemExit("scale benchmark requires at least 64 vectors and one query")
    run(args)


if __name__ == "__main__":
    main()
