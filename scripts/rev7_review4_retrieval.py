#!/usr/bin/env python
"""Repeat closed-set retrieval and measure document-excluded false candidates."""
import argparse
from dataclasses import replace
import hashlib
import json
import statistics
import sys
import time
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


def load_vectors(path: Path) -> tuple[dict[str, tuple[float, ...]], dict]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            ids = [str(value) for value in data["request_ids"]]
            matrix = np.asarray(data["context"], dtype=np.float32)
        source = {"format": "float32_npz", "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    else:
        payload = json.loads(path.read_text())
        ids = [row["request_id"] for row in payload["vectors"]]
        matrix = np.asarray([row["context"] for row in payload["vectors"]], dtype=np.float32)
        source = {"format": "float32_json", "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if matrix.shape != (24, 768) or len(set(ids)) != 24:
        raise ValueError("the frozen canonical retrieval set must contain 24 distinct 768-dimensional contexts")
    return {request_id: tuple(map(float, vector)) for request_id, vector in zip(ids, matrix)}, source


def export_vectors(vectors: dict[str, tuple[float, ...]], path: Path, source: dict) -> None:
    if path.exists():
        raise FileExistsError("refuse to overwrite exported retrieval vectors")
    rows = [{"request_id": request_id, "context": np.asarray(vector, dtype=np.float32).tolist()}
            for request_id, vector in sorted(vectors.items())]
    path.write_text(json.dumps({"dtype": "float32", "source": source, "vectors": rows}) + "\n")


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"n": len(values), "median_ms": statistics.median(values),
            "p95_ms": ordered[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))],
            "max_ms": max(values)}


def coordinator() -> CacheCoordinator:
    return CacheCoordinator(CandidateIndex(backend="faiss", index_version="review4_retrieval_v1"),
                            MetadataStore(), StatePool(), prefix_cache=TokenPrefixIndex(block_size=16),
                            config=CoordinatorConfig(min_submerge_tokens=1, candidate_timeout_s=None,
                                                     allow_active_submerge=False))


def collect_retrieval(source: Path, vector_path: Path, *, measure_encoding: bool,
                      embedding_model: str = "BAAI/bge-base-en-v1.5") -> tuple[dict, dict[str, tuple[float, ...]], dict]:
    cached, vector_source = load_vectors(vector_path)
    requests = {}
    registrations = {}
    expected_target = {}
    fuzzy_ids = set()
    for index in range(6):
        root = source / f"micro_{index:02d}"
        for name in ("requests.jsonl", "prefix_requests.jsonl"):
            path = root / "dataset" / name
            if path.is_file():
                for row in read_jsonl(path):
                    requests[row["request_id"]] = row
        from submerge.eval.vllm_request_registry import load_prompt_registry
        registry = load_prompt_registry(root / "registry_final.json")
        for registration in registry.registrations:
            registrations[registration.envelope.request_id] = registration
        plan = read_jsonl(root / "plan/plans.jsonl")[0]
        member_id = next(key for key, value in plan["members"].items() if value["role"] == "member")
        expected_target[member_id] = plan["master_request_id"]
        for row in read_jsonl(root / "workload.jsonl"):
            if row["phase"] == "measurement" and row["expected_path"] == "submerge":
                fuzzy_ids.add(row["request_id"])
    ids = sorted(registrations)
    if len(requests) != 24 or len(registrations) != 24 or len(fuzzy_ids) != 12:
        raise ValueError("retrieval input scope differs from the frozen 24-request registry")
    vectors = dict(cached)
    encoding_ms = {request_id: None for request_id in ids}
    embedding_differences = {}
    model = None
    if measure_encoding:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(embedding_model, device="cpu")
        if model.max_seq_length != 512:
            raise ValueError("unexpected BGE truncation setting")
        for request_id in ids:
            text = canonical_instruction_text(requests[request_id]["prompt_text"])
            start = time.perf_counter()
            encoded = model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
            encoding_ms[request_id] = (time.perf_counter() - start) * 1000
            vectors[request_id] = tuple(map(float, np.asarray(encoded, dtype=np.float32)))
            embedding_differences[request_id] = float(np.max(np.abs(
                np.asarray(vectors[request_id], dtype=np.float32)
                - np.asarray(cached[request_id], dtype=np.float32))))
    mask_by_member = {}
    for index in range(6):
        plan = read_jsonl(source / f"micro_{index:02d}/plan/plans.jsonl")[0]
        for request_id, row in plan["members"].items():
            mask_by_member[request_id] = bool(row["layer_mask"] and any(row["layer_mask"].values()))
    coordinator_by_id = {}
    for index in range(6):
        root = source / f"micro_{index:02d}"
        from submerge.eval.vllm_request_registry import load_prompt_registry
        coordinator_by_id.update({row.envelope.request_id: root / "registry_final.json"
                                  for row in load_prompt_registry(root / "registry_final.json").registrations})

    def evaluate(query_id, candidate_ids):
        from submerge.eval.vllm_request_registry import load_prompt_registry
        registry = load_prompt_registry(coordinator_by_id[query_id])
        values = []
        for candidate_id in candidate_ids:
            candidate = registrations[candidate_id]
            evaluation = registry.evaluate_pair(registrations[query_id].envelope.prompt_token_ids,
                                                candidate.envelope.prompt_token_ids)
            scope_pass = bool(evaluation["allow_merge"])
            frozen_pass = scope_pass and mask_by_member.get(query_id, False)
            values.append({"candidate_id": candidate_id,
                           "scope_reason": evaluation["reason"], "scope_pass": scope_pass,
                           "frozen_mask_pass": frozen_pass,
                           "rc_psm_evaluated": scope_pass})
        return values

    engine = coordinator()
    plans = []
    original = {row["request_id"]: row for row in read_jsonl(
        source / "vector_index_context_only_canonical/plans.jsonl")}
    for request_id in ids:
        registration = registrations[request_id]
        envelope = replace(registration.envelope, context_chunks=(ContextChunk(
            "shared_context", registration.envelope.prompt_token_ids,
            embedding=vectors[request_id]),), question_embedding=None)
        if request_id in fuzzy_ids:
            engine.prefix_cache.clear()
        total_start = time.perf_counter()
        prepare_start = time.perf_counter()
        plan = engine.prepare(envelope)
        prepare_ms = (time.perf_counter() - prepare_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000
        if encoding_ms[request_id] is not None:
            total_ms += encoding_ms[request_id]
        engine.register(envelope, {"request_id": request_id}, 1,
                        descriptor_handle="coarse_candidate_only", shareable=True)
        checks = evaluate(request_id, list(plan.candidate_ids))
        target = expected_target.get(request_id)
        plans.append({"request_id": request_id, "candidate_ids": list(plan.candidate_ids),
                      "candidate_count": len(plan.candidate_ids), "mode": plan.mode.value,
                      "expected_target": target,
                      "target_recall_at_8": target in plan.candidate_ids if target else None,
                      "target_top1": bool(plan.candidate_ids) and plan.candidate_ids[0] == target
                          if target else None,
                      "eligible_after_scope_and_frozen_mask": [row for row in checks if row["frozen_mask_pass"]],
                      "candidate_checks": checks, "embedding_ms": encoding_ms[request_id],
                      "prepare_ms": prepare_ms, "embedding_plus_prepare_ms": total_ms,
                      "candidate_ids_match_original": list(plan.candidate_ids) == original[request_id]["candidate_ids"]})
    lodo = []
    for request_id in sorted(fuzzy_ids):
        query_doc = requests[request_id]["source_doc_id"]
        engine = coordinator()
        for candidate_id in ids:
            if requests[candidate_id]["source_doc_id"] == query_doc:
                continue
            registration = registrations[candidate_id]
            envelope = replace(registration.envelope, context_chunks=(ContextChunk(
                "shared_context", registration.envelope.prompt_token_ids,
                embedding=vectors[candidate_id]),), question_embedding=None)
            engine.register(envelope, {"request_id": candidate_id}, 1,
                            descriptor_handle="coarse_candidate_only", shareable=True)
        registration = registrations[request_id]
        envelope = replace(registration.envelope, context_chunks=(ContextChunk(
            "shared_context", registration.envelope.prompt_token_ids,
            embedding=vectors[request_id]),), question_embedding=None)
        engine.prefix_cache.clear()
        start = time.perf_counter()
        plan = engine.prepare(envelope)
        latency_ms = (time.perf_counter() - start) * 1000
        checks = evaluate(request_id, list(plan.candidate_ids))
        lodo.append({"request_id": request_id, "excluded_document_id": query_doc,
                     "candidate_count": len(plan.candidate_ids), "candidate_ids": list(plan.candidate_ids),
                     "intended_prior_member_in_index": False, "native_prefix_cleared": True,
                     "queries_with_false_candidate": bool(plan.candidate_ids),
                     "final_eligible_candidates": [row for row in checks if row["frozen_mask_pass"]],
                     "candidate_checks": checks, "query_ms": latency_ms})
    members = [row for row in plans if row["expected_target"]]
    fresh_times = [row["embedding_plus_prepare_ms"] for row in plans if row["embedding_ms"] is not None]
    result = {
        "status": "review4_retrieval_audit_complete",
        "claim_scope": "closed-set candidate retrieval check on the same 12 synthetic-template documents",
        "closed_set": {
            "n_queries": len(plans), "n_fuzzy_queries": len(fuzzy_ids),
            "n_target_members": len(members),
            "target_recall_at_8": statistics.mean(row["target_recall_at_8"] for row in members),
            "target_top1": statistics.mean(row["target_top1"] for row in members),
            "mean_candidate_count": statistics.mean(row["candidate_count"] for row in plans),
            "final_eligible_member_count": sum(bool(row["eligible_after_scope_and_frozen_mask"]) for row in members),
            "candidate_ids_match_original": sum(row["candidate_ids_match_original"] for row in plans),
            "rows": plans,
        },
        "leave_one_document_out": {
            "n_fuzzy_queries": len(lodo),
            "recovery": "undefined because all same-document states, including the intended prior member, are removed",
            "queries_with_any_returned_candidate": sum(row["queries_with_false_candidate"] for row in lodo),
            "mean_returned_candidate_count": statistics.mean(row["candidate_count"] for row in lodo),
            "final_eligible_candidates": sum(len(row["final_eligible_candidates"]) for row in lodo),
            "query_latency": distribution([row["query_ms"] for row in lodo]),
            "rows": lodo,
        },
        "embedding": {"model": embedding_model, "device": "cpu", "max_seq_length": 512,
                      "per_request_reencoded": measure_encoding,
                      "max_absolute_difference_from_cached": max(embedding_differences.values(), default=None),
                      "encoding_latency": distribution([row["embedding_ms"] for row in plans
                                                         if row["embedding_ms"] is not None])
                          if measure_encoding else None,
                      "embedding_plus_prepare_latency": distribution(fresh_times) if fresh_times else None,
                      "model_loading_excluded": True,
                      "scope": "per-request encoding and prefix/candidate preparation; state registration and vLLM generation excluded"},
        "frozen_vectors": vector_source,
        "candidate_similarity_is_not_merge_certification": True,
        "natural_or_open_set_recall_claim_allowed": False,
        "production_performance_claim_allowed": False,
    }
    return result, vectors, vector_source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--measure_encoding", action="store_true")
    parser.add_argument("--embedding_model", default="BAAI/bge-base-en-v1.5")
    args = parser.parse_args()
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite retrieval audit")
    out.mkdir(parents=True, exist_ok=True)
    result, vectors, vector_source = collect_retrieval(Path(args.source), Path(args.vectors),
                                                       measure_encoding=args.measure_encoding,
                                                       embedding_model=args.embedding_model)
    export_vectors(vectors, out / "retrieval_vectors.json", vector_source)
    result["exported_vectors_sha256"] = hashlib.sha256((out / "retrieval_vectors.json").read_bytes()).hexdigest()
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
