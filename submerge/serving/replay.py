"""本地请求 trace 的复用类型分解；结果是无容量约束的离线分析上界。"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

from .candidate_index import CandidateIndex
from .schema import PromptEnvelope, token_ids_sha256


def _digest(values: Iterable[int]) -> bytes:
    payload = json.dumps(list(values), separators=(",", ":")).encode()
    return hashlib.blake2b(payload, digest_size=16).digest()


def _block_chain(token_ids: tuple[int, ...], block_size: int) -> list[tuple[bytes, int]]:
    output = []
    previous = b""
    for end in range(block_size, len(token_ids) + 1, block_size):
        previous = hashlib.blake2b(previous + _digest(token_ids[end - block_size:end]),
                                   digest_size=16).digest()
        output.append((previous, end))
    return output


def _shingles(token_ids: tuple[int, ...], width: int, step: int) -> set[bytes]:
    if not token_ids:
        return set()
    if len(token_ids) <= width:
        return {_digest(token_ids)}
    return {_digest(token_ids[start:start + width])
            for start in range(0, len(token_ids) - width + 1, step)}


@dataclass(frozen=True)
class RequestAnalysis:
    request_id: str
    category: str
    input_tokens: int
    reusable_prefix_tokens: int
    identical_chunk_tokens: int
    max_content_jaccard: float
    max_context_similarity: float | None
    max_question_similarity: float | None
    prefix_match_id: str | None
    content_match_id: str | None


class TraceReplayAnalyzer:
    def __init__(self, *, block_size: int = 128, shingle_width: int = 16,
                 shingle_step: int = 16, content_overlap_threshold: float = 0.5,
                 context_similarity_threshold: float = 0.85,
                 question_similarity_threshold: float = 0.9):
        if block_size < 1 or shingle_width < 1 or shingle_step < 1:
            raise ValueError("block/shingle sizes must be positive")
        for value in (content_overlap_threshold, context_similarity_threshold,
                      question_similarity_threshold):
            if not 0.0 <= value <= 1.0:
                raise ValueError("analysis thresholds must be in [0,1]")
        self.block_size = block_size
        self.shingle_width = shingle_width
        self.shingle_step = shingle_step
        self.content_overlap_threshold = content_overlap_threshold
        self.context_similarity_threshold = context_similarity_threshold
        self.question_similarity_threshold = question_similarity_threshold

    def analyze(self, requests: Iterable[PromptEnvelope]) -> tuple[dict, list[RequestAnalysis]]:
        prefix_index: dict[tuple[str, bytes], str] = {}
        full_prompt_index: dict[tuple[str, str], str] = {}
        chunk_index: dict[tuple[str, str], str] = {}
        shingle_index: dict[tuple[str, bytes], set[str]] = defaultdict(set)
        shingles_by_request: dict[str, set[bytes]] = {}
        embeddings = CandidateIndex(backend="python", index_version="trace_replay")
        rows: list[RequestAnalysis] = []
        seen_ids = set()

        for request in requests:
            if request.request_id in seen_ids:
                raise ValueError(f"duplicate request_id: {request.request_id}")
            seen_ids.add(request.request_id)
            domain = request.compatibility_key
            prefix_tokens = 0
            prefix_match = None
            full_hash = token_ids_sha256(request.prompt_token_ids)
            full_match = full_prompt_index.get((domain, full_hash))
            if full_match is not None:
                prefix_tokens, prefix_match = request.input_length, full_match
            chain = _block_chain(request.prompt_token_ids, self.block_size)
            for block_hash, end in chain:
                matched = prefix_index.get((domain, block_hash))
                if matched is not None and end > prefix_tokens:
                    prefix_tokens, prefix_match = end, matched

            chunk_tokens = 0
            chunk_match = None
            for chunk in request.context_chunks:
                matched = chunk_index.get((domain, chunk.content_hash))
                if matched is not None:
                    chunk_tokens += len(chunk.token_ids)
                    chunk_match = chunk_match or matched

            current_shingles = _shingles(
                tuple(t for chunk in request.context_chunks for t in chunk.token_ids),
                self.shingle_width, self.shingle_step)
            candidate_ids = set()
            for shingle in current_shingles:
                candidate_ids.update(shingle_index.get((domain, shingle), set()))
            max_jaccard = 0.0
            content_match = None
            for candidate_id in candidate_ids:
                other = shingles_by_request[candidate_id]
                union = len(current_shingles | other)
                score = len(current_shingles & other) / union if union else 0.0
                if score > max_jaccard:
                    max_jaccard, content_match = score, candidate_id

            max_context = None
            for chunk in request.context_chunks:
                if chunk.embedding is None:
                    continue
                found = embeddings.search(domain, chunk.embedding, field="context", top_k=1)
                if found and (max_context is None or found[0].score > max_context):
                    max_context = found[0].score
                    if chunk_match is None:
                        content_match = found[0].entry_id
            max_question = None
            if request.question_embedding is not None:
                found = embeddings.search(domain, request.question_embedding,
                                          field="question", top_k=1)
                if found:
                    max_question = found[0].score

            if full_match is not None:
                category = "full_duplicate"
            elif prefix_tokens > 0:
                category = "exact_prefix"
            elif chunk_tokens > 0:
                category = "chunk_reuse"
            elif (max_jaccard >= self.content_overlap_threshold
                  or (max_context is not None
                      and max_context >= self.context_similarity_threshold)):
                category = "submerge_candidate"
            elif max_question is not None and max_question >= self.question_similarity_threshold:
                category = "semantic_only"
            else:
                category = "no_reuse"
            rows.append(RequestAnalysis(
                request.request_id, category, request.input_length, prefix_tokens,
                chunk_tokens, max_jaccard, max_context, max_question,
                prefix_match, content_match))

            full_prompt_index.setdefault((domain, full_hash), request.request_id)
            for block_hash, _ in chain:
                prefix_index.setdefault((domain, block_hash), request.request_id)
            for chunk in request.context_chunks:
                chunk_index.setdefault((domain, chunk.content_hash), request.request_id)
                if chunk.embedding is not None:
                    embeddings.upsert(request.request_id, domain, chunk.embedding,
                                      field="context",
                                      vector_id=f"{request.request_id}:{chunk.chunk_id}")
            if request.question_embedding is not None:
                embeddings.upsert(request.request_id, domain, request.question_embedding,
                                  field="question", vector_id=f"{request.request_id}:question")
            shingles_by_request[request.request_id] = current_shingles
            for shingle in current_shingles:
                shingle_index[(domain, shingle)].add(request.request_id)

        counts = Counter(x.category for x in rows)
        total_tokens = sum(x.input_tokens for x in rows)
        summary = {
            "status": "offline_unbounded_history_upper_bound",
            "n_requests": len(rows),
            "category_counts": dict(sorted(counts.items())),
            "total_input_tokens": total_tokens,
            "reusable_prefix_tokens": sum(x.reusable_prefix_tokens for x in rows),
            "reusable_prefix_token_fraction": (sum(x.reusable_prefix_tokens for x in rows)
                                               / total_tokens if total_tokens else 0.0),
            "identical_chunk_tokens": sum(x.identical_chunk_tokens for x in rows),
            "analysis_parameters": {
                "block_size": self.block_size,
                "shingle_width": self.shingle_width,
                "shingle_step": self.shingle_step,
                "content_overlap_threshold": self.content_overlap_threshold,
                "context_similarity_threshold": self.context_similarity_threshold,
                "question_similarity_threshold": self.question_similarity_threshold,
            },
            "limitations": [
                "unbounded history and no eviction, TTL, loading cost or memory-pressure model",
                "shingle and embedding scores are candidate-analysis heuristics, not safety labels",
                "reusable token fractions are not TTFT or throughput speedup predictions",
            ],
        }
        return summary, rows


def analyses_to_dicts(rows: Iterable[RequestAnalysis]) -> list[dict]:
    return [asdict(x) for x in rows]
