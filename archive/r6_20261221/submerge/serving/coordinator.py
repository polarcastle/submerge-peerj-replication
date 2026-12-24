"""统一缓存协调器：前缀优先、ANN 粗筛、认证前不启用 SubMerge。"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .candidate_index import CandidateIndex
from .metadata import MetadataStore
from .schema import (CacheEntry, CacheEntryState, PrefixMatch, PromptEnvelope,
                     ReuseMode, ReusePlan)
from .state_pool import StateLease, StatePool


class PrefixMatcher(Protocol):
    def match(self, envelope: PromptEnvelope) -> PrefixMatch | None: ...


class EmbeddingProvider(Protocol):
    def embed(self, envelope: PromptEnvelope) -> PromptEnvelope: ...


@dataclass(frozen=True)
class CoordinatorConfig:
    min_submerge_tokens: int = 2048
    top_k: int = 8
    candidate_timeout_s: float | None = 0.05
    submerge_shadow: bool = True
    allow_active_submerge: bool = False
    fallback_mode: ReuseMode = ReuseMode.FULL_KV

    def __post_init__(self) -> None:
        if self.min_submerge_tokens < 1 or not 1 <= self.top_k <= 1024:
            raise ValueError("invalid min_submerge_tokens or top_k")
        if self.candidate_timeout_s is not None and self.candidate_timeout_s <= 0:
            raise ValueError("candidate_timeout_s must be positive or None")
        if self.fallback_mode not in {ReuseMode.FULL_KV, ReuseMode.INDEPENDENT_SVD}:
            raise ValueError("fallback must be FULL_KV or INDEPENDENT_SVD")


class CacheCoordinator:
    def __init__(self, candidate_index: CandidateIndex, metadata: MetadataStore,
                 state_pool: StatePool, *, prefix_cache: PrefixMatcher | None = None,
                 embedder: EmbeddingProvider | None = None,
                 config: CoordinatorConfig | None = None):
        self.candidates = candidate_index
        self.metadata = metadata
        self.states = state_pool
        self.prefix_cache = prefix_cache
        self.embedder = embedder
        self.config = config or CoordinatorConfig()

    def _fallback(self, envelope: PromptEnvelope, reason: str,
                  candidate_ids: tuple[str, ...] = (),
                  candidate_versions: dict[str, int] | None = None) -> ReusePlan:
        return ReusePlan(envelope.request_id, envelope.compatibility_key,
                         self.config.fallback_mode, candidate_ids=candidate_ids,
                         candidate_versions=candidate_versions or {}, reason=reason)

    def prepare(self, envelope: PromptEnvelope) -> ReusePlan:
        if self.prefix_cache is not None:
            try:
                match = self.prefix_cache.match(envelope)
            except Exception:
                return self._fallback(envelope, "prefix_match_error")
            if match is not None:
                prefix_plan = self._prepare_prefix(envelope, match)
                if prefix_plan is not None:
                    return prefix_plan
        if envelope.input_length < self.config.min_submerge_tokens:
            return self._fallback(envelope, "below_submerge_min_tokens")
        if self.embedder is not None and self._needs_embeddings(envelope):
            try:
                envelope = self._embed(envelope)
            except Exception:
                return self._fallback(envelope, "embedding_error")
        try:
            candidates = self._candidates(envelope)
        except TimeoutError:
            return self._fallback(envelope, "candidate_timeout")
        except Exception:
            return self._fallback(envelope, "candidate_index_error")
        candidate_ids = tuple(candidates)
        if not candidate_ids:
            return self._fallback(envelope, "no_reusable_candidate")
        if self.config.submerge_shadow or self.config.allow_active_submerge:
            return ReusePlan(envelope.request_id, envelope.compatibility_key,
                             ReuseMode.SUBMERGE_SHADOW, self.config.fallback_mode,
                             candidate_ids=candidate_ids, candidate_versions=candidates,
                             reason="certification_pending")
        return self._fallback(envelope, "submerge_disabled", candidate_ids, candidates)

    def _prepare_prefix(self, envelope: PromptEnvelope, match: PrefixMatch) -> ReusePlan | None:
        if not 0 < match.reused_prefix_tokens <= envelope.input_length:
            return None
        if match.estimated_load_ms < 0 or match.estimated_recompute_ms < 0:
            return None
        if match.estimated_load_ms >= match.estimated_recompute_ms:
            return None
        entry = self.metadata.get_entry(match.entry_id)
        now = time.time()
        if (entry is None or entry.compatibility_key != envelope.compatibility_key
                or entry.state_handle != match.state_handle
                or entry.state_version != match.state_version
                or entry.state != CacheEntryState.ACTIVE
                or (entry.expires_at is not None and entry.expires_at <= now)):
            return None
        try:
            self.states.acquire(envelope.request_id, match.state_handle,
                                match.state_version, envelope.compatibility_key)
        except (KeyError, RuntimeError, PermissionError):
            return None
        return ReusePlan(envelope.request_id, envelope.compatibility_key,
                         ReuseMode.PREFIX_REUSE, self.config.fallback_mode,
                         cache_entry_id=entry.entry_id,
                         reused_prefix_tokens=match.reused_prefix_tokens,
                         state_handle=match.state_handle, state_version=match.state_version,
                         reason="exact_prefix_hit")

    @staticmethod
    def _needs_embeddings(envelope: PromptEnvelope) -> bool:
        return (envelope.question_embedding is None
                or any(x.embedding is None for x in envelope.context_chunks))

    def _embed(self, envelope: PromptEnvelope) -> PromptEnvelope:
        embedded = self.embedder.embed(envelope)
        if (embedded.request_id != envelope.request_id
                or embedded.compatibility_key != envelope.compatibility_key):
            raise ValueError("embedding provider changed request identity or compatibility domain")
        return embedded

    def _candidates(self, envelope: PromptEnvelope) -> dict[str, int]:
        deadline = (None if self.config.candidate_timeout_s is None else
                    time.monotonic() + self.config.candidate_timeout_s)
        best: dict[str, tuple[float, int]] = {}
        queries = [(x.embedding, "context") for x in envelope.context_chunks
                   if x.embedding is not None]
        if envelope.question_embedding is not None:
            queries.append((envelope.question_embedding, "question"))
        for vector, field in queries:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("candidate retrieval deadline")
            found = self.candidates.search(envelope.compatibility_key, vector,
                                           field=field, top_k=self.config.top_k,
                                           timeout_s=remaining)
            for candidate in found:
                entry = self.metadata.get_entry(candidate.entry_id)
                if (entry is None or entry.compatibility_key != envelope.compatibility_key
                        or entry.state != CacheEntryState.ACTIVE or not entry.descriptor_handle
                        or entry.generation < 1 or candidate.generation != entry.state_version
                        or (entry.expires_at is not None and entry.expires_at <= time.time())):
                    continue
                if not self.states.is_usable(entry.state_handle, entry.state_version,
                                             envelope.compatibility_key):
                    continue
                previous = best.get(candidate.entry_id, (-1.0, entry.state_version))
                if candidate.score > previous[0]:
                    best[candidate.entry_id] = (candidate.score, entry.state_version)
        ordered = sorted(best, key=lambda x: (-best[x][0], x))
        return {x: best[x][1] for x in ordered[:self.config.top_k]}

    def activate_submerge(self, plan: ReusePlan, *, candidate_id: str,
                          certification_passed: bool, expected_net_bytes: int) -> ReusePlan:
        if plan.mode != ReuseMode.SUBMERGE_SHADOW:
            raise ValueError("only a SUBMERGE_SHADOW plan can be activated")
        if candidate_id not in plan.candidate_ids:
            raise ValueError("selected candidate was not returned by prepare")
        if not self.config.allow_active_submerge:
            return replace(plan, mode=self.config.fallback_mode,
                           expected_net_bytes=expected_net_bytes,
                           reason="active_submerge_disabled")
        if not certification_passed or expected_net_bytes <= 0:
            return replace(plan, mode=self.config.fallback_mode,
                           expected_net_bytes=expected_net_bytes,
                           reason="certification_or_net_gain_failed")
        entry = self.metadata.get_entry(candidate_id)
        expected_version = plan.candidate_versions.get(candidate_id)
        if (entry is None or entry.compatibility_key != plan.compatibility_key
                or entry.state != CacheEntryState.ACTIVE
                or entry.state_version != expected_version or not entry.descriptor_handle
                or (entry.expires_at is not None and entry.expires_at <= time.time())):
            return replace(plan, mode=self.config.fallback_mode,
                           expected_net_bytes=expected_net_bytes,
                           reason="candidate_changed_after_certification")
        try:
            self.states.acquire(plan.request_id, entry.state_handle, entry.state_version,
                                plan.compatibility_key)
        except (KeyError, RuntimeError, PermissionError):
            return replace(plan, mode=self.config.fallback_mode,
                           expected_net_bytes=expected_net_bytes,
                           reason="candidate_pin_failed")
        return replace(plan, mode=ReuseMode.SUBMERGE, candidate_ids=(candidate_id,),
                       candidate_versions={candidate_id: entry.state_version},
                       cache_entry_id=candidate_id, state_handle=entry.state_handle,
                       state_version=entry.state_version, expected_net_bytes=expected_net_bytes,
                       reason="certified_positive_gain")

    def register(self, envelope: PromptEnvelope, state_value: Any, num_bytes: int, *,
                 descriptor_handle: str = "", shareable: bool = False,
                 bytes_by_component: dict[str, int] | None = None,
                 expires_at: float | None = None) -> CacheEntry:
        if self.embedder is not None and self._needs_embeddings(envelope):
            envelope = self._embed(envelope)
        lease = self.states.register(envelope.compatibility_key, state_value, num_bytes)
        entry = CacheEntry(envelope.request_id, envelope.compatibility_key,
                           lease.state_handle, lease.state_version,
                           descriptor_handle=descriptor_handle,
                           bytes_by_component=(bytes_by_component if bytes_by_component is not None
                                               else {"total": num_bytes}),
                           expires_at=expires_at)
        indexed = False
        try:
            self.metadata.insert_entry(entry)
            eligible = (shareable and bool(descriptor_handle)
                        and envelope.input_length >= self.config.min_submerge_tokens)
            if eligible:
                for chunk in envelope.context_chunks:
                    if chunk.embedding is not None:
                        self.candidates.upsert(
                            entry.entry_id, entry.compatibility_key, chunk.embedding,
                            field="context", vector_id=f"{entry.entry_id}:{chunk.chunk_id}",
                            generation=entry.state_version)
                        indexed = True
                if envelope.question_embedding is not None:
                    self.candidates.upsert(
                        entry.entry_id, entry.compatibility_key, envelope.question_embedding,
                        field="question", vector_id=f"{entry.entry_id}:question",
                        generation=entry.state_version)
                    indexed = True
            if self.prefix_cache is not None and hasattr(self.prefix_cache, "register"):
                self.prefix_cache.register(envelope, entry)
            return entry
        except Exception:
            if indexed:
                self.candidates.remove_entry(entry.entry_id, entry.compatibility_key)
            self.metadata.delete_entry(entry.entry_id)
            self.states.terminate(entry.state_handle, entry.state_version)
            raise

    def release(self, plan: ReusePlan) -> bool:
        if plan.mode not in {ReuseMode.PREFIX_REUSE, ReuseMode.SUBMERGE} \
                or plan.cache_entry_id is None:
            return False
        return self.release_entry(plan.cache_entry_id, plan.request_id)

    def release_entry(self, entry_id: str, request_id: str) -> bool:
        entry = self.metadata.get_entry(entry_id)
        if entry is None:
            return False
        released = self.states.release(StateLease(request_id, entry.state_handle,
                                                  entry.state_version))
        refcount = self.states.refcount(entry.state_handle, entry.state_version)
        if entry.state == CacheEntryState.DRAINING and refcount == 0:
            self.states.terminate(entry.state_handle, entry.state_version)
            self.metadata.delete_entry(entry_id)
            self.candidates.remove_entry(entry_id, entry.compatibility_key)
            return released
        updated = replace(entry, refcount=refcount, last_active_at=time.time())
        self.metadata.update_entry(updated, entry.generation)
        return released

    def evict(self, entry_id: str) -> bool:
        entry = self.metadata.get_entry(entry_id)
        if entry is None:
            self.candidates.remove_entry(entry_id)
            return False
        self.candidates.remove_entry(entry_id, entry.compatibility_key)
        try:
            self.states.drain(entry.state_handle, entry.state_version)
        except KeyError:
            self.metadata.delete_entry(entry_id)
            return True
        refcount = self.states.refcount(entry.state_handle, entry.state_version)
        if refcount == 0:
            self.states.terminate(entry.state_handle, entry.state_version)
            self.metadata.delete_entry(entry_id)
            return True
        self.metadata.update_entry(replace(entry, state=CacheEntryState.DRAINING,
                                           refcount=refcount), entry.generation)
        return False

    def expire_due(self, now: float | None = None) -> list[str]:
        expired = self.metadata.expire_due(now)
        for entry in expired:
            self.evict(entry.entry_id)
        return [x.entry_id for x in expired]
