"""Pre-registered prompt scopes for controlled vLLM cohort experiments."""
from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from ..serving.schema import PromptEnvelope, token_ids_sha256


@dataclass(frozen=True)
class RequestRegistration:
    envelope: PromptEnvelope
    cohort_id: str
    master_request_id: str
    merge_policy: str = "principal_angle"
    layer_mask: tuple[tuple[int, bool], ...] | None = None
    plan_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.cohort_id.strip() or not self.master_request_id.strip():
            raise ValueError("cohort_id and master_request_id must be non-empty")
        if self.merge_policy not in ("principal_angle", "frozen_rc_psm", "prefix_only"):
            raise ValueError("unknown cohort merge policy")
        if self.layer_mask is not None:
            normalized = tuple(sorted((int(layer), bool(keep)) for layer, keep in self.layer_mask))
            if len({layer for layer, _ in normalized}) != len(normalized):
                raise ValueError("duplicate layer in frozen merge mask")
            object.__setattr__(self, "layer_mask", normalized)
        if self.merge_policy == "frozen_rc_psm" and not self.plan_sha256:
            raise ValueError("frozen RC-PSM registration requires plan_sha256")

    @property
    def content_hash(self) -> str:
        return token_ids_sha256(self.envelope.prompt_token_ids)

    def public_record(self) -> dict:
        return {"request_id": self.envelope.request_id, **self.scope_record()}

    def scope_record(self) -> dict:
        return {
            "content_hash": self.content_hash,
            "tenant_id": self.envelope.tenant_id,
            "system_scope_id": self.envelope.system_scope_id,
            "compatibility_key": self.envelope.compatibility_key,
            "cohort_id": self.cohort_id,
            "master_request_id": self.master_request_id,
            "merge_policy": self.merge_policy,
            "layer_mask": self.layer_mask,
            "plan_sha256": self.plan_sha256,
        }


class PromptRegistry:
    def __init__(self, registrations=()):
        self._by_hash: dict[str, RequestRegistration] = {}
        self._registrations: list[RequestRegistration] = []
        self._request_ids: set[str] = set()
        for registration in registrations:
            if not isinstance(registration, RequestRegistration):
                raise TypeError("registrations must contain RequestRegistration objects")
            request_id = registration.envelope.request_id
            if request_id in self._request_ids:
                raise ValueError(f"duplicate request_id: {request_id}")
            self._request_ids.add(request_id)
            content_hash = registration.content_hash
            previous = self._by_hash.get(content_hash)
            if previous is not None and previous.scope_record() != registration.scope_record():
                raise ValueError("identical prompt tokens map to incompatible request scopes")
            if previous is None:
                self._by_hash[content_hash] = registration
            self._registrations.append(registration)

    def lookup(self, token_ids) -> RequestRegistration | None:
        return self._by_hash.get(token_ids_sha256(token_ids))

    @property
    def registrations(self) -> tuple[RequestRegistration, ...]:
        return tuple(self._registrations)

    def evaluate_pair(self, member_token_ids, master_token_ids) -> dict:
        member = self.lookup(member_token_ids)
        master = self.lookup(master_token_ids)
        if member is None or master is None:
            return {"allow_merge": False, "reason": "unregistered_prompt",
                    "fallback": "independent_svd"}
        if member.merge_policy == "prefix_only" or master.merge_policy == "prefix_only":
            return {"allow_merge": False, "reason": "prefix_only_path",
                    "fallback": "native_prefix"}
        if member.envelope.compatibility_key != master.envelope.compatibility_key:
            return {"allow_merge": False, "reason": "compatibility_mismatch",
                    "fallback": "independent_svd"}
        if member.cohort_id != master.cohort_id:
            return {"allow_merge": False, "reason": "cohort_mismatch",
                    "fallback": "independent_svd"}
        if member.master_request_id != master.envelope.request_id \
                or master.master_request_id != master.envelope.request_id:
            return {"allow_merge": False, "reason": "master_mismatch",
                    "fallback": "independent_svd"}
        return {
            "allow_merge": True,
            "reason": "registered_cohort",
            "fallback": None,
            "cohort_id": member.cohort_id,
            "master_request_id": master.envelope.request_id,
            "compatibility_key": member.envelope.compatibility_key,
            "requires_risk_certification": True,
        }

    def manifest(self) -> list[dict]:
        records = []
        for content_hash, registration in self._by_hash.items():
            record = registration.public_record()
            record["request_ids"] = sorted(
                item.envelope.request_id for item in self._registrations
                if item.content_hash == content_hash)
            records.append(record)
        return sorted(records,
                      key=lambda row: (row["cohort_id"], row["master_request_id"], row["request_id"]))


def load_prompt_registry(path=None) -> PromptRegistry:
    selected = path or os.environ.get("SUBMERGE_PROMPT_REGISTRY_FILE")
    if not selected:
        return PromptRegistry()
    payload = json.loads(Path(selected).read_text())
    registrations = [RequestRegistration(
        PromptEnvelope.from_dict(row["envelope"]), row["cohort_id"], row["master_request_id"],
        merge_policy=row.get("merge_policy", "principal_angle"),
        layer_mask=row.get("layer_mask"), plan_sha256=row.get("plan_sha256"))
                     for row in payload["registrations"]]
    return PromptRegistry(registrations)


@dataclass(frozen=True)
class RequestBatchRow:
    start: int
    end: int
    sequence_tokens: int
    block_id: int
    is_prefill: bool
    block_ids: tuple[int, ...] = ()
    cached_prefix: bool = False
    request_key: str | None = None

    @property
    def query_tokens(self) -> int:
        return self.end - self.start


def _as_list(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def parse_request_batch(metadata, token_count: int, *, allow_cached_prefix: bool = False,
                        request_ids=None) -> list[RequestBatchRow]:
    query_start = _as_list(metadata.query_start_loc)
    sequence_lengths = _as_list(metadata.seq_lens)
    block_table = _as_list(metadata.block_table)
    if token_count <= 0 or len(query_start) < 2 or query_start[0] != 0 \
            or query_start[-1] != token_count:
        raise ValueError("invalid query token range")
    count = len(sequence_lengths)
    if len(query_start) != count + 1 or len(block_table) != count:
        raise ValueError("request metadata sizes do not match")
    if request_ids is not None:
        request_ids = [str(request_id) for request_id in request_ids]
        if len(request_ids) != count or any(not request_id for request_id in request_ids) \
                or len(set(request_ids)) != count:
            raise ValueError("request IDs must uniquely match batch rows")
    rows = []
    block_ids = []
    for index, sequence_tokens in enumerate(sequence_lengths):
        start, end = int(query_start[index]), int(query_start[index + 1])
        query_tokens = end - start
        sequence_tokens = int(sequence_tokens)
        if query_tokens <= 0 or sequence_tokens < query_tokens:
            raise ValueError("invalid per-request query or sequence length")
        is_prefill = sequence_tokens == query_tokens
        if not is_prefill and query_tokens != 1 and not allow_cached_prefix:
            raise NotImplementedError("cached prefixes and chunked prefill are not supported")
        cached_prefix = not is_prefill and query_tokens > 1
        if not block_table[index]:
            raise ValueError("request has no KV block identity")
        block_id = int(block_table[index][0])
        block_ids.append(block_id)
        rows.append(RequestBatchRow(start, end, sequence_tokens, block_id, is_prefill,
                                    tuple(int(block) for block in block_table[index]),
                                    cached_prefix=cached_prefix,
                                    request_key=request_ids[index] if request_ids is not None else None))
    if len(set(block_ids)) != len(block_ids):
        if not allow_cached_prefix:
            raise ValueError("block identity shared by concurrent requests")
        counts = Counter(block for row in rows for block in row.block_ids)
        for index, row in enumerate(rows):
            unique = [block for block in row.block_ids if counts[block] == 1]
            if unique:
                rows[index] = replace(row, block_id=unique[-1])
    return rows


@dataclass(frozen=True)
class RequestIdentity:
    block_id: int
    generation: int
    registration: RequestRegistration | None
    active: bool = True

    @property
    def content_hash(self) -> str | None:
        return self.registration.content_hash if self.registration is not None else None

    @property
    def compatibility_key(self) -> str | None:
        return self.registration.envelope.compatibility_key \
            if self.registration is not None else None


class BlockRequestTracker:
    def __init__(self, registry: PromptRegistry | None = None):
        self.registry = registry or PromptRegistry()
        self._identities: dict[int, RequestIdentity] = {}

    def begin_prefill(self, block_id: int, token_ids) -> RequestIdentity:
        if type(block_id) is not int or block_id < 0:
            raise ValueError("block_id must be a non-negative integer")
        previous = self._identities.get(block_id)
        generation = previous.generation + 1 if previous is not None else 1
        identity = RequestIdentity(block_id, generation,
                                   self.registry.lookup(token_ids) if token_ids is not None else None)
        self._identities[block_id] = identity
        return identity

    def get(self, block_id: int) -> RequestIdentity:
        identity = self._identities.get(block_id)
        if identity is None or not identity.active:
            raise KeyError(f"unknown or retired request block: {block_id}")
        return identity

    def retire(self, block_id: int) -> None:
        identity = self.get(block_id)
        self._identities[block_id] = RequestIdentity(
            identity.block_id, identity.generation, identity.registration, active=False)

    def manifest(self) -> list[dict]:
        return [{"block_id": identity.block_id, "generation": identity.generation,
                 "active": identity.active, "content_hash": identity.content_hash,
                 "compatibility_key": identity.compatibility_key}
                for _, identity in sorted(self._identities.items())]

