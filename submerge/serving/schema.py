"""在线缓存的请求、兼容域、状态和决策数据结构。"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


def _required(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _tokens(values: tuple[int, ...], name: str, *, allow_empty: bool = False) -> None:
    if not isinstance(values, tuple) or any(type(x) is not int or x < 0 for x in values):
        raise ValueError(f"{name} must be a tuple of non-negative integers")
    if not allow_empty and not values:
        raise ValueError(f"{name} must not be empty")


def _embedding(values: tuple[float, ...] | None, name: str) -> None:
    if values is None:
        return
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{name} must be a non-empty tuple or None")
    if any(not math.isfinite(float(x)) for x in values):
        raise ValueError(f"{name} must contain only finite values")


def token_ids_sha256(token_ids: tuple[int, ...] | list[int]) -> str:
    _tokens(tuple(token_ids), "token_ids")
    payload = json.dumps(list(token_ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


class ReuseMode(str, Enum):
    FULL_KV = "FULL_KV"
    PREFIX_REUSE = "PREFIX_REUSE"
    INDEPENDENT_SVD = "INDEPENDENT_SVD"
    SUBMERGE_SHADOW = "SUBMERGE_SHADOW"
    SUBMERGE = "SUBMERGE"


class CacheEntryState(str, Enum):
    ACTIVE = "ACTIVE"
    DRAINING = "DRAINING"
    TERMINATED = "TERMINATED"


@dataclass(frozen=True)
class ContextChunk:
    chunk_id: str
    token_ids: tuple[int, ...]
    content_hash: str = ""
    embedding: tuple[float, ...] | None = None
    text: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        _required(self.chunk_id, "chunk_id")
        _tokens(self.token_ids, "token_ids")
        _embedding(self.embedding, "embedding")
        if not self.content_hash:
            object.__setattr__(self, "content_hash", token_ids_sha256(self.token_ids))
        elif len(self.content_hash) != 64:
            raise ValueError("content_hash must be a SHA-256 hex digest")

    def to_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "token_ids": list(self.token_ids),
            "content_hash": self.content_hash,
            "embedding": list(self.embedding) if self.embedding is not None else None,
        }
        if include_text:
            result["text"] = self.text
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContextChunk":
        return cls(
            chunk_id=data["chunk_id"],
            token_ids=tuple(data["token_ids"]),
            content_hash=data.get("content_hash", ""),
            embedding=tuple(data["embedding"]) if data.get("embedding") is not None else None,
            text=data.get("text", ""),
        )


@dataclass(frozen=True)
class PromptEnvelope:
    request_id: str
    tenant_id: str
    system_scope_id: str
    model_key: str
    tokenizer_hash: str
    chat_template_hash: str
    prompt_token_ids: tuple[int, ...]
    context_chunks: tuple[ContextChunk, ...] = ()
    question_token_ids: tuple[int, ...] = ()
    question_text: str = ""
    question_embedding: tuple[float, ...] | None = None
    adapter_id: str = ""
    rope_config_hash: str = ""
    dtype: str = "bf16"
    generation_config: dict[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        for name in ("request_id", "tenant_id", "system_scope_id", "model_key",
                     "tokenizer_hash", "chat_template_hash", "dtype"):
            _required(getattr(self, name), name)
        _tokens(self.prompt_token_ids, "prompt_token_ids")
        _tokens(self.question_token_ids, "question_token_ids", allow_empty=True)
        _embedding(self.question_embedding, "question_embedding")
        if not isinstance(self.context_chunks, tuple):
            raise ValueError("context_chunks must be a tuple")
        if len({x.chunk_id for x in self.context_chunks}) != len(self.context_chunks):
            raise ValueError("chunk_id values must be unique within a request")

    @property
    def input_length(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def compatibility_components(self) -> dict[str, str]:
        return {
            "tenant_id": self.tenant_id,
            "system_scope_id": self.system_scope_id,
            "model_key": self.model_key,
            "tokenizer_hash": self.tokenizer_hash,
            "chat_template_hash": self.chat_template_hash,
            "adapter_id": self.adapter_id,
            "rope_config_hash": self.rope_config_hash,
            "dtype": self.dtype,
        }

    @property
    def compatibility_key(self) -> str:
        payload = json.dumps(self.compatibility_components, sort_keys=True,
                             separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "request_id": self.request_id,
            "tenant_id": self.tenant_id,
            "system_scope_id": self.system_scope_id,
            "model_key": self.model_key,
            "tokenizer_hash": self.tokenizer_hash,
            "chat_template_hash": self.chat_template_hash,
            "prompt_token_ids": list(self.prompt_token_ids),
            "context_chunks": [x.to_dict(include_text=include_text) for x in self.context_chunks],
            "question_token_ids": list(self.question_token_ids),
            "question_embedding": (list(self.question_embedding)
                                   if self.question_embedding is not None else None),
            "adapter_id": self.adapter_id,
            "rope_config_hash": self.rope_config_hash,
            "dtype": self.dtype,
            "generation_config": self.generation_config,
        }
        if include_text:
            result["question_text"] = self.question_text
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PromptEnvelope":
        return cls(
            request_id=data["request_id"], tenant_id=data["tenant_id"],
            system_scope_id=data["system_scope_id"], model_key=data["model_key"],
            tokenizer_hash=data["tokenizer_hash"],
            chat_template_hash=data["chat_template_hash"],
            prompt_token_ids=tuple(data["prompt_token_ids"]),
            context_chunks=tuple(ContextChunk.from_dict(x) for x in data.get("context_chunks", [])),
            question_token_ids=tuple(data.get("question_token_ids", [])),
            question_text=data.get("question_text", ""),
            question_embedding=(tuple(data["question_embedding"])
                                if data.get("question_embedding") is not None else None),
            adapter_id=data.get("adapter_id", ""),
            rope_config_hash=data.get("rope_config_hash", ""),
            dtype=data.get("dtype", "bf16"),
            generation_config=data.get("generation_config", {}),
        )


@dataclass(frozen=True)
class CacheEntry:
    entry_id: str
    compatibility_key: str
    state_handle: str
    state_version: int
    prefix_block_hashes: tuple[str, ...] = ()
    descriptor_handle: str = ""
    bytes_by_component: dict[str, int] = field(default_factory=dict)
    refcount: int = 0
    state: CacheEntryState = CacheEntryState.ACTIVE
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    generation: int = 1

    def __post_init__(self) -> None:
        for name in ("entry_id", "compatibility_key", "state_handle"):
            _required(getattr(self, name), name)
        if self.state_version < 1 or self.generation < 1 or self.refcount < 0:
            raise ValueError("state_version/generation must be positive and refcount non-negative")
        if any(type(x) is not int or x < 0 for x in self.bytes_by_component.values()):
            raise ValueError("bytes_by_component values must be non-negative integers")

    @property
    def total_bytes(self) -> int:
        return sum(self.bytes_by_component.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id, "compatibility_key": self.compatibility_key,
            "state_handle": self.state_handle, "state_version": self.state_version,
            "prefix_block_hashes": list(self.prefix_block_hashes),
            "descriptor_handle": self.descriptor_handle,
            "bytes_by_component": self.bytes_by_component,
            "refcount": self.refcount, "state": self.state.value,
            "created_at": self.created_at, "last_active_at": self.last_active_at,
            "expires_at": self.expires_at, "generation": self.generation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheEntry":
        return cls(**{**data, "state": CacheEntryState(data["state"]),
                      "prefix_block_hashes": tuple(data.get("prefix_block_hashes", []))})


@dataclass(frozen=True)
class Cohort:
    cohort_id: str
    compatibility_key: str
    master_id: str
    basis_version: int = 1
    member_refcounts: dict[str, int] = field(default_factory=dict)
    layer_masks: dict[str, list[bool]] = field(default_factory=dict)
    bytes_by_component: dict[str, int] = field(default_factory=dict)
    state: CacheEntryState = CacheEntryState.ACTIVE
    generation: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id, "compatibility_key": self.compatibility_key,
            "master_id": self.master_id, "basis_version": self.basis_version,
            "member_refcounts": self.member_refcounts, "layer_masks": self.layer_masks,
            "bytes_by_component": self.bytes_by_component, "state": self.state.value,
            "generation": self.generation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Cohort":
        return cls(**{**data, "state": CacheEntryState(data["state"])})


@dataclass(frozen=True)
class Candidate:
    entry_id: str
    score: float
    field: str
    vector_id: str
    generation: int


@dataclass(frozen=True)
class PrefixMatch:
    entry_id: str
    state_handle: str
    state_version: int
    reused_prefix_tokens: int
    estimated_load_ms: float = 0.0
    estimated_recompute_ms: float = 0.0


@dataclass(frozen=True)
class ReusePlan:
    request_id: str
    compatibility_key: str
    mode: ReuseMode
    fallback_mode: ReuseMode = ReuseMode.FULL_KV
    candidate_ids: tuple[str, ...] = ()
    candidate_versions: dict[str, int] = field(default_factory=dict)
    cache_entry_id: str | None = None
    reused_prefix_tokens: int = 0
    state_handle: str | None = None
    state_version: int | None = None
    expected_net_bytes: int | None = None
    reason: str = ""
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        _required(self.request_id, "request_id")
        _required(self.compatibility_key, "compatibility_key")
        if self.mode == ReuseMode.PREFIX_REUSE:
            if not self.state_handle or not self.state_version or self.reused_prefix_tokens <= 0:
                raise ValueError("PREFIX_REUSE requires a pinned state and a positive prefix length")
        if self.mode == ReuseMode.SUBMERGE:
            if len(self.candidate_ids) != 1 or not self.cache_entry_id:
                raise ValueError("SUBMERGE requires exactly one selected candidate")
            if not self.state_handle or not self.state_version:
                raise ValueError("SUBMERGE requires a pinned candidate state")
            if self.candidate_versions.get(self.candidate_ids[0]) != self.state_version:
                raise ValueError("SUBMERGE candidate version does not match the pinned state")
        if self.mode not in {ReuseMode.PREFIX_REUSE, ReuseMode.SUBMERGE} and self.state_handle is not None:
            raise ValueError("only an active reuse plan may carry a pinned state")

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "compatibility_key": self.compatibility_key,
            "mode": self.mode.value, "fallback_mode": self.fallback_mode.value,
            "candidate_ids": list(self.candidate_ids), "candidate_versions": self.candidate_versions,
            "cache_entry_id": self.cache_entry_id,
            "reused_prefix_tokens": self.reused_prefix_tokens,
            "state_handle": self.state_handle, "state_version": self.state_version,
            "expected_net_bytes": self.expected_net_bytes, "reason": self.reason,
            "created_at": self.created_at,
        }
