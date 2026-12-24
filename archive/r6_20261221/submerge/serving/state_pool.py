"""版本化状态池：固定活跃引用，双版本切换，零引用延迟回收。"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .schema import CacheEntryState


@dataclass(frozen=True)
class StateLease:
    request_id: str
    state_handle: str
    state_version: int


@dataclass
class _StateRecord:
    state_handle: str
    state_version: int
    compatibility_key: str
    value: Any
    num_bytes: int
    state: CacheEntryState = CacheEntryState.ACTIVE
    pinned_by: set[str] = field(default_factory=set)
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)


class StatePool:
    def __init__(self) -> None:
        self._records: dict[tuple[str, int], _StateRecord] = {}
        self._latest: dict[str, int] = {}
        self._lock = threading.RLock()

    def register(self, compatibility_key: str, value: Any, num_bytes: int, *,
                 state_handle: str | None = None) -> StateLease:
        if not compatibility_key or type(num_bytes) is not int or num_bytes < 0:
            raise ValueError("compatibility_key and non-negative integer num_bytes are required")
        handle = state_handle or uuid.uuid4().hex
        with self._lock:
            if handle in self._latest:
                raise ValueError(f"state handle already exists: {handle}")
            self._latest[handle] = 1
            self._records[(handle, 1)] = _StateRecord(
                handle, 1, compatibility_key, value, num_bytes)
        return StateLease("", handle, 1)

    def create_version(self, state_handle: str, value: Any, num_bytes: int) -> int:
        if type(num_bytes) is not int or num_bytes < 0:
            raise ValueError("num_bytes must be a non-negative integer")
        with self._lock:
            if state_handle not in self._latest:
                raise KeyError(state_handle)
            old = self._records[(state_handle, self._latest[state_handle])]
            if old.state == CacheEntryState.TERMINATED:
                raise RuntimeError("cannot create a version from a terminated state")
            version = old.state_version + 1
            old.state = CacheEntryState.DRAINING
            self._records[(state_handle, version)] = _StateRecord(
                state_handle, version, old.compatibility_key, value, num_bytes)
            self._latest[state_handle] = version
            return version

    def acquire(self, request_id: str, state_handle: str, state_version: int | None = None,
                compatibility_key: str | None = None) -> StateLease:
        if not request_id:
            raise ValueError("request_id must not be empty")
        with self._lock:
            version = self._latest.get(state_handle) if state_version is None else state_version
            record = self._records.get((state_handle, version))
            if record is None or record.state != CacheEntryState.ACTIVE:
                raise RuntimeError("state is not active or no longer exists")
            if compatibility_key is not None and record.compatibility_key != compatibility_key:
                raise PermissionError("state compatibility domain mismatch")
            record.pinned_by.add(request_id)
            record.last_active_at = time.time()
            return StateLease(request_id, state_handle, record.state_version)

    def read(self, lease: StateLease) -> Any:
        with self._lock:
            record = self._records.get((lease.state_handle, lease.state_version))
            if record is None or lease.request_id not in record.pinned_by:
                raise RuntimeError("state lease is not pinned or has been released")
            return record.value

    def release(self, lease: StateLease) -> bool:
        with self._lock:
            key = (lease.state_handle, lease.state_version)
            record = self._records.get(key)
            if record is None or lease.request_id not in record.pinned_by:
                return False
            record.pinned_by.remove(lease.request_id)
            if not record.pinned_by and record.state != CacheEntryState.ACTIVE:
                del self._records[key]
                if self._latest.get(lease.state_handle) == lease.state_version:
                    versions = [v for h, v in self._records if h == lease.state_handle]
                    if versions:
                        self._latest[lease.state_handle] = max(versions)
                    else:
                        self._latest.pop(lease.state_handle, None)
            return True

    def drain(self, state_handle: str, state_version: int | None = None) -> None:
        with self._lock:
            version = self._latest.get(state_handle) if state_version is None else state_version
            record = self._records.get((state_handle, version))
            if record is None:
                raise KeyError(state_handle)
            record.state = CacheEntryState.DRAINING

    def terminate(self, state_handle: str, state_version: int | None = None) -> bool:
        with self._lock:
            version = self._latest.get(state_handle) if state_version is None else state_version
            key = (state_handle, version)
            record = self._records.get(key)
            if record is None:
                return False
            record.state = CacheEntryState.TERMINATED
            if record.pinned_by:
                raise RuntimeError("cannot terminate a state with active references")
            del self._records[key]
            versions = [v for h, v in self._records if h == state_handle]
            if versions:
                self._latest[state_handle] = max(versions)
            else:
                self._latest.pop(state_handle, None)
            return True

    def is_usable(self, state_handle: str, state_version: int,
                  compatibility_key: str) -> bool:
        with self._lock:
            record = self._records.get((state_handle, state_version))
            return bool(record is not None and record.state == CacheEntryState.ACTIVE
                        and record.compatibility_key == compatibility_key)

    def refcount(self, state_handle: str, state_version: int) -> int:
        with self._lock:
            record = self._records.get((state_handle, state_version))
            return len(record.pinned_by) if record is not None else 0

    def stats(self, state_handle: str | None = None) -> dict[str, int]:
        with self._lock:
            records = [record for (handle, _), record in self._records.items()
                       if state_handle is None or handle == state_handle]
            return {
                "versions": len(records),
                "handles": len({record.state_handle for record in records}),
                "bytes": sum(x.num_bytes for x in records),
                "references": sum(len(x.pinned_by) for x in records),
            }
