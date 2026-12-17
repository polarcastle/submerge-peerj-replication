"""SQLite 缓存元数据、乐观并发、tombstone 与崩溃后对账。"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import replace
from pathlib import Path

from .schema import CacheEntry, CacheEntryState, Cohort


class MetadataConflict(RuntimeError):
    pass


class MetadataStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._conn:
            self._conn.execute("PRAGMA foreign_keys=ON")
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    entry_id TEXT PRIMARY KEY,
                    compatibility_key TEXT NOT NULL,
                    state_handle TEXT NOT NULL,
                    state_version INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    expires_at REAL,
                    generation INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS cache_entries_domain
                    ON cache_entries(compatibility_key, state);
                CREATE TABLE IF NOT EXISTS cohorts (
                    cohort_id TEXT PRIMARY KEY,
                    compatibility_key TEXT NOT NULL,
                    basis_version INTEGER NOT NULL,
                    generation INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tombstones (
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    deleted_at REAL NOT NULL,
                    PRIMARY KEY(entity_type, entity_id)
                );
            """)

    def insert_entry(self, entry: CacheEntry) -> None:
        payload = json.dumps(entry.to_dict(), sort_keys=True)
        with self._lock, self._conn:
            self._conn.execute("""
                INSERT INTO cache_entries(entry_id, compatibility_key, state_handle,
                    state_version, state, expires_at, generation, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (entry.entry_id, entry.compatibility_key, entry.state_handle,
                  entry.state_version, entry.state.value, entry.expires_at,
                  entry.generation, payload))

    def get_entry(self, entry_id: str) -> CacheEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM cache_entries WHERE entry_id=?", (entry_id,)).fetchone()
        return CacheEntry.from_dict(json.loads(row["payload"])) if row is not None else None

    def update_entry(self, entry: CacheEntry, expected_generation: int) -> CacheEntry:
        updated = replace(entry, generation=expected_generation + 1)
        payload = json.dumps(updated.to_dict(), sort_keys=True)
        with self._lock, self._conn:
            cursor = self._conn.execute("""
                UPDATE cache_entries SET compatibility_key=?, state_handle=?, state_version=?,
                    state=?, expires_at=?, generation=?, payload=?
                WHERE entry_id=? AND generation=?
            """, (updated.compatibility_key, updated.state_handle, updated.state_version,
                  updated.state.value, updated.expires_at, updated.generation, payload,
                  entry.entry_id, expected_generation))
            if cursor.rowcount != 1:
                raise MetadataConflict(entry.entry_id)
        return updated

    def delete_entry(self, entry_id: str) -> CacheEntry | None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT payload FROM cache_entries WHERE entry_id=?", (entry_id,)).fetchone()
            if row is None:
                return None
            entry = CacheEntry.from_dict(json.loads(row["payload"]))
            self._conn.execute("DELETE FROM cache_entries WHERE entry_id=?", (entry_id,))
            self._conn.execute("""
                INSERT INTO tombstones(entity_type, entity_id, generation, deleted_at)
                VALUES ('entry', ?, ?, ?)
                ON CONFLICT(entity_type, entity_id) DO UPDATE SET
                    generation=excluded.generation, deleted_at=excluded.deleted_at
            """, (entry_id, entry.generation + 1, time.time()))
            return entry

    def list_entries(self, compatibility_key: str | None = None, *,
                     active_only: bool = False) -> list[CacheEntry]:
        clauses, params = [], []
        if compatibility_key is not None:
            clauses.append("compatibility_key=?")
            params.append(compatibility_key)
        if active_only:
            clauses.append("state=?")
            params.append(CacheEntryState.ACTIVE.value)
        query = "SELECT payload FROM cache_entries"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY entry_id"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [CacheEntry.from_dict(json.loads(x["payload"])) for x in rows]

    def tombstone_generation(self, entry_id: str) -> int | None:
        with self._lock:
            row = self._conn.execute("""
                SELECT generation FROM tombstones WHERE entity_type='entry' AND entity_id=?
            """, (entry_id,)).fetchone()
        return int(row["generation"]) if row is not None else None

    def expire_due(self, now: float | None = None) -> list[CacheEntry]:
        now = time.time() if now is None else now
        expired = []
        for entry in self.list_entries(active_only=True):
            if entry.expires_at is not None and entry.expires_at <= now:
                expired.append(self.update_entry(
                    replace(entry, state=CacheEntryState.DRAINING), entry.generation))
        return expired

    def put_cohort(self, cohort: Cohort) -> Cohort:
        with self._lock, self._conn:
            row = self._conn.execute("SELECT generation FROM cohorts WHERE cohort_id=?",
                                     (cohort.cohort_id,)).fetchone()
            generation = 1 if row is None else int(row["generation"]) + 1
            updated = replace(cohort, generation=generation)
            self._conn.execute("""
                INSERT INTO cohorts(cohort_id, compatibility_key, basis_version, generation, payload)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cohort_id) DO UPDATE SET compatibility_key=excluded.compatibility_key,
                    basis_version=excluded.basis_version, generation=excluded.generation,
                    payload=excluded.payload
            """, (updated.cohort_id, updated.compatibility_key, updated.basis_version,
                  generation, json.dumps(updated.to_dict(), sort_keys=True)))
        return updated

    def get_cohort(self, cohort_id: str) -> Cohort | None:
        with self._lock:
            row = self._conn.execute("SELECT payload FROM cohorts WHERE cohort_id=?",
                                     (cohort_id,)).fetchone()
        return Cohort.from_dict(json.loads(row["payload"])) if row is not None else None

    def stale_entries(self, valid_state_versions: set[tuple[str, int]]) -> list[CacheEntry]:
        return [x for x in self.list_entries()
                if (x.state_handle, x.state_version) not in valid_state_versions]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "MetadataStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
