"""按兼容域隔离的候选向量索引；FAISS 为可选后端。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schema import Candidate


@dataclass(frozen=True)
class _VectorRecord:
    vector_id: str
    entry_id: str
    field: str
    generation: int
    vector: tuple[float, ...]


def _normalized(vector: Iterable[float]) -> tuple[float, ...]:
    values = tuple(float(x) for x in vector)
    if not values or any(not math.isfinite(x) for x in values):
        raise ValueError("embedding must be non-empty and finite")
    norm = math.sqrt(math.fsum(x * x for x in values))
    if norm <= 0.0:
        raise ValueError("embedding norm must be positive")
    return tuple(x / norm for x in values)


class CandidateIndex:
    """小型部署使用标准库精确检索；安装 FAISS 后可切换 HNSW。"""

    def __init__(self, backend: str = "auto", *, index_version: str = "default",
                 hnsw_m: int = 32, ef_search: int = 64):
        if backend not in {"auto", "python", "faiss"}:
            raise ValueError("backend must be auto, python or faiss")
        if not index_version:
            raise ValueError("index_version must not be empty")
        available = all(importlib.util.find_spec(x) is not None for x in ("numpy", "faiss"))
        if backend == "faiss" and not available:
            raise ImportError("faiss backend requires faiss-cpu and numpy")
        self.backend = "faiss" if backend == "faiss" or (backend == "auto" and available) else "python"
        self.index_version = index_version
        self.hnsw_m = int(hnsw_m)
        self.ef_search = int(ef_search)
        self._records: dict[str, dict[str, dict[str, _VectorRecord]]] = {}
        self._faiss_views: dict[tuple[str, str], tuple[object, list[_VectorRecord]]] = {}
        self._lock = threading.RLock()

    def _namespace(self, compatibility_key: str) -> str:
        if not compatibility_key:
            raise ValueError("compatibility_key must not be empty")
        return f"{self.index_version}:{compatibility_key}"

    def upsert(self, entry_id: str, compatibility_key: str, vector: Iterable[float], *,
               field: str, vector_id: str | None = None, generation: int = 1) -> str:
        if not entry_id or not field:
            raise ValueError("entry_id and field must not be empty")
        vector_id = vector_id or entry_id
        if generation < 1:
            raise ValueError("generation must be positive")
        record = _VectorRecord(vector_id, entry_id, field, generation, _normalized(vector))
        namespace = self._namespace(compatibility_key)
        with self._lock:
            fields = self._records.setdefault(namespace, {})
            values = fields.setdefault(field, {})
            if values and len(next(iter(values.values())).vector) != len(record.vector):
                raise ValueError("embedding dimension mismatch within index partition")
            values[vector_id] = record
            self._faiss_views.pop((namespace, field), None)
        return vector_id

    def remove_entry(self, entry_id: str, compatibility_key: str | None = None) -> int:
        removed = 0
        with self._lock:
            namespaces = ([self._namespace(compatibility_key)] if compatibility_key is not None
                          else list(self._records))
            for namespace in namespaces:
                fields = self._records.get(namespace, {})
                for field, values in list(fields.items()):
                    for vector_id in [k for k, v in values.items() if v.entry_id == entry_id]:
                        del values[vector_id]
                        removed += 1
                    self._faiss_views.pop((namespace, field), None)
                    if not values:
                        fields.pop(field, None)
                if not fields:
                    self._records.pop(namespace, None)
        return removed

    def drop_partition(self, compatibility_key: str) -> None:
        namespace = self._namespace(compatibility_key)
        with self._lock:
            self._records.pop(namespace, None)
            for key in [x for x in self._faiss_views if x[0] == namespace]:
                del self._faiss_views[key]

    def search(self, compatibility_key: str, vector: Iterable[float], *, field: str,
               top_k: int = 8, timeout_s: float | None = None) -> list[Candidate]:
        if not 1 <= top_k <= 1024:
            raise ValueError("top_k must be in [1,1024]")
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        query = _normalized(vector)
        namespace = self._namespace(compatibility_key)
        with self._lock:
            records = self._records.get(namespace, {}).get(field, {})
            if not records:
                return []
            if len(next(iter(records.values())).vector) != len(query):
                raise ValueError("query embedding dimension mismatch")
            if self.backend == "faiss":
                return self._search_faiss(namespace, field, list(records.values()), query,
                                          top_k, deadline)
            return self._search_python(records.values(), query, top_k, deadline)

    @staticmethod
    def _search_python(records: Iterable[_VectorRecord], query: tuple[float, ...],
                       top_k: int, deadline: float | None) -> list[Candidate]:
        scored = []
        for i, record in enumerate(records):
            if deadline is not None and i % 256 == 0 and time.monotonic() > deadline:
                raise TimeoutError("candidate search exceeded its deadline")
            score = math.fsum(a * b for a, b in zip(query, record.vector))
            scored.append(Candidate(record.entry_id, score, record.field,
                                    record.vector_id, record.generation))
        scored.sort(key=lambda x: (-x.score, x.entry_id, x.vector_id))
        return scored[:top_k]

    def _search_faiss(self, namespace: str, field: str, records: list[_VectorRecord],
                      query: tuple[float, ...], top_k: int,
                      deadline: float | None) -> list[Candidate]:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("candidate search exceeded its deadline")
        view_key = (namespace, field)
        view = self._faiss_views.get(view_key)
        if view is None:
            import faiss
            import numpy as np

            ordered = sorted(records, key=lambda x: x.vector_id)
            matrix = np.asarray([x.vector for x in ordered], dtype=np.float32)
            dimension = matrix.shape[1]
            if len(ordered) >= 64:
                index = faiss.IndexHNSWFlat(dimension, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efSearch = max(self.ef_search, top_k)
            else:
                index = faiss.IndexFlatIP(dimension)
            index.add(matrix)
            view = (index, ordered)
            self._faiss_views[view_key] = view
        index, ordered = view
        import numpy as np

        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = max(self.ef_search, top_k)
        scores, indices = index.search(np.asarray([query], dtype=np.float32), min(top_k, len(ordered)))
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("candidate search exceeded its deadline")
        output = []
        for score, position in zip(scores[0], indices[0]):
            if position < 0:
                continue
            record = ordered[int(position)]
            output.append(Candidate(record.entry_id, float(score), record.field,
                                    record.vector_id, record.generation))
        return output

    def save_snapshot(self, directory: str | Path) -> dict:
        import numpy as np

        out = Path(directory)
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("refuse to overwrite a candidate-index snapshot")
        out.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rows = []
            for namespace, fields in sorted(self._records.items()):
                for field, values in sorted(fields.items()):
                    for vector_id, record in sorted(values.items()):
                        rows.append({"namespace": namespace, "entry_id": record.entry_id,
                                     "field": field, "vector_id": vector_id,
                                     "generation": record.generation, "vector": list(record.vector)})
            matrix = np.asarray([row.pop("vector") for row in rows], dtype=np.float64)
            vector_path = out / "vectors.npy"
            np.save(vector_path, matrix, allow_pickle=False)
            manifest = {"version": "candidate_index_snapshot_v1", "index_version": self.index_version,
                        "backend_at_save": self.backend, "hnsw_m": self.hnsw_m,
                        "ef_search": self.ef_search, "n_vectors": len(rows), "records": rows,
                        "vectors_sha256": hashlib.sha256(vector_path.read_bytes()).hexdigest()}
            (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        return {"status": "candidate_index_snapshot_saved", "n_vectors": len(rows),
                "path": str(out)}

    @classmethod
    def load_snapshot(cls, directory: str | Path, *, backend: str = "auto") -> "CandidateIndex":
        import numpy as np

        root = Path(directory)
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest.get("version") != "candidate_index_snapshot_v1":
            raise ValueError("unsupported candidate-index snapshot")
        vector_path = root / "vectors.npy"
        if hashlib.sha256(vector_path.read_bytes()).hexdigest() != manifest["vectors_sha256"]:
            raise ValueError("candidate-index vector hash mismatch")
        matrix = np.load(vector_path, allow_pickle=False)
        index = cls(backend=backend, index_version=manifest["index_version"],
                    hnsw_m=manifest["hnsw_m"], ef_search=manifest["ef_search"])
        for position, row in enumerate(manifest["records"]):
            namespace = row["namespace"]
            version, compatibility = namespace.split(":", 1)
            if version != index.index_version:
                raise ValueError("snapshot namespace/version mismatch")
            index.upsert(row["entry_id"], compatibility, matrix[position].tolist(),
                         field=row["field"], vector_id=row["vector_id"],
                         generation=row["generation"])
        if index.num_vectors != manifest["n_vectors"] or len(matrix) != manifest["n_vectors"]:
            raise ValueError("snapshot vector count mismatch")
        return index

    @property
    def num_vectors(self) -> int:
        with self._lock:
            return sum(len(values) for fields in self._records.values()
                       for values in fields.values())

    @property
    def num_partitions(self) -> int:
        with self._lock:
            return sum(bool(fields) for fields in self._records.values())
