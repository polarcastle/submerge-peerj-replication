"""rev7 E11 组件化判据运行器：raw Key 只在当前源文档连通组件内存活。"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch

from ..analysis.criterion_metrics import source_group_clusters
from ..merge.merger import pair_principal_angle_score
from ..merge.rc_psm import RCPSMConfig, measure_layer_evidence
from .hardmerge_runner import (aligned_key_cosine, as_compressed_request,
                               common_prefix_tokens, prompt_sha256)

CRITERION_VERSION = "e11_criterion_v1"


def compute_embedding_cache(requests: list[dict], path: str | Path,
                            model_name: str = "BAAI/bge-base-en-v1.5") -> dict:
    """计算并持久化 full-prompt/question-only BGE 嵌入；逐请求校验 prompt 哈希。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"model": model_name, "requests": {}}
    if path.exists():
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("model") != model_name:
            raise ValueError("embedding model mismatch")
    unique = {r["request_id"]: r for r in requests}
    missing = [r for r in unique.values()
               if r["request_id"] not in data["requests"]
               or data["requests"][r["request_id"]].get("prompt_sha256")
               != prompt_sha256(r["prompt_text"])]
    if missing:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device="cuda")
        data["max_seq_length"] = model.max_seq_length
        for req in missing:
            prompt = model.encode(req["prompt_text"], normalize_embeddings=True,
                                  show_progress_bar=False)
            question = model.encode(req["question_text"], normalize_embeddings=True,
                                    show_progress_bar=False)
            data["requests"][req["request_id"]] = {
                "prompt_sha256": prompt_sha256(req["prompt_text"]),
                "prompt": torch.tensor(prompt).float().cpu(),
                "question": torch.tensor(question).float().cpu(),
            }
            tmp = path.with_suffix(".tmp")
            torch.save(data, tmp)
            os.replace(tmp, path)
        del model
        torch.cuda.empty_cache()
    return data


class CriterionRunner:
    def __init__(self, feature_store, requests: dict[str, dict], out_jsonl: str | Path,
                 embeddings: dict | None = None, seed: int = 42,
                 feature_log: str | Path | None = None):
        self.store = feature_store
        self.requests = requests
        self.out_jsonl = Path(out_jsonl)
        self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.seed = seed
        self.feature_log = feature_log
        self.feature_config_hash = hashlib.sha256(json.dumps(
            feature_store.config, sort_keys=True).encode()).hexdigest()
        self.criterion_config = {"version": CRITERION_VERSION,
                                 "feature_config_hash": self.feature_config_hash,
                                 "embedding_model": embeddings.get("model") if embeddings else None}
        self.criterion_config_hash = hashlib.sha256(json.dumps(
            self.criterion_config, sort_keys=True).encode()).hexdigest()
        self.diagnostic_config = RCPSMConfig(tau_s=0.997, tau_rho=1.0)

    def _done(self) -> set[tuple[str, str]]:
        done = set()
        if self.out_jsonl.exists():
            for line in self.out_jsonl.open(encoding="utf-8"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("criterion_config_hash") == self.criterion_config_hash:
                    done.add((rec["pair_id"], rec["dataset_config_hash"]))
        return done

    def _embedding_scores(self, pair: dict) -> tuple[float | None, float | None]:
        if not self.embeddings:
            return None, None
        by_id = self.embeddings["requests"]
        a = by_id[pair["request_id_a"]]
        b = by_id[pair["request_id_b"]]
        return (float((a["prompt"] @ b["prompt"]).item()),
                float((a["question"] @ b["question"]).item()))

    def _record(self, pair: dict, features: dict[str, dict]) -> dict:
        start = time.perf_counter()
        fa = features[pair["request_id_a"]]
        fb = features[pair["request_id_b"]]
        prefix = common_prefix_tokens(fa, fb)
        identical = bool(fa["input_ids"].shape == fb["input_ids"].shape
                         and torch.equal(fa["input_ids"], fb["input_ids"]))
        policy_reject = pair["tenant_isolation_required"] or pair["system_isolation_required"]
        rec = {
            "experiment_id": "E11", "run_seed": self.seed,
            "source_doc_ids": pair["source_doc_ids"],
            "source_group_ids": pair["source_group_ids"],
            "request_ids": [pair["request_id_a"], pair["request_id_b"]],
            "pair_id": pair["pair_id"], "pair_type": pair["pair_type"],
            "split": pair["split"], "pair_subtype": pair.get("pair_subtype"),
            "tenant_ids": pair["tenant_ids"],
            "input_lengths": [fa["input_length"], fb["input_length"]],
            "dataset_config_hash": pair["config_hash"],
            "feature_config_hash": self.feature_config_hash,
            "criterion_config_hash": self.criterion_config_hash,
            "decision": "reject_isolation_policy" if policy_reject else None,
            "layer_mask": None, "quality_fullkv": None, "quality_candidate": None,
            "safe": None, "bytes_by_component": None,
            "latency_by_stage": None, "peak_memory_bytes": None,
            "common_prefix_tokens": prefix,
            "common_prefix_fraction": prefix / max(1, min(fa["input_length"], fb["input_length"])),
            "post_truncation_identical": identical,
            "thresholds_calibrated": False,
        }
        if identical and pair.get("evaluation_scope") != "isolation_only":
            rec.update({"status": "invalid_identical_after_truncation",
                        "decision": "invalid_construction", "error": "identical non-H9 inputs"})
            return rec
        energy_a = sum(fa["spectral_energy_per_token"].values())
        energy_b = sum(fb["spectral_energy_per_token"].values())
        master_id, member_id = (pair["request_id_a"], pair["request_id_b"]) \
            if energy_a >= energy_b else (pair["request_id_b"], pair["request_id_a"])
        master = as_compressed_request(self.requests[master_id], features[master_id])
        member = as_compressed_request(self.requests[member_id], features[member_id])
        similarity, _ = pair_principal_angle_score(member, master, self.store.layers)
        evidence = {}
        for layer in self.store.layers:
            moment = features[member_id]["layers"][layer]["moment"]
            evidence[layer] = measure_layer_evidence(
                member, master, layer, None, self.diagnostic_config, key_moment=moment)
        embedding_prompt, embedding_question = self._embedding_scores(pair)
        peak_mib = max(fa.get("peak_memory_mib", 0.0), fb.get("peak_memory_mib", 0.0))
        rec.update({
            "master_request_id": master_id, "member_request_id": member_id,
            "similarity": float(similarity),
            "projection_residual": sum(e.projection_residual for e in evidence.values()) / len(evidence),
            "spectral_gap": None,
            "evidence_by_layer": {str(layer): e.to_dict() for layer, e in evidence.items()},
            "aligned_key_cosine": aligned_key_cosine(fa, fb, self.store.layers),
            "embedding_prompt": embedding_prompt, "embedding_question": embedding_question,
            "latency_by_stage": {
                "prefill_feature_ms": [fa.get("prefill_feature_ms"), fb.get("prefill_feature_ms")],
                "pair_evaluation_ms": (time.perf_counter() - start) * 1000,
            },
            "peak_memory_bytes": int(peak_mib * 2**20), "status": "features_ok", "error": None,
        })
        return rec

    def run(self, pairs: list[dict]) -> list[dict]:
        """逐连通组件运行并追加 JSONL；已完成 (pair_id,dataset_hash) 不重复计算。"""
        if not pairs:
            return []
        done = self._done()
        clusters = source_group_clusters(pairs)
        grouped: dict[str, list[dict]] = defaultdict(list)
        for pair in pairs:
            grouped[clusters[pair["pair_id"]]].append(pair)
        written = []
        for component_index, cluster in enumerate(sorted(grouped), 1):
            pending = [p for p in grouped[cluster]
                       if (p["pair_id"], p["config_hash"]) not in done]
            if not pending:
                continue
            component_requests = [self.requests[x] for p in pending
                                  for x in (p["request_id_a"], p["request_id_b"])]
            features = self.store.extract(component_requests, log_path=self.feature_log,
                                          require_raw=True)
            for pair in pending:
                rec = self._record(pair, features)
                with self.out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done.add((pair["pair_id"], pair["config_hash"]))
                written.append(rec)
            del features
            gc.collect()
            print(f"[E11 development] component {component_index}/{len(grouped)} "
                  f"cluster={cluster} pairs={len(pending)}", flush=True)
        return written
