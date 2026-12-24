"""rev7 HardMerge/E11 的可续跑请求级特征缓存与配对计算。"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ..compress.calibrate_value import capture_kv
from ..merge.merger import CompressedReq

FEATURE_VERSION = "hardmerge_features_v2"


def load_hardmerge(directory: str | Path) -> tuple[dict[str, dict], list[dict]]:
    root = Path(directory)
    requests = {}
    for line in (root / "requests.jsonl").open(encoding="utf-8"):
        if line.strip():
            req = json.loads(line)
            requests[req["request_id"]] = req
    pairs = [json.loads(line) for line in (root / "pairs.jsonl").open(encoding="utf-8") if line.strip()]
    return requests, pairs


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def basis_and_spectrum(moment: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """批量 M=KᵀK → 右奇异基 [H,d,r] 与降序奇异值 [H,d]。"""
    if moment.dim() != 3 or moment.shape[-1] != moment.shape[-2]:
        raise ValueError("moment must be [H,d,d]")
    evals, evecs = torch.linalg.eigh(moment)
    evals = evals.flip(-1).clamp_min(0)
    r = min(int(rank), moment.shape[-1])
    if r <= 0:
        raise ValueError("rank must be positive")
    basis = evecs[..., -r:].flip(-1).contiguous() if r < moment.shape[-1] \
        else evecs.flip(-1).contiguous()
    return basis, evals.sqrt()


class RequestFeatureStore:
    """每请求缓存 V_r、奇异谱、KᵀK 和输入 ID；原始 Key 为可选的判据对照缓存。"""

    def __init__(self, model, tokenizer, cache_dir: str | Path, rank: int = 96,
                 max_tokens: int = 8192, keep_raw_keys: bool = False,
                 overwrite: bool = False, persist_raw_keys: bool | None = None,
                 experiment_id: str = "E11_smoke"):
        self.model, self.tokenizer = model, tokenizer
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.max_tokens = int(max_tokens)
        self.keep_raw_keys = bool(keep_raw_keys)
        self.persist_raw_keys = self.keep_raw_keys if persist_raw_keys is None else bool(persist_raw_keys)
        if self.persist_raw_keys and not self.keep_raw_keys:
            raise ValueError("persist_raw_keys requires keep_raw_keys")
        self.overwrite = bool(overwrite)
        self.experiment_id = experiment_id
        text_config = getattr(model.config, "text_config", model.config)
        layer_types = list(getattr(text_config, "layer_types", []) or [])
        self.layers = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
        if not self.layers:
            interval = text_config.full_attention_interval
            self.layers = [i for i in range(text_config.num_hidden_layers) if (i + 1) % interval == 0]
        self.model_config_hash = hashlib.sha256(json.dumps(
            model.config.to_dict(), sort_keys=True, default=str).encode()).hexdigest()
        self.config = {"feature_version": FEATURE_VERSION, "rank": self.rank,
                       "max_tokens": self.max_tokens, "keep_raw_keys": self.keep_raw_keys,
                       "chat_template": "enable_thinking=False",
                       "model_config_sha256": self.model_config_hash,
                       "full_attention_layers": self.layers}

    def encode(self, prompt: str) -> torch.Tensor:
        enc = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=True)
        ids = enc["input_ids"]
        if ids and isinstance(ids[0], int):
            ids = [ids]
        ids = torch.tensor(ids, dtype=torch.long)
        if ids.shape[1] > self.max_tokens:
            head = self.max_tokens // 2
            tail = self.max_tokens - head
            ids = torch.cat([ids[:, :head], ids[:, -tail:]], dim=1)
        return ids

    def _path(self, request: dict) -> Path:
        return self.cache_dir / f"{request['request_id']}.pt"

    def _validate(self, request: dict, feature: dict) -> None:
        if feature.get("config") != self.config:
            raise ValueError(f"feature config mismatch for {request['request_id']}")
        if feature.get("prompt_sha256") != prompt_sha256(request["prompt_text"]):
            raise ValueError(f"prompt hash mismatch for {request['request_id']}")

    def load(self, request: dict) -> dict:
        path = self._path(request)
        if not path.is_file():
            raise FileNotFoundError(path)
        feature = torch.load(path, map_location="cpu", weights_only=True)
        self._validate(request, feature)
        return feature

    def extract(self, requests: list[dict], log_path: str | Path | None = None,
                require_raw: bool = False) -> dict[str, dict]:
        """按 request_id 去重；内存 raw 模式在缺少配对结果时允许重算该请求。"""
        if require_raw and not self.keep_raw_keys:
            raise ValueError("require_raw requires keep_raw_keys")
        unique = {r["request_id"]: r for r in requests}
        output = {}
        missing = []
        for req in unique.values():
            path = self._path(req)
            if path.is_file() and not self.overwrite:
                feature = self.load(req)
                if require_raw and not feature.get("raw_keys"):
                    missing.append(req)
                else:
                    output[req["request_id"]] = feature
            else:
                missing.append(req)
        log = Path(log_path) if log_path else None
        if log:
            log.parent.mkdir(parents=True, exist_ok=True)
        with capture_kv(self.model, self.layers) as caps:
            for req in missing:
                ids = self.encode(req["prompt_text"])
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    model_out = self.model(ids.cuda(), use_cache=False, logits_to_keep=1)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000
                next_token = int(model_out.logits[:, -1, :].argmax(-1).item())
                peak_mib = torch.cuda.max_memory_allocated() / 2**20
                layer_features = {}
                raw_features = {}
                for layer in self.layers:
                    K = caps[layer]["k_pre"]
                    if K.dim() == 4:
                        K = K[0]
                    Kf = K.float()
                    moment = Kf.transpose(1, 2) @ Kf
                    r = min(self.rank, moment.shape[-1], K.shape[1])
                    basis, singular_values = basis_and_spectrum(moment, r)
                    layer_features[layer] = {
                        "key_basis": basis.to(torch.bfloat16).cpu(),
                        "singular_values": singular_values.float().cpu(),
                        "moment": moment.float().cpu(),
                    }
                    if self.keep_raw_keys:
                        raw_features[layer] = K.detach().to(torch.bfloat16).cpu()
                feature = {
                    "request_id": req["request_id"], "prompt_sha256": prompt_sha256(req["prompt_text"]),
                    "config": self.config, "input_ids": ids.to(torch.int32),
                    "input_length": int(ids.shape[1]), "next_token": next_token,
                    "prefill_feature_ms": elapsed_ms, "peak_memory_mib": peak_mib,
                    "layers": layer_features, "raw_keys": raw_features,
                    "spectral_energy_per_token": {
                        layer: float(x["singular_values"].square().sum().item()) / max(int(ids.shape[1]), 1)
                        for layer, x in layer_features.items()},
                }
                path = self._path(req)
                tmp = path.with_suffix(".tmp")
                to_save = feature if self.persist_raw_keys else {**feature, "raw_keys": {}}
                torch.save(to_save, tmp)
                os.replace(tmp, path)
                output[req["request_id"]] = feature
                record = {"experiment_id": self.experiment_id, "request_id": req["request_id"],
                          "input_length": feature["input_length"], "prefill_feature_ms": elapsed_ms,
                          "peak_memory_mib": peak_mib, "status": "ok",
                          "raw_key_bytes": sum(x.numel() * x.element_size() for x in raw_features.values()),
                          "raw_keys_persisted": self.persist_raw_keys,
                          "host_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          "feature_file": str(path)}
                if log:
                    with log.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                print(f"[{self.experiment_id}] {req['request_id']} T={feature['input_length']} "
                      f"time={elapsed_ms:.1f}ms peak={peak_mib:.1f}MiB", flush=True)
                del model_out, ids, layer_features, raw_features
                torch.cuda.empty_cache()
        return output


def as_compressed_request(request: dict, feature: dict) -> CompressedReq:
    comps = {}
    for layer, values in feature["layers"].items():
        comps[int(layer)] = SimpleNamespace(
            key_basis=values["key_basis"], singular_values=values["singular_values"],
            num_kv_heads=values["key_basis"].shape[0], n_tokens=feature["input_length"])
    return CompressedReq(request["request_id"], request["prompt_text"], comps)


def common_prefix_tokens(feature_a: dict, feature_b: dict) -> int:
    a, b = feature_a["input_ids"][0], feature_b["input_ids"][0]
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0
    unequal = (a[:n] != b[:n]).nonzero()
    return int(unequal[0, 0].item()) if unequal.numel() else n


def aligned_key_cosine(feature_a: dict, feature_b: dict, layers: list[int]) -> float | None:
    """旧 A2/B3 口径：逐层逐头对 min(T_a,T_b) 前缀的 Key 向量余弦取均值。"""
    if not feature_a.get("raw_keys") or not feature_b.get("raw_keys"):
        return None
    scores = []
    for layer in layers:
        a = feature_a["raw_keys"][layer]
        b = feature_b["raw_keys"][layer]
        T = min(a.shape[1], b.shape[1])
        af, bf = a[:, :T].float(), b[:, :T].float()
        cos = (af * bf).sum(-1) / (af.norm(dim=-1) * bf.norm(dim=-1) + 1e-8)
        scores.append(float(cos.mean().item()))
    return float(sum(scores) / len(scores))
