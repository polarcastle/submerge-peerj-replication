#!/usr/bin/env python
"""Audit measured native prefix and FP8 classroom capability smoke outputs."""
import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.eta_sweep import token_f1


def _json(path: Path):
    return json.loads(path.read_text())


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _metric(arm_result: dict, name: str, source: str = "GPU") -> float:
    return float(arm_result.get("cache_metrics_measurement_delta", {}).get(
        f"{name}|{source}", 0.0))


def _token_match_records(left: Path, right: Path) -> dict:
    left_rows = {row["request_id"]: row for row in _records(left)}
    right_rows = {row["request_id"]: row for row in _records(right)}
    common = sorted(set(left_rows) & set(right_rows))
    if not common or set(left_rows) != set(right_rows):
        raise ValueError("token comparison requires identical non-empty request sets")
    rows = []
    for request_id in common:
        left_text = left_rows[request_id]["text"]
        right_text = right_rows[request_id]["text"]
        rows.append({"request_id": request_id,
                     "exact_token_match": left_rows[request_id]["output_token_ids"]
                         == right_rows[request_id]["output_token_ids"],
                     "token_f1": token_f1(right_text, left_text)})
    return {"n_requests": len(rows),
            "exact_token_match_rate": sum(row["exact_token_match"] for row in rows) / len(rows),
            "mean_token_f1": sum(row["token_f1"] for row in rows) / len(rows),
            "records": rows}


def _cache_config(path: Path) -> dict:
    for line in path.read_text().splitlines():
        if line.startswith("vllm:cache_config_info{"):
            return dict(re.findall(r'(\w+)="([^"]*)"', line))
    raise ValueError("metrics lack vLLM cache_config_info")


def _lmcache_hit_tokens(log: str) -> list[int]:
    return [int(value) for value in re.findall(r"LMCache hit tokens:\s*(\d+)", log)]


def _available_kv_gib(log: str, cache_config: dict) -> float:
    matches = re.findall(r"Available KV cache memory: ([0-9.]+) GiB", log)
    if matches:
        return float(matches[-1])
    explicit = cache_config.get("kv_cache_memory_bytes")
    if explicit not in (None, "None"):
        return int(explicit) / 2**30
    raise ValueError("server log and metrics lack available KV memory")


def audit(root: Path) -> dict:
    state = _json(root / "run_state.json")
    protocol = _json(root / "protocol.json")
    if state["status"] != "classroom_kv_smoke_executed":
        raise ValueError("classroom smoke execution is incomplete")
    selected = state["selected_arms"]
    protocol_arms = {arm["arm_id"]: arm for arm in protocol["arms"]}
    arms = {}
    errors = []
    for arm_id in selected:
        arm_root = root / arm_id
        summary = _json(arm_root / "summary.json")
        arm_result = state["arms"][arm_id]
        arm = protocol_arms[arm_id]
        log = (arm_root / "server.log").read_text(errors="replace")
        cache_config = _cache_config(arm_root / "metrics.prom")
        queries = _metric(arm_result, "vllm:prefix_cache_queries")
        local_hits = _metric(arm_result, "vllm:prefix_cache_hits")
        external_hits = sum(value for key, value in arm_result.get(
            "cache_metrics_measurement_delta", {}).items()
            if key.startswith("vllm:external_prefix_cache_hits|"))
        expected_dtype = arm.get("kv_cache_dtype", "auto")
        dtype_verified = f"kv_cache_dtype={expected_dtype}" in log
        weight_precision_verified = arm["model"] != "fp8" or "quantization=fp8" in log
        if not dtype_verified:
            errors.append(f"{arm_id}: actual KV dtype not present in engine config")
        if not weight_precision_verified:
            errors.append(f"{arm_id}: FP8 weight quantization not present in engine config")
        if arm["prefix"] and queries <= 0:
            errors.append(f"{arm_id}: prefix queries are zero")
        eviction_scope = protocol["scope"] == "native_vllm_external_eviction_smoke"
        if arm["prefix"] and not arm.get("connector") and local_hits <= 0 and not eviction_scope:
            errors.append(f"{arm_id}: native prefix hits are zero")
        if eviction_scope and arm.get("connector") in ("cpu", "disk") and external_hits <= 0:
            errors.append(f"{arm_id}: external cache hits are zero after natural eviction")
        lmcache_hits = _lmcache_hit_tokens(log)
        if protocol["scope"] == "single_gpu_sequential_pd_persistent_storage_smoke" \
                and arm_id == "d_consumer":
            if sum(lmcache_hits) <= 0:
                errors.append("d_consumer: no LMCache hit tokens after producer restart")
            if arm_result.get("persistent_storage", {}).get("file_count", 0) <= 0:
                errors.append("d_consumer: persistent KV files did not survive producer shutdown")
        if not arm["prefix"] and local_hits != 0:
            errors.append(f"{arm_id}: no-prefix arm has cache hits")
        if summary["gpu_memory_used_mib_max"] > protocol["memory_warning_threshold_mib"]:
            errors.append(f"{arm_id}: memory warning threshold exceeded")
        if summary.get("host_process_tree_rss_mib_max") is None:
            errors.append(f"{arm_id}: host process-tree RSS missing")
        warmup = _records(arm_root / "warmup_records.jsonl")
        measurements = _records(arm_root / "records.jsonl")
        warm_measurement_match = None
        if arm["prefix"]:
            if len(warmup) != 1 or not measurements:
                errors.append(f"{arm_id}: missing warm/cold token records")
            else:
                warm_hash = warmup[0].get("workload", {}).get("prompt_sha256")
                first_hash = measurements[0].get("workload", {}).get("prompt_sha256")
                same_prompt = warm_hash is None or warm_hash == first_hash
                if same_prompt:
                    warm_measurement_match = warmup[0]["output_token_ids"] == \
                        measurements[0]["output_token_ids"]
                    if not warm_measurement_match:
                        errors.append(f"{arm_id}: warm hit output differs from the same cold prompt")
        target_rows = [row for row in measurements
                       if row.get("workload", {}).get("role") == "target_after_unrelated_lessons"]
        target = None
        if len(target_rows) == 1:
            target_row = target_rows[0]
            target = {
                "prompt_tokens": target_row["prompt_tokens"],
                "ttft_ms": target_row["ttft_ms"],
                "e2e_ms": target_row["e2e_ms"],
                "external_hit_tokens": external_hits,
                "computed_prompt_tokens": target_row["prompt_tokens"] - int(external_hits),
                "external_hit_fraction": external_hits / target_row["prompt_tokens"],
            }
        arms[arm_id] = {
            "model": arm["model"], "kv_cache_dtype": expected_dtype,
            "prefix_enabled": arm["prefix"], "connector": arm.get("connector"),
            "dtype_verified_in_engine_log": dtype_verified,
            "prompt_queries": queries,
            "local_hit_tokens": local_hits,
            "external_hit_tokens": external_hits,
            "hit_token_fraction": (local_hits + external_hits) / queries if queries else None,
            "lmcache_hit_tokens_by_request": lmcache_hits,
            "lmcache_hit_tokens_total": sum(lmcache_hits),
            "persistent_storage": arm_result.get("persistent_storage"),
            "target_after_eviction": target,
            "warm_measurement_exact_token_match": warm_measurement_match,
            "ttft_ms": summary["ttft_ms"], "tpot_ms": summary["tpot_ms"],
            "wall_ms": summary["wall_ms"],
            "gpu_peak_mib": summary["gpu_memory_used_mib_max"],
            "available_kv_cache_gib": _available_kv_gib(log, cache_config),
            "kv_cache_size_tokens": int(cache_config["kv_cache_size_tokens"]),
            "kv_cache_max_concurrency": float(cache_config["kv_cache_max_concurrency"]),
            "cache_block_size": int(cache_config["block_size"]),
            "host_process_tree_rss_mib_max": summary.get("host_process_tree_rss_mib_max"),
            "summary_sha256": hashlib.sha256((arm_root / "summary.json").read_bytes()).hexdigest(),
        }
    comparisons = {}
    for left, right in protocol.get("required_same_precision_comparisons", []):
        if left in selected and right in selected:
            key = f"{left}__vs__{right}"
            comparisons[key] = _token_match_records(
                root / left / "records.jsonl", root / right / "records.jsonl")
            if not comparisons[key]["exact_token_match_rate"] == 1.0:
                errors.append(f"same-precision mismatch: {key}")
    for item in protocol.get("cross_weight_precision_comparisons", []):
        left, right = item["left"], item["right"]
        if left in selected and right in selected:
            comparisons[f"{left}__vs__{right}"] = _token_match_records(
                root / left / "records.jsonl", root / right / "records.jsonl")
    prefix_precision_arms = [arm_id for arm_id in selected
                             if protocol_arms[arm_id]["prefix"]]
    for left, right in itertools.combinations(prefix_precision_arms, 2):
        key = f"{left}__vs__{right}"
        if key not in comparisons:
            comparisons[key] = _token_match_records(
                root / left / "records.jsonl", root / right / "records.jsonl")
    return {
        "status": "classroom_native_kv_smoke_pass" if not errors else "classroom_native_kv_smoke_failed",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest(),
        "arms": arms,
        "output_comparisons": comparisons,
        "errors": errors,
        "scope": "short synthetic native-vLLM capability smoke; not classroom quality or production serving evidence",
        "submerge_gain_attribution_allowed": False,
        "multi_gpu_pd_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = audit(Path(args.root))
    out = Path(args.out) if args.out else Path(args.root) / "audit.json"
    if out.exists():
        raise SystemExit(f"refuse to overwrite audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "classroom_native_kv_smoke_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
