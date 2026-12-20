#!/usr/bin/env python
"""Compare completed native/active single-request serving runs without quality claims."""
import argparse
import hashlib
import json
from pathlib import Path


def compare_runs(native: dict, active: dict, native_records: list[dict],
                 active_records: list[dict]) -> dict:
    if native.get("status") != "production_server_smoke_pass" \
            or active.get("status") != "production_server_smoke_pass":
        raise ValueError("both serving arms must pass")
    if native.get("submerge_mode") != "native" or active.get("submerge_mode") != "active":
        raise ValueError("comparison requires native and active arms")
    for field in ("model", "n_requests", "concurrency", "max_tokens", "prompt_mode",
                  "ignore_eos", "enable_prefix_caching", "repetitions", "warmup_requests"):
        if native.get(field) != active.get(field):
            raise ValueError(f"protocol mismatch: {field}")
    if native["concurrency"] != 1 or not native["ignore_eos"] \
            or native["enable_prefix_caching"]:
        raise ValueError("comparison requires fixed-length sequential requests without prefix caching")
    if not active.get("submerge_compressed_attention_recorded") \
            or not active.get("reference_storage_not_freed") \
            or active.get("active_merge_enabled"):
        raise ValueError("active compression protocol is invalid")
    expected_prefills = active["warmup_requests"] + active["n_requests"] * active["repetitions"]
    if active.get("request_prefill_count") != expected_prefills \
            or active.get("last_request_decode_steps") != active["max_tokens"] - 1:
        raise ValueError("active request lifecycle counts are invalid")
    if len(native_records) != len(active_records) or not native_records:
        raise ValueError("request records are incomplete")
    native_by_id = {row["request_id"]: row for row in native_records}
    active_by_id = {row["request_id"]: row for row in active_records}
    if len(native_by_id) != len(native_records) or native_by_id.keys() != active_by_id.keys():
        raise ValueError("request IDs are not paired")
    pairs = []
    for request_id, a in sorted(native_by_id.items()):
        b = active_by_id[request_id]
        if a.get("status") != "ok" or b.get("status") != "ok" \
                or a.get("prompt_tokens") != b.get("prompt_tokens") \
                or a.get("completion_tokens") != active["max_tokens"] \
                or b.get("completion_tokens") != active["max_tokens"]:
            raise ValueError(f"invalid request pair: {request_id}")
        pairs.append({
            "request_id": request_id,
            "prompt_tokens": a["prompt_tokens"],
            "native_tpot_ms": a["tpot_ms"], "active_tpot_ms": b["tpot_ms"],
            "active_over_native_tpot": b["tpot_ms"] / a["tpot_ms"],
            "native_ttft_ms": a["ttft_ms"], "active_ttft_ms": b["ttft_ms"],
            "exact_text_match": a["text"] == b["text"],
        })
    last = pairs[-1]
    if active["last_request_tokens"] != last["prompt_tokens"] + active["max_tokens"] - 1:
        raise ValueError("active last-request token count is invalid")
    ratios = {
        "wall_ms": active["wall_ms"] / native["wall_ms"],
        "throughput_completion_tokens_per_s": active["throughput_completion_tokens_per_s"]
            / native["throughput_completion_tokens_per_s"],
        "ttft_ms_p50": active["ttft_ms"]["p50"] / native["ttft_ms"]["p50"],
        "tpot_ms_p50": active["tpot_ms"]["p50"] / native["tpot_ms"]["p50"],
        "e2e_ms_p50": active["e2e_ms"]["p50"] / native["e2e_ms"]["p50"],
    }
    return {
        "status": "single_request_active_comparison_pass",
        "n_pairs": len(pairs),
        "active_over_native": ratios,
        "paired_request_metrics": pairs,
        "exact_text_match_rate": sum(row["exact_text_match"] for row in pairs) / len(pairs),
        "active_logical_compressed_over_dense": active["submerge_logical_bytes_ratio"],
        "gpu_memory_peak_delta_mib": active["gpu_memory_used_mib_max"]
            - native["gpu_memory_used_mib_max"],
        "native_gpu_memory_peak_mib": native["gpu_memory_used_mib_max"],
        "active_gpu_memory_peak_mib": active["gpu_memory_used_mib_max"],
        "request_prefill_count": active["request_prefill_count"],
        "last_request_tokens": active["last_request_tokens"],
        "last_request_decode_steps": active["last_request_decode_steps"],
        "dense_reference_retained": True,
        "active_merge_enabled": False,
        "task_quality_evaluated": False,
        "physical_memory_saving_claim_allowed": False,
        "production_performance_claim_allowed": False,
        "slo_goodput_evaluated": False,
        "notes": ["small engineering comparison, not a stable SLO or publication-quality performance claim",
                  "exact text match is descriptive and is not a task-quality metric",
                  "logical compressed bytes exclude retained dense storage and allocated cache capacity"],
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native_dir", default="results_rev7/e15_submerge_single_request/native")
    parser.add_argument("--active_dir", default="results_rev7/e15_submerge_single_request/active")
    parser.add_argument("--out", default="results_rev7/e15_submerge_single_request/comparison.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing comparison: {out}")
    native_path = Path(args.native_dir) / "summary.json"
    active_path = Path(args.active_dir) / "summary.json"
    native_raw = native_path.read_bytes()
    active_raw = active_path.read_bytes()
    result = compare_runs(json.loads(native_raw), json.loads(active_raw),
                          _read_jsonl(Path(args.native_dir) / "records.jsonl"),
                          _read_jsonl(Path(args.active_dir) / "records.jsonl"))
    result["sources"] = {
        "native_summary": str(native_path), "active_summary": str(active_path),
        "native_sha256": hashlib.sha256(native_raw).hexdigest(),
        "active_sha256": hashlib.sha256(active_raw).hexdigest(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
