#!/usr/bin/env python
"""汇总 vLLM 并发资源扫描并应用 14 GiB 告警线。"""
import argparse
import json
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _validate_repeated_records(directory: Path, row: dict) -> None:
    workload = _read_jsonl(directory / "workload.jsonl")
    records = _read_jsonl(directory / "records.jsonl")
    repetitions = row["repetitions"]
    if len(workload) != row["n_requests"] or len(records) != row["n_ok"]:
        raise SystemExit("workload or measured record count does not match the summary")
    if any(r.get("phase") != "measurement" or r.get("status") != "ok" for r in records):
        raise SystemExit("non-measurement or failed records entered benchmark aggregates")
    if {r.get("repetition") for r in records} != set(range(repetitions)):
        raise SystemExit("measurement records do not cover every repetition")
    token_counts = {r["prompt_sha256"]: r["prompt_tokens"] for r in workload}
    for record in records:
        metadata = record.get("workload", {})
        if token_counts.get(metadata.get("prompt_sha256")) != record.get("prompt_tokens"):
            raise SystemExit("measured prompt does not match the frozen token workload")
    warmup_count = row.get("warmup_requests", 0)
    warmup = _read_jsonl(directory / "warmup_records.jsonl")
    if len(warmup) != warmup_count or any(r.get("phase") != "warmup" for r in warmup):
        raise SystemExit("warmup records are missing or mislabeled")


def _validate_fixed_decode_records(directory: Path, expected_tokens: int) -> None:
    records = _read_jsonl(directory / "records.jsonl")
    if not records or any(r.get("phase") != "measurement"
                          or r.get("completion_tokens") != expected_tokens for r in records):
        raise SystemExit(f"not all measured outputs have exactly {expected_tokens} tokens")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results_rev7/e15_vllm_resource_sweep")
    parser.add_argument("--levels", default="2,4,8")
    parser.add_argument("--min_repetitions", type=int, default=1)
    parser.add_argument("--fixed_tokens", type=int, default=None)
    args = parser.parse_args()
    if args.min_repetitions <= 0 or (args.fixed_tokens is not None and args.fixed_tokens <= 0):
        raise SystemExit("min_repetitions and fixed_tokens must be positive")
    root = Path(args.root)
    rows = []
    for level in [int(x) for x in args.levels.split(",")]:
        path = root / f"http_c{level:02d}" / "summary.json"
        row = json.loads(path.read_text())
        if row["status"] != "production_server_smoke_pass":
            raise SystemExit(f"resource level {level} failed: {row.get('error')}")
        repetitions = row.get("repetitions", 1)
        if repetitions < args.min_repetitions:
            raise SystemExit(f"resource level {level} has only {repetitions} repetitions")
        if args.min_repetitions > 1:
            if row.get("n_ok") != row.get("n_requests", 0) * repetitions or row.get("n_failed") != 0:
                raise SystemExit(f"resource level {level} has missing or failed measured requests")
            rounds = row.get("rounds", [])
            if len(rounds) != repetitions or any(r["n_failed"] for r in rounds):
                raise SystemExit(f"resource level {level} has incomplete repetition summaries")
            workload_path = root / f"http_c{level:02d}" / "workload.jsonl"
            records_path = root / f"http_c{level:02d}" / "records.jsonl"
            if not workload_path.exists() or not records_path.exists():
                raise SystemExit(f"resource level {level} lacks auditable workload or records")
            _validate_repeated_records(root / f"http_c{level:02d}", row)
        if args.fixed_tokens is not None:
            if row.get("ignore_eos") is not True or row.get("max_tokens") != args.fixed_tokens:
                raise SystemExit(f"resource level {level} does not use the fixed-output protocol")
            if row.get("completion_tokens") != row["n_ok"] * args.fixed_tokens:
                raise SystemExit(f"resource level {level} has non-fixed completion lengths")
            _validate_fixed_decode_records(root / f"http_c{level:02d}", args.fixed_tokens)
        rounds = row.get("rounds", [])
        rows.append({
            "concurrency": level,
            "repetitions": repetitions,
            "workload_sha256": row.get("workload_sha256"),
            "throughput_requests_per_s": row["throughput_requests_per_s"],
            "throughput_completion_tokens_per_s": row["throughput_completion_tokens_per_s"],
            "throughput_repetition_min_tokens_per_s": min(
                (r["throughput_completion_tokens_per_s"] for r in rounds), default=None),
            "throughput_repetition_max_tokens_per_s": max(
                (r["throughput_completion_tokens_per_s"] for r in rounds), default=None),
            "ttft_ms": row["ttft_ms"], "tpot_ms": row["tpot_ms"], "e2e_ms": row["e2e_ms"],
            "gpu_memory_used_mib_max": row["gpu_memory_used_mib_max"],
            "within_14gib": row["gpu_memory_used_mib_max"] is not None
                            and row["gpu_memory_used_mib_max"] <= 14 * 1024,
        })
    if len({r["workload_sha256"] for r in rows}) != 1:
        raise SystemExit("resource levels do not share an identical token workload")
    eligible = [r for r in rows if r["within_14gib"]]
    recommended = max(eligible, key=lambda r: r["throughput_completion_tokens_per_s"]) if eligible else None
    summary = {
        "status": "resource_sweep_complete",
        "warning_limit_mib": 14 * 1024,
        "min_repetitions": args.min_repetitions,
        "goodput_evaluated": False,
        "fixed_output_tokens": args.fixed_tokens,
        "recommended_concurrency": recommended["concurrency"] if recommended else None,
        "recommendation_basis": "highest measured completion tokens/s within 14 GiB; no SLO or SubMerge claim",
        "rows": rows,
    }
    (root / "resource_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
