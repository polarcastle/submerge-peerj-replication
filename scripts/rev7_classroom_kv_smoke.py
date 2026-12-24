#!/usr/bin/env python
"""Execute the frozen native classroom KV capability smoke sequentially."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_vllm_server_bench import _query_gpu_memory_mib


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_arm_command(protocol: dict, arm: dict, out: Path, port: int,
                      workload_path: Path | None = None) -> list[str]:
    model = protocol["models"][arm["model"]]
    command = [
        sys.executable, str(ROOT / "scripts/rev7_vllm_server_bench.py"),
        "--model", model, "--out_dir", str(out), "--port", str(port),
        "--prompt_mode", protocol["prompt_mode"],
        "--n_requests", str(protocol["n_requests"]),
        "--warmup_requests", str(protocol["warmup_requests"]),
        "--concurrency", str(protocol["concurrency"]),
        "--max_num_seqs", str(protocol["max_num_seqs"]),
        "--repetitions", str(protocol["repetitions"]),
        "--max_tokens", str(protocol["max_tokens"]),
        "--max_model_len", str(protocol["max_model_len"]),
        "--gpu_memory_utilization", str(protocol["gpu_memory_utilization"]),
        "--model_dtype", protocol["model_dtype"],
        "--kv_cache_dtype", arm.get("kv_cache_dtype", "auto"),
        "--submerge_mode", "native", "--disable_thinking", "--return_token_ids",
    ]
    if protocol.get("ignore_eos", True):
        command.append("--ignore_eos")
    if workload_path is not None:
        command.extend(["--hybrid_workload", str(workload_path)])
    if protocol.get("kv_cache_memory_bytes"):
        command.extend(["--kv_cache_memory_bytes", str(protocol["kv_cache_memory_bytes"])])
    command.append("--enable_prefix_caching" if arm["prefix"] else "--no-enable_prefix_caching")
    if protocol.get("kv_cache_metrics"):
        command.append("--kv_cache_metrics")
    if protocol.get("enable_logging_iteration_details"):
        command.append("--enable_logging_iteration_details")
    connector = arm.get("connector")
    if connector:
        extra = dict(protocol["connector"][connector])
        if connector == "disk":
            extra["disk_path"] = str(out / "kv_disk")
        command.extend([
            "--kv_connector", protocol["connector"]["name"],
            "--kv_role", arm.get("kv_role", protocol["connector"]["kv_role"]),
            "--kv_load_failure_policy", protocol["connector"]["kv_load_failure_policy"],
            "--kv_connector_extra_config", json.dumps(extra, separators=(",", ":")),
        ])
    return command


def storage_snapshot(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "file_count": 0, "file_bytes": 0, "allocated_bytes": 0}
    files = [path] if path.is_file() else [item for item in path.rglob("*") if item.is_file()]
    names = {item: item.name if item == path else str(item.relative_to(path)) for item in files}
    return {
        "exists": True,
        "file_count": len(files),
        "file_bytes": sum(item.stat().st_size for item in files),
        "allocated_bytes": sum(item.stat().st_blocks * 512 for item in files),
        "files": {names[item]: {
            "bytes": item.stat().st_size,
            "allocated_bytes": item.stat().st_blocks * 512,
            "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
        } for item in sorted(files)},
    }


def compare_arm_tokens(left: Path, right: Path) -> dict:
    left_rows = _records(left / "records.jsonl")
    right_rows = _records(right / "records.jsonl")
    left_by_id = {row["request_id"]: row for row in left_rows}
    right_by_id = {row["request_id"]: row for row in right_rows}
    if len(left_by_id) != len(left_rows) or len(right_by_id) != len(right_rows):
        raise ValueError("duplicate request IDs in arm records")
    if set(left_by_id) != set(right_by_id) or not left_by_id:
        raise ValueError("arm request IDs differ")
    rows = []
    for request_id in sorted(left_by_id):
        left_row, right_row = left_by_id[request_id], right_by_id[request_id]
        if left_row["status"] != "ok" or right_row["status"] != "ok":
            raise ValueError(f"cannot compare incomplete request: {request_id}")
        rows.append({
            "request_id": request_id,
            "exact_token_match": left_row["output_token_ids"] == right_row["output_token_ids"],
            "left_cached_prompt_tokens": left_row.get("cached_prompt_tokens"),
            "right_cached_prompt_tokens": right_row.get("cached_prompt_tokens"),
            "left_computed_prompt_tokens": left_row.get("computed_prompt_tokens"),
            "right_computed_prompt_tokens": right_row.get("computed_prompt_tokens"),
        })
    return {
        "n_requests": len(rows),
        "all_exact_token_match": all(row["exact_token_match"] for row in rows),
        "records": rows,
    }


def engine_log_evidence(path: Path) -> dict:
    text = path.read_text(errors="replace")
    groups = {
        "prefix": ["prefix cache hit", "prefix caching"],
        "connector": ["simplecpuoffloadconnector", "kv connector"],
        "dtype": ["kv_cache_dtype", "kv cache dtype", "fp8 kv"],
        "external_hit": ["external cache hit", "cachehitsource", "offload hit", "disk hit"],
    }
    lines = text.splitlines()
    return {name: [line for line in lines
                   if any(marker in line.lower() for marker in markers)]
            for name, markers in groups.items()}


def cache_metric_snapshot(path: Path) -> dict:
    if not path.is_file():
        return {"available": False, "samples": [], "totals": {}}
    samples = []
    pattern = re.compile(
        r"^(vllm:(?:external_)?prefix_cache_(?:queries|hits))(?:_total)?"
        r"(?:\{([^}]*)\})?\s+([0-9.eE+-]+)$")
    for line in path.read_text().splitlines():
        match = pattern.match(line)
        if not match:
            continue
        metric, raw_labels, value = match.groups()
        labels = dict(re.findall(r'(\w+)="([^"]*)"', raw_labels or ""))
        samples.append({"metric": metric, "cache_hit_source": labels.get("cache_hit_source", "GPU"),
                        "labels": labels, "value": float(value)})
    totals = {}
    for sample in samples:
        key = f"{sample['metric']}|{sample['cache_hit_source']}"
        totals[key] = totals.get(key, 0.0) + sample["value"]
    return {"samples": samples, "totals": totals}


def cache_metric_delta(after: dict, before: dict) -> dict:
    return {key: value - before.get("totals", {}).get(key, 0.0)
            for key, value in after.get("totals", {}).items()}


def _wait_for_idle_gpu(timeout_s: float = 90, max_idle_mib: int = 64) -> int:
    deadline = time.monotonic() + timeout_s
    value = _query_gpu_memory_mib()
    while value is not None and value > max_idle_mib and time.monotonic() < deadline:
        time.sleep(1)
        value = _query_gpu_memory_mib()
    if value is None or value > max_idle_mib:
        raise RuntimeError(
            f"GPU did not return to the allowed service baseline: {value} MiB > {max_idle_mib} MiB")
    return value


def run(protocol_path: Path, out_root: Path, selected: list[str], base_port: int) -> dict:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "frozen_before_inference":
        raise ValueError("classroom smoke protocol is not frozen")
    if not selected:
        raise ValueError("at least one arm must be selected")
    by_id = {arm["arm_id"]: arm for arm in protocol["arms"]}
    if len(by_id) != len(protocol["arms"]) or any(item not in by_id for item in selected):
        raise ValueError("unknown or duplicate protocol arm")
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"refuse to overwrite non-empty smoke output: {out_root}")
    out_root.mkdir(parents=True)
    protocol_bytes = protocol_path.read_bytes()
    (out_root / "protocol.json").write_bytes(protocol_bytes)
    service_baseline = _query_gpu_memory_mib() if protocol.get("cache_server") else 0
    if service_baseline is None:
        raise RuntimeError("cannot measure cache-server GPU baseline")
    idle_limit = max(64, service_baseline + protocol.get("gpu_idle_tolerance_mib", 16))
    result = {
        "status": "classroom_kv_smoke_running",
        "protocol_id": protocol["protocol_id"],
        "gpu_service_baseline_mib": service_baseline,
        "gpu_idle_limit_mib": idle_limit,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "selected_arms": selected,
        "serial_gpu_engines": True,
        "paper_claim_allowed": False,
        "arms": {},
    }
    _write_json(out_root / "run_state.json", result)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        for index, arm_id in enumerate(selected):
            result["arms"][arm_id] = {"status": "waiting_for_idle_gpu"}
            _write_json(out_root / "run_state.json", result)
            idle = _wait_for_idle_gpu(max_idle_mib=idle_limit)
            arm = by_id[arm_id]
            arm_out = out_root / arm_id
            arm_out.mkdir()
            workload_path = protocol_path.parent / protocol["token_workload"] \
                if protocol.get("token_workload") else None
            command = build_arm_command(protocol, arm, arm_out, base_port + index,
                                        workload_path=workload_path)
            started = time.perf_counter()
            arm_env = env.copy()
            arm_env.update({key: str(value) for key, value in
                            protocol.get("environment", {}).items()})
            with (arm_out / "driver.log").open("w") as log:
                process = subprocess.run(command, cwd=ROOT, env=arm_env,
                                         stdout=log, stderr=subprocess.STDOUT)
            summary_path = arm_out / "summary.json"
            if not summary_path.is_file():
                raise RuntimeError(f"{arm_id} did not write a benchmark summary")
            summary = json.loads(summary_path.read_text())
            metrics_after = cache_metric_snapshot(arm_out / "metrics.prom")
            metrics_warmup = cache_metric_snapshot(arm_out / "metrics_warmup.prom")
            arm_result = {
                "status": summary["status"],
                "returncode": process.returncode,
                "elapsed_ms": (time.perf_counter() - started) * 1000,
                "gpu_idle_before_mib": idle,
                "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                "engine_evidence": engine_log_evidence(arm_out / "server.log"),
                "cache_metrics_after": metrics_after,
                "cache_metrics_warmup": metrics_warmup,
                "cache_metrics_measurement_delta": cache_metric_delta(
                    metrics_after, metrics_warmup),
            }
            if arm.get("connector") == "disk":
                arm_result["disk_storage_during_run"] = summary.get("disk_storage_during_run")
                arm_result["disk_storage_after_shutdown"] = storage_snapshot(arm_out / "kv_disk")
            if arm.get("connector") == "lmcache" and protocol.get("persistent_storage_path"):
                arm_result["persistent_storage"] = storage_snapshot(
                    Path(protocol["persistent_storage_path"]))
            result["arms"][arm_id] = arm_result
            _write_json(out_root / "run_state.json", result)
            if process.returncode != 0 or summary["status"] != "production_server_smoke_pass":
                raise RuntimeError(f"{arm_id} failed: {summary.get('error')}")
            result["arms"][arm_id]["gpu_idle_after_mib"] = _wait_for_idle_gpu(
                max_idle_mib=idle_limit)
            _write_json(out_root / "run_state.json", result)
        comparisons = {}
        for left, right in protocol.get("required_same_precision_comparisons", []):
            if left in selected and right in selected:
                key = f"{left}__vs__{right}"
                comparisons[key] = compare_arm_tokens(out_root / left, out_root / right)
                if not comparisons[key]["all_exact_token_match"]:
                    raise RuntimeError(f"same-precision token mismatch: {key}")
        result["same_precision_comparisons"] = comparisons
        result["status"] = "classroom_kv_smoke_executed"
    except Exception as exc:
        result.update({"status": "classroom_kv_smoke_failed",
                       "error_type": type(exc).__name__, "error": str(exc)})
        _write_json(out_root / "run_state.json", result)
        raise
    _write_json(out_root / "run_state.json", result)
    _write_json(out_root / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--arms", default=None, help="comma-separated protocol arm IDs; default all")
    parser.add_argument("--base_port", type=int, default=18000)
    args = parser.parse_args()
    selected = args.arms.split(",") if args.arms else None
    protocol = json.loads(Path(args.protocol).read_text())
    selected = selected or [arm["arm_id"] for arm in protocol["arms"]]
    result = run(Path(args.protocol), Path(args.out_dir), selected, args.base_port)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
