#!/usr/bin/env python
"""Run an unmodified vLLM model on a frozen task-quality workload."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.analysis.eta_sweep import token_f1
from submerge.eval.datasets import score_longbench
from submerge.eval.vllm_env import configure_vllm_environment
from scripts.rev7_vllm_server_bench import GPUMemoryMonitor
from scripts.rev7_vllm_task_quality import _cuda_allocator_env


def engine_options(protocol: dict, gpu_memory_utilization: float = 0.85) -> dict:
    if not 0.0 < gpu_memory_utilization <= 0.85:
        raise ValueError("gpu_memory_utilization must be in (0, 0.85]")
    return {
        "dtype": "bfloat16", "max_model_len": protocol["max_model_len"],
        "gpu_memory_utilization": gpu_memory_utilization, "enforce_eager": True, "seed": 42,
        "enable_prefix_caching": False, "enable_chunked_prefill": False,
        "max_num_seqs": protocol.get("max_num_seqs", 2),
    }


def sampling_options(protocol: dict) -> dict:
    return {
        "temperature": 0.0, "repetition_penalty": 1.0,
        "max_tokens": protocol["max_new_tokens"], "ignore_eos": protocol["ignore_eos"],
        "skip_special_tokens": True,
    }


def compare_records(workload: list[dict], native: list[dict], custom: list[dict]) -> dict:
    expected = {row["sample_id"] for row in workload}
    if len(expected) != len(workload):
        raise ValueError("workload sample IDs must be unique")

    def index(records, name):
        result = {}
        for row in records:
            sample_id = row["sample_id"]
            if sample_id in result or sample_id not in expected:
                raise ValueError(f"unknown or duplicate {name} sample: {sample_id}")
            result[sample_id] = row
        if set(result) != expected:
            raise ValueError(f"{name} records do not match the workload")
        return result

    native = index(native, "native")
    custom = index(custom, "custom FullKV")
    rows = []
    for row in workload:
        sample_id = row["sample_id"]
        left, right = native[sample_id], custom[sample_id]
        rows.append({
            "sample_id": sample_id, "task": row["task"],
            "exact_token_match": left["output_token_ids"] == right["output_token_ids"],
            "exact_text_match": left["output_text"] == right["output_text"],
            "token_f1": token_f1(right["output_text"], left["output_text"]),
            "native_task_score": left["task_score"], "custom_full_task_score": right["task_score"],
            "task_score_delta": right["task_score"] - left["task_score"],
        })
    return {
        "status": "native_reference_comparison_complete",
        "n_samples": len(rows),
        "exact_token_match_rate": sum(row["exact_token_match"] for row in rows) / len(rows),
        "exact_text_match_rate": sum(row["exact_text_match"] for row in rows) / len(rows),
        "mean_token_f1": sum(row["token_f1"] for row in rows) / len(rows),
        "mean_task_score_delta": sum(row["task_score_delta"] for row in rows) / len(rows),
        "records": rows,
        "scope": "Unmodified vLLM versus SubMerge FullKV; raw-engine scheduling is not instrumented",
    }


def _write_jsonl(path: Path, rows) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(args) -> None:
    root = Path(args.quality_root)
    protocol_path = root / "protocol.json"
    workload_path = root / "workload.jsonl"
    protocol = json.loads(protocol_path.read_text())
    workload = [json.loads(line) for line in workload_path.read_text().splitlines()]
    if not workload or len(workload) % 2:
        raise ValueError("native reference requires an even nonzero workload")
    batch_size = protocol.get("max_num_seqs", 2)
    if batch_size not in (1, 2):
        raise ValueError("native reference supports only serial or two-request batches")
    if args.model is not None and args.model != protocol["model"]:
        raise ValueError("native reference model differs from the frozen quality protocol")
    allocator_env = _cuda_allocator_env()
    expected_allocator = protocol.get("cuda_allocator_env", {})
    if expected_allocator and allocator_env != expected_allocator:
        raise ValueError("native reference cuda_allocator_env differs from the frozen quality protocol")
    out = Path(args.out_dir) if args.out_dir else root / "native_reference"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"refuse to overwrite completed native reference: {out}")
    workload_sha = hashlib.sha256(workload_path.read_bytes()).hexdigest()
    records_path = out / "records.jsonl"
    completed = {}
    if records_path.exists():
        for row in map(json.loads, records_path.read_text().splitlines()):
            if row["workload_sha256"] != workload_sha:
                raise ValueError("native reference workload changed")
            completed[row["sample_id"]] = row
    result = {
        "status": "native_reference_running", "model": protocol["model"],
        "submerge_registration": False, "quality_root": str(root),
        "source_protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "source_workload_sha256": workload_sha,
        "engine": engine_options(protocol, args.gpu_memory_utilization),
        "cuda_allocator_env": allocator_env,
        "sampling": sampling_options(protocol),
        "scope": "Unmodified vLLM native reference; no SubMerge compression or production-performance claim",
    }
    monitor = GPUMemoryMonitor()
    monitor.start()
    started = time.perf_counter()
    try:
        configure_vllm_environment(ROOT)
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        llm = LLM(model=protocol["model"], **result["engine"])
        for start in range(0, len(workload), batch_size):
            pair = workload[start:start + batch_size]
            if all(row["sample_id"] in completed for row in pair):
                continue
            if any(row["sample_id"] in completed for row in pair):
                raise ValueError("partial native-reference pair requires a fresh output directory")
            outputs = llm.generate(
                [TokensPrompt(prompt_token_ids=row["prompt_token_ids"]) for row in pair],
                SamplingParams(**result["sampling"]), use_tqdm=False)
            if len(outputs) != len(pair):
                raise RuntimeError("native reference batch did not return all outputs")
            rows = []
            for row, output in zip(pair, outputs):
                completion = output.outputs[0]
                if completion.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"incomplete native output: {row['sample_id']}")
                rows.append({
                    "sample_id": row["sample_id"], "task": row["task"],
                    "workload_sha256": workload_sha, "prompt_tokens": row["prompt_tokens"],
                    "output_token_ids": list(completion.token_ids),
                    "output_text": completion.text, "finish_reason": completion.finish_reason,
                    "stop_reason": completion.stop_reason,
                    "task_score": score_longbench(row["task"], completion.text,
                                                   row["answers"], row["all_classes"]),
                })
            _write_jsonl(records_path, rows)
            completed.update({row["sample_id"]: row for row in rows})
            (out / "run_state.json").write_text(json.dumps({
                "status": "native_reference_in_progress", "completed": len(completed),
                "required": len(workload), "next_pair_start": start + batch_size}, indent=2) + "\n")
        result.update({
            "status": "native_reference_complete", "n_samples": len(completed),
            "mean_task_score": sum(completed[row["sample_id"]]["task_score"] for row in workload) / len(workload),
            "elapsed_ms": (time.perf_counter() - started) * 1000,
        })
        custom_path = root / "full/records.jsonl"
        if custom_path.exists():
            custom = [json.loads(line) for line in custom_path.read_text().splitlines()]
            comparison = compare_records(workload, list(completed.values()), custom)
            comparison["native_records_sha256"] = hashlib.sha256(records_path.read_bytes()).hexdigest()
            comparison["custom_full_records_sha256"] = hashlib.sha256(custom_path.read_bytes()).hexdigest()
            comparison_path = out / "comparison.json"
            if comparison_path.exists():
                raise SystemExit(f"refuse to overwrite native comparison: {comparison_path}")
            comparison_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n")
            result["comparison_status"] = comparison["status"]
    except Exception as exc:
        result.update({"status": "native_reference_failed", "error_type": type(exc).__name__,
                       "error": str(exc)})
        failure = out / f"failed_summary_{time.time_ns()}.json"
        failure.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        raise
    finally:
        result.update(monitor.stop())
        if result["status"] == "native_reference_complete":
            (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality_root", required=True)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--compare_only", action="store_true")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    args = parser.parse_args()
    if args.compare_only:
        root = Path(args.quality_root)
        workload = [json.loads(line) for line in (root / "workload.jsonl").read_text().splitlines()]
        native_path = root / "native_reference/records.jsonl"
        custom_path = root / "full/records.jsonl"
        result = compare_records(workload,
                                 [json.loads(line) for line in native_path.read_text().splitlines()],
                                 [json.loads(line) for line in custom_path.read_text().splitlines()])
        result["native_records_sha256"] = hashlib.sha256(native_path.read_bytes()).hexdigest()
        result["custom_full_records_sha256"] = hashlib.sha256(custom_path.read_bytes()).hexdigest()
        out = Path(args.out_dir) if args.out_dir else root / "native_reference/comparison.json"
        if out.exists():
            raise SystemExit(f"refuse to overwrite native comparison: {out}")
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    run(args)


if __name__ == "__main__":
    main()
