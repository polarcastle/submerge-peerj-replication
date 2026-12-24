#!/usr/bin/env python
"""本机回环 vLLM HTTP serving 流式基准，覆盖原生与受控 SubMerge 研究原型。"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import MODEL_PATH


def _percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _health(port: int) -> bool:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/health")
        response = conn.getresponse()
        response.read()
        conn.close()
        return response.status == 200
    except Exception:
        return False


def _read_metrics(port: int) -> str:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        payload = response.read().decode("utf-8")
        if response.status != 200:
            raise RuntimeError(f"metrics endpoint returned HTTP {response.status}")
        return payload
    finally:
        conn.close()


def _parse_nvidia_smi_memory(text: str) -> int:
    line = text.strip().splitlines()[0].strip()
    if not line:
        raise ValueError("empty nvidia-smi memory output")
    return int(float(line))


def _query_gpu_memory_mib() -> int | None:
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return None
        return _parse_nvidia_smi_memory(result.stdout)
    except Exception:
        return None


class GPUMemoryMonitor:
    def __init__(self, query_fn=_query_gpu_memory_mib):
        self.query_fn = query_fn
        self.values: list[int] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.wait(0.5):
            value = self.query_fn()
            if value is not None:
                self.values.append(value)

    def start(self):
        self.thread.start()

    def stop(self) -> dict:
        self.stop_event.set()
        self.thread.join(timeout=10)
        return {"gpu_memory_used_mib_max": max(self.values, default=None)}


def _process_tree_rss_kib(root_pid: int) -> int:
    result = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="],
                            capture_output=True, text=True, timeout=5)
    if result.returncode != 0:
        raise RuntimeError("failed to query process-tree RSS")
    children = {}
    rss = {}
    for line in result.stdout.splitlines():
        pid, ppid, value = (int(item) for item in line.split())
        children.setdefault(ppid, []).append(pid)
        rss[pid] = value
    total = 0
    pending = [root_pid]
    seen = set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += rss.get(pid, 0)
        pending.extend(children.get(pid, []))
    return total


class ProcessTreeMemoryMonitor:
    def __init__(self, pid: int, query_fn=None):
        self.query_fn = query_fn or (lambda: _process_tree_rss_kib(pid))
        self.values = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.wait(0.5):
            try:
                self.values.append(self.query_fn())
            except (ProcessLookupError, RuntimeError, subprocess.SubprocessError):
                return

    def start(self):
        self.thread.start()

    def stop(self) -> dict:
        self.stop_event.set()
        self.thread.join(timeout=10)
        return {"host_process_tree_rss_mib_max": max(self.values, default=0) / 1024}


def _prompts(mode: str, n_requests: int) -> list[str]:
    if mode == "unique":
        base = ["Explain KV cache in one short sentence.",
                "What does singular value decomposition do?",
                "Name one benefit of low-rank compression.",
                "Why is memory important during LLM inference?"]
        return [base[i % len(base)] for i in range(n_requests)]
    if mode not in ("shared", "classroom"):
        raise ValueError(f"unknown prompt mode: {mode}")
    repetitions = 64 if mode == "classroom" else 8
    document = ("The city reservoir stores water for the town. "
                "The report describes rainfall, pipes, treatment, and annual usage. ") * repetitions
    questions = ["What is the main topic?", "Why is the reservoir important?",
                 "Which processes are described?", "What does the report measure?"]
    return [f"Summarize the report in one sentence.\n\nReport:\n{document}\n\n"
            f"Question {i}: {questions[i % len(questions)]}" for i in range(n_requests)]


def _chat_template_arguments(disable_thinking: bool) -> list[str]:
    if not disable_thinking:
        return []
    return ["--default-chat-template-kwargs=" + json.dumps({"enable_thinking": False})]


def _submerge_server_command(command: list[str], mode: str) -> list[str]:
    if mode == "native":
        return command
    if command[1:3] != ["-m", "vllm.entrypoints.openai.api_server"]:
        raise ValueError("SubMerge server command requires the native api_server module entry")
    code = ("import runpy; "
            "from submerge.eval.vllm_submerge_model import register_submerge_model; "
            "register_submerge_model(); "
            "runpy.run_module('vllm.entrypoints.openai.api_server', run_name='__main__')")
    return [command[0], "-c", code, *command[3:], "--hf-overrides",
            json.dumps({"architectures": ["SubmergeQwen3_5ForCausalLM"]}),
            "--disable-chunked-prefill"]


def _cpu_offload_arguments(cpu_offload_gb: float, offload_backend: str) -> list[str]:
    if cpu_offload_gb < 0:
        raise ValueError("cpu_offload_gb must be non-negative")
    if cpu_offload_gb == 0:
        return []
    return ["--cpu-offload-gb", str(cpu_offload_gb),
            "--offload-backend", offload_backend]


def _kv_transfer_arguments(connector: str | None, role: str, extra_config: str,
                           failure_policy: str) -> list[str]:
    if connector is None:
        return []
    config = json.loads(extra_config)
    if not isinstance(config, dict):
        raise ValueError("kv_connector_extra_config must be a JSON object")
    value = {
        "kv_connector": connector,
        "kv_role": role,
        "kv_connector_extra_config": config,
        "kv_load_failure_policy": failure_policy,
    }
    return ["--kv-transfer-config", json.dumps(value, separators=(",", ":"))]


def _live_disk_storage(extra_config: str) -> dict | None:
    config = json.loads(extra_config)
    if config.get("kv_offload_backend") != "disk":
        return None
    path = Path(str(config["disk_path"]) + ".rank_0")
    if not path.exists():
        return {"exists": False, "file_bytes": 0, "allocated_bytes": 0}
    stat = path.stat()
    return {"exists": True, "path": str(path), "file_bytes": stat.st_size,
            "allocated_bytes": stat.st_blocks * 512}


def _submerge_capture_summary(out: Path, mode: str, *, expected_tokens: int | None = None,
                              expected_decode_steps: int | None = None,
                              expected_prefill_count: int | None = None) -> dict:
    if mode == "native":
        return {"submerge_compressed_attention_recorded": False, "submerge_shadow_records": None}
    from submerge.constants import FULL_ATTN_LAYERS
    records = []
    for layer in FULL_ATTN_LAYERS:
        path = out / "shadow" / f"layer_{layer}.json"
        if not path.is_file():
            raise RuntimeError(f"missing SubMerge capture for layer {layer}")
        record = json.loads(path.read_text())
        active = mode == "active"
        if record.get("production_compression_enabled") is not active \
                or record.get("attention_uses_compressed_reconstruction") is not active \
                or record.get("native_paged_attention_bypassed") is not active \
                or not record.get("reference_storage_not_freed") \
                or record.get("active_merge_enabled") \
                or record["layer"].get("tokens", 0) <= 0 \
                or record["layer"].get("compressed_bytes", 0) <= 0 \
                or (expected_tokens is not None
                    and record["layer"].get("tokens") != expected_tokens) \
                or (expected_decode_steps is not None
                    and record["layer"].get("decode_steps") != expected_decode_steps) \
                or (expected_prefill_count is not None
                    and record["layer"].get("prefill_count") != expected_prefill_count):
            raise RuntimeError(f"invalid SubMerge serving capture for layer {layer}: {record}")
        records.append(record)
    compressed = sum(row["layer"]["compressed_bytes"] for row in records)
    dense = sum(row["layer"]["dense_reference_bytes"] for row in records)
    return {
        "submerge_compressed_attention_recorded": mode == "active",
        "submerge_shadow_records": records,
        "submerge_logical_bytes_ratio": compressed / dense if dense else None,
        "last_request_tokens": records[0]["layer"]["tokens"],
        "last_request_decode_steps": records[0]["layer"].get("decode_steps"),
        "request_prefill_count": records[0]["layer"].get("prefill_count"),
        "reference_storage_not_freed": True,
        "active_merge_enabled": False,
        "physical_memory_saving_claimed": False,
    }


def _submerge_capture_summary_multi(out: Path, registry_path: str, *,
                                    expected_states: int, expected_prefill_count: int,
                                    expected_warmup_states: int = 0,
                                    allow_released_reference: bool = False,
                                    max_tokens: int, cohort: bool,
                                    model: str | None = None,
                                    max_batch_size: int = 2,
                                    require_merge: bool = True,
                                    allow_retired_snapshots: bool = False) -> dict:
    from scripts.rev7_vllm_submerge_multi_smoke import audit_multi_records
    from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
    from submerge.eval.vllm_request_registry import load_prompt_registry
    records = [json.loads(path.read_text())
               for path in sorted((out / "shadow").glob("block_*_generation_*/layer_*.json"))]
    registry = load_prompt_registry(registry_path)
    audit = audit_multi_records(records, registry, max_tokens, cohort=cohort,
                                expected_states=expected_states,
                                expected_prefill_count=expected_prefill_count,
                                expected_warmup_states=expected_warmup_states,
                                allow_released_reference=allow_released_reference,
                                validate_native=False,
                                full_attention_layers=full_attention_layers_from_config(model)
                                    if model is not None else None,
                                max_batch_size=max_batch_size, require_merge=require_merge,
                                allow_retired_snapshots=allow_retired_snapshots)
    compressed = sum(row["layer"]["compressed_bytes"] for row in records)
    dense = sum(row["layer"]["dense_reference_bytes"] for row in records)
    return {
        "submerge_compressed_attention_recorded": True,
        "submerge_shadow_records": records,
        "submerge_multi_audit": audit,
        "submerge_logical_bytes_ratio": compressed / dense if dense else None,
        "reference_storage_not_freed": audit["reference_storage_not_freed"],
        "active_merge_enabled": audit["active_merge_enabled"],
        "physical_memory_saving_claimed": False,
        "native_consistency_evaluated": False,
    }


def _stream_request(port: int, model: str, prompt: str | list[int], max_tokens: int,
                    request_id: str, *, arrival_time: float | None = None,
                    ignore_eos: bool = False, return_token_ids: bool = False,
                    kv_transfer_params: dict | None = None) -> dict:
    started = arrival_time if arrival_time is not None else time.perf_counter()
    queue_delay_ms = (time.perf_counter() - started) * 1000 if arrival_time is not None else 0.0
    token_prompt = not isinstance(prompt, str)
    record = {"request_id": request_id, "status": "error", "queue_delay_ms": queue_delay_ms,
              "prompt_format": "token_ids" if token_prompt else "chat_text",
              "ignore_eos": ignore_eos}
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        payload_dict = {
            "model": model, "temperature": 0.0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": ignore_eos,
        }
        if return_token_ids:
            payload_dict["return_token_ids"] = True
        if kv_transfer_params is not None:
            payload_dict["kv_transfer_params"] = kv_transfer_params
        if token_prompt:
            if not prompt or not all(isinstance(token, int) and not isinstance(token, bool)
                                     and token >= 0 for token in prompt):
                raise ValueError("token prompt must be a non-empty list of non-negative integers")
            payload_dict["prompt"] = prompt
            endpoint = "/v1/completions"
        else:
            payload_dict["messages"] = [{"role": "user", "content": prompt}]
            endpoint = "/v1/chat/completions"
        payload = json.dumps(payload_dict)
        conn.request("POST", endpoint, body=payload,
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read()[:500]!r}")
        first_content_ms = None
        usage = None
        text_parts = []
        output_token_ids = []
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                output_token_ids.extend(choice.get("token_ids") or [])
                delta = choice.get("delta")
                content = delta.get("content") if delta is not None else choice.get("text")
                if content:
                    if first_content_ms is None:
                        first_content_ms = (time.perf_counter() - started) * 1000
                    text_parts.append(content)
        conn.close()
        if usage is None or usage.get("completion_tokens") is None:
            raise RuntimeError("streaming response lacks completion token usage")
        completion_tokens = int(usage["completion_tokens"])
        if completion_tokens <= 0:
            raise RuntimeError("zero completion tokens")
        if return_token_ids and len(output_token_ids) != completion_tokens:
            raise RuntimeError("returned token IDs do not match completion token usage")
        end_ms = (time.perf_counter() - started) * 1000
        ttft_ms = first_content_ms if first_content_ms is not None else end_ms
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = prompt_details.get("cached_tokens")
        cached_tokens = int(cached_tokens) if cached_tokens is not None else None
        record.update({
            "status": "ok", "ttft_ms": ttft_ms, "e2e_ms": end_ms,
            "tpot_ms": (end_ms - ttft_ms) / max(completion_tokens - 1, 1),
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "computed_prompt_tokens": prompt_tokens - cached_tokens
                if cached_tokens is not None else None,
            "return_token_ids": return_token_ids,
            "text": "".join(text_parts),
            "output_token_ids": output_token_ids if return_token_ids else None,
        })
    except Exception as exc:
        record.update({"error_type": type(exc).__name__, "error": str(exc),
                       "oom_detected": "out of memory" in str(exc).lower()})
    return record


def _measurement_summary(records: list[dict], wall_ms: float) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    completion_tokens = sum(r["completion_tokens"] for r in ok)
    return {
        "wall_ms": wall_ms, "n_ok": len(ok), "n_failed": len(records) - len(ok),
        "completion_rate": len(ok) / len(records) if records else 0.0,
        "oom_count": sum(bool(r.get("oom_detected")) for r in records),
        "completion_tokens": completion_tokens,
        "throughput_requests_per_s": len(ok) / (wall_ms / 1000) if wall_ms > 0 else None,
        "throughput_completion_tokens_per_s": completion_tokens / (wall_ms / 1000)
            if wall_ms > 0 else None,
        "ttft_ms": {f"p{int(q * 100):02d}": _percentile([r["ttft_ms"] for r in ok], q)
                    for q in (0.50, 0.95, 0.99)},
        "tpot_ms": {f"p{int(q * 100):02d}": _percentile([r["tpot_ms"] for r in ok], q)
                    for q in (0.50, 0.95, 0.99)},
        "e2e_ms": {f"p{int(q * 100):02d}": _percentile([r["e2e_ms"] for r in ok], q)
                   for q in (0.50, 0.95, 0.99)},
        "queue_delay_ms": {f"p{int(q * 100):02d}": _percentile(
            [r.get("queue_delay_ms", 0.0) for r in ok], q) for q in (0.50, 0.95, 0.99)},
    }


def _write_jsonl(path: Path, rows: list[dict], mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _arrival_offsets(n_requests: int, arrival_rate: float, seed: int) -> list[float]:
    if n_requests < 0 or arrival_rate < 0:
        raise ValueError("request count and arrival rate must be non-negative")
    if n_requests == 0 or arrival_rate == 0:
        return [0.0] * n_requests
    rng = random.Random(seed)
    offsets = [0.0]
    for _ in range(1, n_requests):
        offsets.append(offsets[-1] + rng.expovariate(arrival_rate))
    return offsets


def _execute_eviction_round(port: int, model: str, prompts: list[int], indices: list[int],
                            workload: list[dict], out: Path, repetition: int,
                            max_tokens: int, ignore_eos: bool):
    from submerge.eval.vllm_cache_reset import request_native_prefix_reset
    started = time.perf_counter()
    records = []
    resets = []
    for index in indices:
        if workload[index].get("reset_prefix_cache_before"):
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                pending = []

                def submit():
                    pending.append(executor.submit(
                        _execute_round, port, model, prompts, [index], max_tokens, 1,
                        repetition, "measurement", workload=workload,
                        ignore_eos=ignore_eos, return_token_ids=True))

                resets.append(request_native_prefix_reset(
                    out / "reset_control", workload[index]["prompt_token_ids"], submit=submit))
                records.extend(pending[0].result()[0])
        else:
            round_records, _, _ = _execute_round(
                port, model, prompts, [index], max_tokens, 1, repetition, "measurement",
                workload=workload, ignore_eos=ignore_eos, return_token_ids=True)
            records.extend(round_records)
    wall_ms = (time.perf_counter() - started) * 1000
    return records, wall_ms, {"arrival_mode": "serial_native_cache_eviction",
                              "native_prefix_reset_count": len(resets),
                              "native_prefix_resets": resets}


def _execute_round(port: int, model: str, prompts: list, indices: list[int], max_tokens: int,
                   concurrency: int, repetition: int, phase: str, *,
                   arrival_rate: float = 0.0, arrival_seed: int = 42,
                   workload: list[dict] | None = None, request_fn=_stream_request,
                   ignore_eos: bool = False, return_token_ids: bool = False):
    workload = workload or []
    offsets = _arrival_offsets(len(indices), arrival_rate, arrival_seed)
    schedule_started = time.perf_counter()
    first_submitted = None
    pending = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        for i, offset in zip(indices, offsets):
            wait = offset - (time.perf_counter() - schedule_started)
            if wait > 0:
                time.sleep(wait)
            submitted_at = time.perf_counter()
            if first_submitted is None:
                first_submitted = submitted_at
            future = executor.submit(
                request_fn, port, model, prompts[i], max_tokens,
                f"{phase}_{repetition:02d}_{i:03d}",
                arrival_time=submitted_at if arrival_rate > 0 else None,
                ignore_eos=ignore_eos,
                **({"return_token_ids": True} if return_token_ids else {}))
            pending.append((i, future, offset, submitted_at))
        completed = [(i, future.result(), offset, submitted_at)
                     for i, future, offset, submitted_at in pending]
    wall_origin = first_submitted if arrival_rate > 0 and first_submitted is not None else schedule_started
    wall_ms = (time.perf_counter() - wall_origin) * 1000
    records = []
    for i, record, offset, submitted_at in completed:
        record.update({
            "repetition": repetition, "phase": phase,
            "scheduled_arrival_offset_ms": offset * 1000,
            "submitted_arrival_offset_ms": (submitted_at - schedule_started) * 1000,
        })
        if workload:
            record["workload"] = {k: v for k, v in workload[i].items() if k != "prompt_token_ids"}
            if record["status"] == "ok" and record["prompt_tokens"] != workload[i]["prompt_tokens"]:
                record.update({"status": "protocol_error",
                               "error": "server prompt token count differs from frozen token workload"})
        records.append(record)
    schedule_sha256 = hashlib.sha256(json.dumps(offsets, separators=(",", ":")).encode()).hexdigest()
    info = {
        "arrival_mode": "poisson_open_loop" if arrival_rate > 0 else "fixed_concurrency_burst",
        "arrival_rate_requests_per_s": arrival_rate if arrival_rate > 0 else None,
        "arrival_seed": arrival_seed if arrival_rate > 0 else None,
        "arrival_schedule_sha256": schedule_sha256,
        "scheduled_arrival_offsets_ms": [offset * 1000 for offset in offsets],
    }
    return records, wall_ms, info


def _hybrid_schedule(workload: list[dict], *, allow_zero_warmup: bool = False) -> tuple[list[int], list[int]]:
    warmup = [index for index, row in enumerate(workload) if row.get("phase") == "warmup"]
    measurement = [index for index, row in enumerate(workload) if row.get("phase") == "measurement"]
    if not measurement or len(warmup) + len(measurement) != len(workload) \
            or (not warmup and not allow_zero_warmup):
        raise ValueError("hybrid workload requires explicit warmup and measurement phases unless the frozen protocol explicitly sets warmup_requests=0")
    return warmup, measurement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--out_dir", default="results_rev7/e15_vllm_server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--n_requests", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max_num_seqs", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=16)
    parser.add_argument("--ignore_eos", action="store_true")
    parser.add_argument("--prompt_mode", choices=["unique", "shared", "classroom", "hardmerge", "course_qa"], default="unique")
    parser.add_argument("--submerge_mode", choices=["native", "shadow", "active"], default="native")
    parser.add_argument("--submerge_multi_independent", action="store_true")
    parser.add_argument("--submerge_cohort", action="store_true")
    parser.add_argument("--submerge_prefix_first", action="store_true")
    parser.add_argument("--submerge_prefix_audit", action="store_true")
    parser.add_argument("--cold_cohort", action="store_true")
    parser.add_argument("--native_cache_eviction", action="store_true")
    parser.add_argument("--submerge_prune_finished", action="store_true")
    parser.add_argument("--submerge_allow_all_independent", action="store_true")
    parser.add_argument("--hybrid_workload", default=None)
    parser.add_argument("--submerge_latent_pool", action="store_true")
    parser.add_argument("--submerge_release_references", action="store_true")
    parser.add_argument("--submerge_cache_audit", action="store_true")
    parser.add_argument("--prompt_registry", default=None)
    parser.add_argument("--disable_thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enable_prefix_caching", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dataset", default="results_rev7/hardmerge")
    parser.add_argument("--split", choices=["development", "calibration", "validation", "test", "external"], default="development")
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--cohort_ids", default=None)
    parser.add_argument("--quality_selection", choices=["primary", "length_panel", "all_cohorts"], default="primary")
    parser.add_argument("--scenario", default="same_student_burst")
    parser.add_argument("--max_cohorts", type=int, default=None)
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--max_input_tokens", type=int, default=512)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup_requests", type=int, default=0)
    parser.add_argument("--arrival_rate", type=float, default=0.0)
    parser.add_argument("--arrival_seed", type=int, default=42)
    parser.add_argument("--offered_load_fraction", type=float, default=None)
    parser.add_argument("--max_model_len", type=int, default=512)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--cpu_offload_gb", type=float, default=0.0)
    parser.add_argument("--offload_backend", choices=["auto", "uva", "prefetch"], default="auto")
    parser.add_argument("--kv_cache_memory_bytes", type=int, default=None)
    parser.add_argument("--model_dtype", default="bfloat16")
    parser.add_argument("--kv_cache_dtype", default="auto")
    parser.add_argument("--kv_cache_metrics", action="store_true")
    parser.add_argument("--enable_logging_iteration_details", action="store_true")
    parser.add_argument("--return_token_ids", action="store_true")
    parser.add_argument("--kv_connector", default=None)
    parser.add_argument("--kv_role", choices=["kv_producer", "kv_consumer", "kv_both"], default="kv_both")
    parser.add_argument("--kv_connector_extra_config", default="{}")
    parser.add_argument("--kv_load_failure_policy", choices=["fail", "recompute"], default="fail")
    parser.add_argument("--startup_timeout_s", type=float, default=600)
    args = parser.parse_args()
    if min(args.n_requests, args.concurrency, args.max_tokens, args.repetitions) <= 0 \
            or args.warmup_requests < 0:
        raise SystemExit("request counts, repetitions and max_tokens must be positive")
    if args.max_num_seqs is not None and args.max_num_seqs <= 0:
        raise SystemExit("max_num_seqs must be positive")
    if args.prompt_mode in ("hardmerge", "course_qa") and args.max_input_tokens < 2:
        raise SystemExit("HardMerge/CourseQA max_input_tokens must be at least 2")
    multi = args.submerge_multi_independent or args.submerge_cohort
    if args.kv_connector and not args.enable_prefix_caching:
        raise SystemExit("KV transfer/offload connectors require prefix caching")
    if args.kv_connector and args.submerge_mode != "native":
        raise SystemExit("KV transfer/offload connectors are validated only for native serving")
    if args.native_cache_eviction and not (multi and args.hybrid_workload and args.ignore_eos):
        raise SystemExit("native-cache eviction requires fixed-length multi-request hybrid workloads")
    if args.cold_cohort and args.native_cache_eviction:
        raise SystemExit("cold-cohort and native-eviction protocols are mutually exclusive")
    if args.cold_cohort and not (args.submerge_prefix_first and args.hybrid_workload):
        raise SystemExit("cold cohorts require prefix-first and a frozen hybrid workload")
    if args.submerge_prefix_audit and not args.submerge_prefix_first:
        raise SystemExit("prefix-only audit requires the explicit prefix-first protocol")
    if args.submerge_prune_finished and not (multi and args.hybrid_workload and args.ignore_eos):
        raise SystemExit("finished-state pruning requires fixed-length multi-request hybrid workloads")
    if args.submerge_prefix_first and not (
            multi and args.submerge_cohort
            and (args.enable_prefix_caching or args.submerge_prefix_audit)
            and args.submerge_mode == "active" and args.hybrid_workload
            and args.prompt_registry and args.warmup_requests >= 1 and args.ignore_eos):
        raise SystemExit("prefix-first hybrid requires active cohort mode, registry, hybrid workload, warmup and fixed output length; the FullKV audit explicitly disables caching")
    if args.submerge_latent_pool and (not args.submerge_multi_independent or args.submerge_cohort):
        raise SystemExit("latent pooling requires independent multi-request SVD without cohort")
    if args.submerge_release_references and not args.submerge_latent_pool:
        raise SystemExit("dense-reference release requires explicit latent pooling")
    if multi and (args.submerge_mode != "active" or args.arrival_rate > 0
                  or (args.enable_prefix_caching and not args.submerge_prefix_first)
                  or not args.disable_thinking
                  or args.prompt_mode not in ("shared", "course_qa")):
        raise SystemExit("controlled multi-request mode requires active shared/CourseQA prompts, "
                         "disabled prefix caching, no open-loop arrivals and disabled thinking")
    if multi and args.prompt_mode == "shared" and (args.n_requests != 2 or args.concurrency > 2):
        raise SystemExit("shared multi-request smoke requires two requests and concurrency<=2")
    if multi and args.prompt_mode == "course_qa" \
            and ((args.native_cache_eviction and (args.n_requests < 1 or args.concurrency < 1
                                                  or args.concurrency > args.n_requests))
                 or (not args.native_cache_eviction and (args.n_requests < 2 or args.concurrency < 2
                                                         or args.concurrency > args.n_requests))):
        raise SystemExit("CourseQA multi-request mode requires 2<=concurrency<=n_requests; a native-eviction single-document component uses concurrency=1")
    if multi and not args.prompt_registry:
        raise SystemExit("controlled multi-request mode requires a prompt registry")
    if args.submerge_mode != "native" and not multi and (
            args.concurrency != 1 or args.arrival_rate > 0 or args.enable_prefix_caching):
        raise SystemExit("SubMerge shadow/active requires concurrency=1, no arrival schedule, "
                         "and explicitly disabled prefix caching")
    if args.arrival_rate < 0 or args.arrival_seed < 0:
        raise SystemExit("arrival_rate and arrival_seed must be non-negative")
    if args.offered_load_fraction is not None \
            and (args.offered_load_fraction <= 0 or args.arrival_rate <= 0):
        raise SystemExit("offered_load_fraction requires a positive arrival_rate")
    if args.max_model_len <= args.max_tokens:
        raise SystemExit("max_model_len must exceed max_tokens")
    if args.cpu_offload_gb < 0:
        raise SystemExit("cpu_offload_gb must be non-negative")
    if args.kv_cache_memory_bytes is not None and args.kv_cache_memory_bytes <= 0:
        raise SystemExit("kv_cache_memory_bytes must be positive")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    if summary_path.exists():
        raise SystemExit(f"refuse to overwrite an existing benchmark summary: {summary_path}")
    result = {"status": "production_server_smoke_running", "model": args.model,
              "n_requests": args.n_requests, "concurrency": args.concurrency,
              "max_num_seqs": args.max_num_seqs,
              "max_tokens": args.max_tokens, "prompt_mode": args.prompt_mode,
              "max_model_len": args.max_model_len,
              "gpu_memory_utilization": args.gpu_memory_utilization,
              "cpu_offload_gb": args.cpu_offload_gb,
              "offload_backend": args.offload_backend if args.cpu_offload_gb > 0 else None,
              "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
              "model_dtype": args.model_dtype,
              "kv_cache_dtype": args.kv_cache_dtype,
              "kv_cache_metrics": args.kv_cache_metrics,
              "enable_logging_iteration_details": args.enable_logging_iteration_details,
              "return_token_ids": args.return_token_ids,
              "kv_connector": args.kv_connector,
              "kv_transfer_config": _kv_transfer_arguments(
                  args.kv_connector, args.kv_role, args.kv_connector_extra_config,
                  args.kv_load_failure_policy),
              "ignore_eos": args.ignore_eos,
              "enable_prefix_caching": args.enable_prefix_caching,
              "enable_chunked_prefill": False,
              "disable_thinking": args.disable_thinking,
              "default_chat_template_kwargs": {"enable_thinking": False}
                  if args.disable_thinking else None,
              "repetitions": args.repetitions, "warmup_requests": args.warmup_requests,
              "arrival_rate_requests_per_s": args.arrival_rate if args.arrival_rate > 0 else None,
              "arrival_seed": args.arrival_seed if args.arrival_rate > 0 else None,
              "offered_load_fraction": args.offered_load_fraction,
              "client_max_inflight": args.concurrency,
              "dataset": args.dataset if args.prompt_mode in ("hardmerge", "course_qa") else None,
              "split": args.split if args.prompt_mode in ("hardmerge", "course_qa") else None,
              "max_input_tokens": args.max_input_tokens if args.prompt_mode in ("hardmerge", "course_qa") else None,
              "quality_selection": args.quality_selection if args.prompt_mode == "course_qa" else None,
              "scenario": args.scenario if args.prompt_mode == "course_qa" else None,
              "submerge_cache_hook_validated": False,
              "submerge_mode": args.submerge_mode,
              "submerge_multi_independent": multi,
              "submerge_cohort_enabled": args.submerge_cohort,
              "submerge_prefix_first": args.submerge_prefix_first,
              "submerge_prefix_audit_only": args.submerge_prefix_audit,
              "cold_cohort": args.cold_cohort,
              "native_cache_eviction": args.native_cache_eviction,
              "submerge_prune_finished": args.submerge_prune_finished,
              "submerge_allow_all_independent": args.submerge_allow_all_independent,
              "hybrid_workload": args.hybrid_workload,
              "latent_pool_enabled": args.submerge_latent_pool,
              "dense_reference_released": args.submerge_release_references,
              "cache_view_audit_enabled": args.submerge_cache_audit or args.submerge_latent_pool,
              "prompt_registry": args.prompt_registry if multi else None,
              "production_performance_claim_allowed": False,
              "goodput_evaluated": False}
    measurement_indices = list(range(args.n_requests))
    process = None
    host_monitor = None
    log_path = out / "server.log"
    monitor = GPUMemoryMonitor()
    monitor.start()
    try:
        if _health(args.port):
            raise RuntimeError(f"port {args.port} is already serving; refuse to replace an existing service")
        import torch
        import vllm
        from submerge.eval.vllm_env import configure_vllm_environment
        configure_vllm_environment(ROOT)
        result.update({"vllm": vllm.__version__, "torch": torch.__version__,
                       "cuda": torch.version.cuda,
                       "capability": list(torch.cuda.get_device_capability(0))})
        workload = []
        if args.hybrid_workload:
            with Path(args.hybrid_workload).open(encoding="utf-8") as handle:
                workload = [json.loads(line) for line in handle if line.strip()]
            if not workload or any(not row.get("prompt_token_ids") or row.get("expected_path")
                                   not in ("prefix_only", "submerge") for row in workload):
                raise ValueError("hybrid workload requires prompt_token_ids and expected_path")
            prompts = [row["prompt_token_ids"] for row in workload]
            workload_public = [{k: v for k, v in row.items() if k != "prompt_token_ids"}
                               for row in workload]
            _write_jsonl(out / "workload.jsonl", workload_public)
            result["workload_sha256"] = hashlib.sha256(json.dumps(
                workload_public, sort_keys=True).encode()).hexdigest()
            if args.submerge_prefix_first and any(
                    workload[index % len(workload)]["expected_path"] != "prefix_only"
                    for index in range(args.warmup_requests)):
                raise ValueError("hybrid warmup must use prefix_only requests")
            warmup_indices, measurement_indices = _hybrid_schedule(
                workload, allow_zero_warmup=args.warmup_requests == 0)
            if len(warmup_indices) != args.warmup_requests \
                    or len(measurement_indices) != args.n_requests:
                raise ValueError("hybrid phase counts must equal warmup_requests and n_requests")
        elif args.prompt_mode in ("hardmerge", "course_qa"):
            import transformers
            from submerge.eval.serving_workload import (course_qa_serving_requests,
                                                        hardmerge_serving_requests)
            tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
            if args.prompt_mode == "hardmerge":
                pair_ids = args.pair_ids.split(",") if args.pair_ids else None
                workload = hardmerge_serving_requests(
                    args.dataset, tokenizer, split=args.split, n_requests=args.n_requests,
                    pair_ids=pair_ids, max_input_tokens=args.max_input_tokens,
                    max_total_tokens=args.max_model_len - args.max_tokens)
            else:
                workload = course_qa_serving_requests(
                    args.dataset, tokenizer, split=args.split, n_requests=args.n_requests,
                    selection=args.quality_selection, scenario=args.scenario,
                    cohort_ids=args.cohort_ids.split(",") if args.cohort_ids else None,
                    max_cohorts=args.max_cohorts, max_input_tokens=args.max_input_tokens,
                    max_total_tokens=args.max_model_len - args.max_tokens,
                    allow_test=args.allow_test)
            prompts = [row["prompt_token_ids"] for row in workload]
            workload_public = [{k: v for k, v in row.items() if k != "prompt_token_ids"}
                               for row in workload]
            _write_jsonl(out / "workload.jsonl", workload_public)
            result["workload_sha256"] = hashlib.sha256(json.dumps(
                workload_public, sort_keys=True).encode()).hexdigest()
        else:
            prompts = _prompts(args.prompt_mode, args.n_requests)
        result["actual_prompt_tokens"] = [row["prompt_tokens"] for row in workload] \
            if workload else None
        command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                   "--model", args.model, "--host", "127.0.0.1", "--port", str(args.port),
                   "--dtype", args.model_dtype, "--max-model-len", str(args.max_model_len),
                   "--kv-cache-dtype", args.kv_cache_dtype,
                   "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--enforce-eager"]
        if args.kv_cache_metrics:
            command.append("--kv-cache-metrics")
        if args.enable_logging_iteration_details:
            command.append("--enable-logging-iteration-details")
        if args.max_num_seqs is not None:
            command.extend(["--max-num-seqs", str(args.max_num_seqs)])
        if args.cold_cohort:
            if args.max_num_seqs is None:
                command.extend(["--max-num-seqs", str(args.concurrency)])
            command.extend(["--max-num-batched-tokens", "4096"])
        if args.native_cache_eviction:
            command.extend(["--max-num-seqs", "1"])
        if args.kv_cache_memory_bytes is not None:
            command.extend(["--kv-cache-memory-bytes", str(args.kv_cache_memory_bytes)])
        command.extend(_kv_transfer_arguments(
            args.kv_connector, args.kv_role, args.kv_connector_extra_config,
            args.kv_load_failure_policy))
        command.extend(_cpu_offload_arguments(args.cpu_offload_gb, args.offload_backend))
        command.append("--enable-prefix-caching" if args.enable_prefix_caching
                       else "--no-enable-prefix-caching")
        command = _submerge_server_command(command, args.submerge_mode)
        if args.submerge_mode == "native":
            command.append("--disable-chunked-prefill")
        command.extend(_chat_template_arguments(args.disable_thinking))
        server_env = os.environ.copy()
        armed_flag = out / "armed.flag"
        if args.submerge_mode != "native":
            armed_flag.unlink(missing_ok=True)
            server_env.update({
                "SUBMERGE_ACTIVE": "1" if args.submerge_mode == "active" else "0",
                "SUBMERGE_VALIDATE_NATIVE": "0",
                "SUBMERGE_MULTI_INDEPENDENT": "1" if multi else "0",
                "SUBMERGE_PREFIX_FIRST": "1" if args.submerge_prefix_first else "0",
                "SUBMERGE_METADATA_OUT": str((out / "metadata.jsonl").resolve())
                    if args.submerge_prefix_first else "",
                "SUBMERGE_LATENT_POOL": "1" if args.submerge_latent_pool else "0",
                "SUBMERGE_RELEASE_DENSE_REFERENCES": "1" if args.submerge_release_references else "0",
                "SUBMERGE_CACHE_VIEW_AUDIT": str((out / "cache_views.jsonl").resolve())
                    if args.submerge_cache_audit or args.submerge_latent_pool else "",
                "SUBMERGE_COHORT_ENABLE": "1" if args.submerge_cohort else "0",
                "SUBMERGE_COHORT_TAU": "0.90", "SUBMERGE_COHORT_ETA": "0.15",
                "SUBMERGE_SHADOW_OUT": str((out / "shadow").resolve()),
                "SUBMERGE_SHADOW_ARMED_FILE": str(armed_flag.resolve()),
            })
            if args.cold_cohort:
                server_env["SUBMERGE_COLD_COHORT"] = "1"
                server_env["SUBMERGE_COLD_WORKLOAD"] = str(Path(args.hybrid_workload).resolve())
            if args.native_cache_eviction:
                server_env["SUBMERGE_NATIVE_EVICTION"] = "1"
                server_env["SUBMERGE_RESET_DIR"] = str((out / "reset_control").resolve())
                server_env["SUBMERGE_RETAIN_MASTER"] = "1"
            if multi:
                server_env["SUBMERGE_WARMUP_STATES"] = str(
                    0 if args.submerge_prefix_first else args.warmup_requests)
                if args.submerge_prune_finished:
                    server_env["SUBMERGE_PRUNE_FINISHED"] = "1"
                    server_env["SUBMERGE_MAX_TOKENS"] = str(args.max_tokens)
                server_env["SUBMERGE_PROMPT_REGISTRY_FILE"] = str(
                    Path(args.prompt_registry).resolve())
        result["command"] = command
        result["gpu_memory_before_mib"] = _query_gpu_memory_mib()
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env=server_env, preexec_fn=os.setsid)
            result["server_pid"] = process.pid
            host_monitor = ProcessTreeMemoryMonitor(process.pid)
            host_monitor.start()
            deadline = time.monotonic() + args.startup_timeout_s
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"vLLM server exited with code {process.returncode}")
                if _health(args.port):
                    break
                time.sleep(2)
            else:
                raise TimeoutError("vLLM server did not become healthy")
            if args.submerge_mode != "native":
                armed_flag.touch()
            def execute_round(indices: list[int], repetition: int, phase: str):
                if args.native_cache_eviction and phase == "measurement":
                    return _execute_eviction_round(
                        args.port, args.model, prompts, indices, workload, out, repetition,
                        args.max_tokens, args.ignore_eos)
                return _execute_round(
                    args.port, args.model, prompts, indices, args.max_tokens, args.concurrency,
                    repetition, phase,
                    arrival_rate=args.arrival_rate if phase == "measurement" else 0.0,
                    arrival_seed=args.arrival_seed + repetition, workload=workload,
                    ignore_eos=args.ignore_eos,
                    return_token_ids=args.return_token_ids or bool(args.hybrid_workload))

            warmup_indices = warmup_indices if args.hybrid_workload else \
                [i % len(prompts) for i in range(args.warmup_requests)]
            warmup_records, warmup_wall_ms, _ = execute_round(warmup_indices, 0, "warmup") \
                if warmup_indices else ([], 0.0, {})
            _write_jsonl(out / "warmup_records.jsonl", warmup_records)
            (out / "metrics_warmup.prom").write_text(_read_metrics(args.port))
            result["warmup_wall_ms"] = warmup_wall_ms
            result["warmup_failed"] = sum(r["status"] != "ok" for r in warmup_records)
            if result["warmup_failed"]:
                raise RuntimeError("one or more warmup requests failed")
            records = []
            rounds = []
            records_path = out / "records.jsonl"
            records_path.write_text("")
            for repetition in range(args.repetitions):
                round_records, round_wall_ms, arrival_info = execute_round(
                    measurement_indices, repetition, "measurement")
                records.extend(round_records)
                round_summary = _measurement_summary(round_records, round_wall_ms)
                round_summary["repetition"] = repetition
                round_summary.update(arrival_info)
                rounds.append(round_summary)
                _write_jsonl(records_path, round_records, mode="a")
                (out / "run_state.json").write_text(json.dumps({
                    "status": "measurement_in_progress",
                    "completed_repetitions": repetition + 1,
                    "required_repetitions": args.repetitions,
                    "n_measurement_records": len(records),
                }, indent=2) + "\n")
            wall_ms = sum(row["wall_ms"] for row in rounds)
            result["rounds"] = rounds
        (out / "metrics.prom").write_text(_read_metrics(args.port))
        result["disk_storage_during_run"] = _live_disk_storage(args.kv_connector_extra_config)
        result.update(_measurement_summary(records, wall_ms))
        last_prompt_tokens = records[-1].get("prompt_tokens") if records else None
        if args.submerge_prefix_first:
            from submerge.eval.hybrid_prefix import audit_hybrid_server
            expected_submerge = 0 if args.submerge_prefix_audit else sum(
                row["expected_path"] == "submerge" for row in workload) * args.repetitions
            expected_prefill = args.warmup_requests + (2 if args.native_cache_eviction else 1) * len({
                row["cohort_id"] for row in workload if row["expected_path"] == "submerge"
            }) if args.submerge_prefix_audit else sum(
                workload[index % len(workload)]["expected_path"] == "prefix_only"
                for index in range(args.warmup_requests))
            expected_hits = sum(row["expected_path"] == "prefix_only"
                                and row["phase"] == "measurement" for row in workload) \
                * args.repetitions
            if args.submerge_prefix_audit and not args.enable_prefix_caching:
                expected_prefill += sum(row["expected_path"] == "prefix_only"
                                        and row["phase"] == "measurement" for row in workload) \
                    * args.repetitions
                expected_hits = 0
            result.update(audit_hybrid_server(
                out, args.prompt_registry, model=args.model, max_tokens=args.max_tokens,
                max_batch_size=1 if args.native_cache_eviction else args.concurrency,
                expected_submerge_states=expected_submerge,
                expected_prefix_prefill=expected_prefill, expected_prefix_hits=expected_hits,
                prefix_audit_only=args.submerge_prefix_audit,
                expected_prefix_resets=sum(bool(row.get("reset_prefix_cache_before"))
                                           for row in workload) * args.repetitions,
                allow_all_independent=args.submerge_allow_all_independent))
        elif multi:
            expected_states = args.warmup_requests + args.n_requests * args.repetitions
            result.update(_submerge_capture_summary_multi(
                out, args.prompt_registry, expected_states=expected_states,
                expected_prefill_count=expected_states,
                expected_warmup_states=args.warmup_requests,
                allow_released_reference=args.submerge_release_references,
                max_tokens=args.max_tokens, cohort=args.submerge_cohort,
                model=args.model,
                max_batch_size=1 if args.native_cache_eviction else args.concurrency,
                require_merge=args.prompt_mode != "course_qa",
                allow_retired_snapshots=bool(args.hybrid_workload)))
        else:
            result.update(_submerge_capture_summary(
                out, args.submerge_mode,
                expected_tokens=(last_prompt_tokens + args.max_tokens - 1)
                    if last_prompt_tokens is not None and args.ignore_eos else None,
                expected_decode_steps=args.max_tokens - 1 if args.ignore_eos else None,
                expected_prefill_count=args.warmup_requests + args.n_requests * args.repetitions))
        if args.submerge_prefix_first:
            measurement_scope = "hybrid_prefix_first_state_level_prototype"
        elif args.submerge_cohort:
            measurement_scope = "controlled_cohort_dense_reference_retained"
        elif multi:
            measurement_scope = ("multi_independent_dense_reference_released"
                                 if args.submerge_release_references
                                 else "multi_independent_dense_reference_retained")
        elif args.submerge_mode == "active":
            measurement_scope = "single_request_submerge_active_dense_reference_retained"
        elif args.submerge_mode == "shadow":
            measurement_scope = "single_request_submerge_shadow_not_used_for_decode"
        elif args.prompt_mode in ("hardmerge", "course_qa"):
            measurement_scope = (f"open_loop_{args.prompt_mode}_fullkv_baseline"
                if args.arrival_rate > 0 else f"repeated_{args.prompt_mode}_fullkv_baseline")
        else:
            measurement_scope = "synthetic_fullkv_smoke"
        result.update({
            "status": "production_server_smoke_pass"
                      if result["n_ok"] == args.n_requests * args.repetitions
                      else "production_server_smoke_failed",
            "measurement_scope": measurement_scope,
            "notes": ["loopback HTTP streaming with real vLLM server and concurrent requests",
                      "warmup requests are excluded from all timing and throughput aggregates",
                      "open-loop TTFT/e2e include executor queueing; queue_delay_ms isolates client wait",
                      "repeated request-level observations do not by themselves provide a production SLO guarantee",
                      "FullKV baseline only; SubMerge cache hooks remain unvalidated"
                      if args.submerge_mode == "native" else
                      ("registered partial-cohort prototype; full task quality is not evaluated"
                       if args.submerge_cohort else
                       "multi-request independent SVD prototype; no cohort merging is enabled"
                       if multi else "SubMerge single-request prototype; no cohort merging is enabled"),
                      ("dense reference storage is released after compression; logical and physical bytes remain separate"
                       if args.submerge_release_references else
                       "dense reference storage is retained in shadow/active modes; "
                       "logical compression bytes are not physical memory savings")
                      if args.submerge_mode != "native" else
                      "gpu memory values are whole-card nvidia-smi samples, not only the vLLM process",
                      "prefix caching effects, when enabled, are a separate baseline and not a SubMerge gain",
                      "gpu memory values are whole-card nvidia-smi samples, not only the vLLM process",
                      "goodput requires separately frozen quality and latency constraints and is not reported here"],
        })
    except Exception as exc:
        result.update({"status": "production_server_smoke_failed",
                       "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        result.update(monitor.stop())
        if host_monitor is not None:
            result.update(host_monitor.stop())
        if process is not None and process.poll() is None:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                process.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except Exception:
                    pass
        result["server_stopped"] = process is None or process.poll() is not None
        if not result["server_stopped"]:
            result.update({"status": "production_server_smoke_failed",
                           "error": "created vLLM server did not stop"})
        (out / "run_state.json").write_text(json.dumps({
            "status": result["status"],
            "completed_repetitions": len(result.get("rounds", [])),
            "required_repetitions": args.repetitions,
            "n_measurement_records": result.get("n_ok", 0) + result.get("n_failed", 0),
        }, indent=2) + "\n")
        summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != "production_server_smoke_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
