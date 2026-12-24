#!/usr/bin/env python
"""Run a two-engine Qwen3.5 NIXL prefill/decode compatibility smoke."""
import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_vllm_server_bench import (GPUMemoryMonitor, ProcessTreeMemoryMonitor,
                                            _health, _prompts, _query_gpu_memory_mib,
                                            _read_metrics, _stream_request)


def find_field(value, key: str):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for item in value.values():
            found = find_field(item, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = find_field(item, key)
            if found is not None:
                return found
    return None


def decode_transfer_params(prefill_response: dict) -> dict:
    prompt_ids = find_field(prefill_response, "prompt_token_ids")
    metadata = find_field(prefill_response, "kv_transfer_params")
    if not isinstance(prompt_ids, list) or not prompt_ids \
            or any(type(item) is not int or item < 0 for item in prompt_ids):
        raise ValueError("prefill response lacks valid prompt_token_ids")
    if not isinstance(metadata, dict):
        raise ValueError("prefill response lacks kv_transfer_params")
    required = {"remote_engine_id", "remote_request_id"}
    if not required.issubset(metadata):
        raise ValueError(f"transfer metadata lacks {sorted(required - set(metadata))}")
    result = dict(metadata)
    result.pop("do_remote_decode", None)
    result.update({"do_remote_prefill": True, "prompt_token_ids": prompt_ids})
    return result


def metric_value(text: str, name: str) -> float:
    pattern = re.compile(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)$",
                         re.MULTILINE)
    values = [float(match.group(1)) for match in pattern.finditer(text)]
    if not values:
        raise ValueError(f"missing metric: {name}")
    return sum(values)


def cache_config_summary(text: str) -> dict:
    match = re.search(r"^vllm:cache_config_info\{([^}]*)\}\s+1(?:\.0)?$", text, re.MULTILINE)
    if not match:
        raise ValueError("missing vllm:cache_config_info")
    labels = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
    return {key: labels.get(key) for key in
            ("kv_cache_memory_bytes", "kv_cache_size_tokens", "num_gpu_blocks",
             "kv_cache_dtype", "cache_dtype", "enable_prefix_caching", "block_size",
             "effective_attention_block_size", "mamba_block_size")}


def prefix_cache_summary(text: str) -> dict:
    return {
        "local_queries": int(metric_value(text, "vllm:prefix_cache_queries_total")),
        "local_hits": int(metric_value(text, "vllm:prefix_cache_hits_total")),
        "external_queries": int(metric_value(text, "vllm:external_prefix_cache_queries_total")),
        "external_hits": int(metric_value(text, "vllm:external_prefix_cache_hits_total")),
    }


def nixl_transfer_summary(text: str) -> dict:
    return {
        "successful_transfers": int(metric_value(text, "vllm:nixl_bytes_transferred_count")),
        "bytes_transferred": int(metric_value(text, "vllm:nixl_bytes_transferred_sum")),
        "descriptors": int(metric_value(text, "vllm:nixl_num_descriptors_sum")),
        "transfer_time_seconds": metric_value(text, "vllm:nixl_xfer_time_seconds_sum"),
        "post_time_seconds": metric_value(text, "vllm:nixl_post_time_seconds_sum"),
    }


def compressed_consumer_audit(out: Path, expected_layers: list[int]) -> dict:
    records = [json.loads(path.read_text()) for path in
               sorted((out / "consumer" / "shadow").glob("block_*/layer_*.json"))]
    by_layer = {int(record["layer"]["layer_idx"]): record for record in records}
    checks = {
        "all_full_attention_layers": set(by_layer) == set(expected_layers),
        "remote_state_imported": all(record["layer"].get("remote_state_imported") is True
                                     for record in records),
        "consumer_model_prefill_avoided": all(record["layer"]["prefill_count"] == 0
                                              for record in records),
        "dense_reference_released": all(record["reference_storage_not_freed"] is False
                                        for record in records),
        "latent_backing_bound": all(record["latent_backing_bound"] is True
                                    for record in records),
        "compressed_attention": all(record["attention_uses_compressed_reconstruction"] is True
                                    for record in records),
    }
    return {"status": "compressed_consumer_pass" if records and all(checks.values())
            else "compressed_consumer_failed", "layer_count": len(records),
            "dense_reference_bytes": sum(record["layer"]["dense_reference_bytes"]
                                         for record in records), "checks": checks}


def physical_cache_summary(path: Path) -> dict:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] \
        if path.is_file() else []
    pools = {}
    for record in records:
        pool = pools.setdefault(str(record["pool_id"]), {"events": 0,
            "physical_bytes_max": 0, "committed_blocks_max": 0})
        pool["events"] += 1
        pool["physical_bytes_max"] = max(pool["physical_bytes_max"], record["physical_bytes"])
        pool["committed_blocks_max"] = max(pool["committed_blocks_max"],
                                           record["num_committed_blocks"])
    return {"event_count": len(records), "pools": pools,
            "physical_bytes_max_sum": sum(pool["physical_bytes_max"]
                                          for pool in pools.values())}


def record_pool_release_observation(result: dict, before: float, after: float) -> None:
    result["physical_kv_pool_release_observed"] = after < before
    result["physical_kv_reduction_claimed"] = False


def server_command(protocol: dict, role: str) -> list[str]:
    transfer = {
        "kv_connector": "NixlConnector",
        "kv_role": f"kv_{role}",
        "kv_buffer_device": "cuda",
        "kv_connector_extra_config": {"backends": ["UCX"]},
        "kv_load_failure_policy": "fail",
    }
    if protocol.get("representation") == "packed_submerge_cohort":
        transfer["kv_connector"] = "PackedNixlConnector"
        transfer["kv_connector_module_path"] = "submerge.eval.pd_packed_connector"
    port = protocol[f"{role}_port"]
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", protocol["model"], "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--kv-cache-dtype", protocol["kv_cache_dtype"],
        "--max-model-len", str(protocol["max_model_len"]),
        "--gpu-memory-utilization", str(protocol["gpu_memory_utilization"]),
        "--max-num-seqs", "1", "--enforce-eager",
        "--enable-prefix-caching" if protocol.get("enable_prefix_caching", True)
            else "--no-enable-prefix-caching",
        "--disable-chunked-prefill", "--kv-cache-metrics",
        "--enable-logging-iteration-details",
        *(["--kv-cache-memory-bytes", str(protocol["kv_cache_memory_bytes"])]
          if protocol.get("kv_cache_memory_bytes") else []),
        "--kv-transfer-config", json.dumps(transfer, separators=(",", ":")),
        "--default-chat-template-kwargs=" + json.dumps({"enable_thinking": False}),
    ]
    if protocol.get("representation") in ("independent_pre_rope_svd", "packed_submerge_cohort"):
        if protocol.get("enable_kv_discard"):
            raise ValueError("compressed PD does not implement the native discard endpoint")
        from submerge.eval.vllm_submerge_model import submerge_architecture
        command[:3] = [sys.executable, "-c",
                       "from submerge.eval.pd_compressed_server import main; main()"]
        command.extend(["--hf-overrides",
                        json.dumps({"architectures": [submerge_architecture(protocol["model"])]})])
    elif role == "producer" and protocol.get("enable_kv_discard"):
        command[:3] = [sys.executable, "-c",
                       "from submerge.eval.pd_kv_release import main; main()"]
    return command


def _post_json(port: int, payload: dict, timeout: int = 300,
               path: str = "/v1/chat/completions") -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=json.dumps(payload),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"prefill HTTP {response.status}: {body[:1000]!r}")
        return json.loads(body)
    finally:
        conn.close()


def _post_binary(port: int, payload: bytes, path: str, timeout: int = 300) -> bytes:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=payload,
                     headers={"Content-Type": "application/octet-stream"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"binary PD HTTP {response.status}: {body[:1000]!r}")
        return body
    finally:
        conn.close()


def _wait_health(port: int, process: subprocess.Popen, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server on port {port} exited with {process.returncode}")
        if _health(port):
            return
        time.sleep(1)
    raise TimeoutError(f"server on port {port} did not become healthy")


def _stop(process: subprocess.Popen | None) -> bool:
    if process is None:
        return True
    if process.poll() is not None:
        return True
    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        process.wait(timeout=10)
    return process.poll() is not None


def run(protocol_path: Path, out: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "frozen_before_inference" \
            or protocol.get("allow_concurrent_p_d") is not True:
        raise ValueError("NIXL protocol must explicitly allow concurrent P/D engines")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite NIXL smoke: {out}")
    out.mkdir(parents=True)
    protocol_bytes = protocol_path.read_bytes()
    (out / "protocol.json").write_bytes(protocol_bytes)
    result = {
        "status": "pd_nixl_smoke_running",
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "model": protocol["model"], "kv_cache_dtype": protocol["kv_cache_dtype"],
        "physical_kv_reduction_claimed": False,
        "physical_kv_pool_release_observed": False,
        "online_pd_performance_claim_allowed": False,
    }
    processes = {"producer": None, "consumer": None}
    monitors = {}
    warmup_metrics = {}
    gpu_monitor = GPUMemoryMonitor()
    gpu_monitor.start()
    try:
        from submerge.eval.vllm_env import configure_vllm_environment
        configure_vllm_environment(protocol["workspace"])
        for role in ("producer", "consumer"):
            role_out = out / role
            role_out.mkdir()
            env = os.environ.copy()
            env.update({
                "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
                "VLLM_NIXL_SIDE_CHANNEL_PORT": str(protocol[f"{role}_side_channel_port"]),
                "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"
                    if protocol.get("pytorch_no_cuda_memory_caching") else "0",
            })
            if protocol.get("representation") == "independent_pre_rope_svd":
                from submerge.eval.vllm_submerge_model import submerge_architecture
                env.update({
                    "SUBMERGE_ACTIVE": "1", "SUBMERGE_VALIDATE_NATIVE": "0",
                    "SUBMERGE_MULTI_INDEPENDENT": "1", "SUBMERGE_LATENT_POOL": "1",
                    "SUBMERGE_RELEASE_DENSE_REFERENCES": "1",
                    "SUBMERGE_RK": str(protocol["rank_k"]),
                    "SUBMERGE_RV": str(protocol["rank_v"]),
                    "SUBMERGE_PD_EXPECTED_PROMPT_TOKENS": str(protocol["expected_prompt_tokens"]),
                    "SUBMERGE_PD_POSITION_ROWS": "3"
                        if submerge_architecture(protocol["model"]).endswith("ConditionalGeneration")
                        else "1",
                    "SUBMERGE_SHADOW_OUT": str((role_out / "shadow").resolve()),
                    "SUBMERGE_CACHE_VIEW_AUDIT": str((role_out / "cache_views.jsonl").resolve()),
                    "SUBMERGE_PHYSICAL_CACHE_AUDIT": str(
                        (role_out / "physical_cache.jsonl").resolve()),
                    "SUBMERGE_SHADOW_ARMED_FILE": str((role_out / "armed.flag").resolve()),
                })
                Path(env["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
                if protocol.get("audit_latent_values"):
                    env["SUBMERGE_PD_LATENT_AUDIT_DIR"] = str(
                        (role_out / "latent_audit").resolve())
                if role == "producer":
                    env["SUBMERGE_PD_EXPORT_DIR"] = str((role_out / "export").resolve())
                else:
                    env["SUBMERGE_PD_IMPORT_FILE"] = str(
                        (role_out / "import" / "state.pdstate").resolve())
            command = server_command(protocol, role)
            (role_out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            with (role_out / "server.log").open("w") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, preexec_fn=os.setsid)
            processes[role] = process
            monitors[role] = ProcessTreeMemoryMonitor(process.pid)
            monitors[role].start()
            result[f"{role}_pid"] = process.pid
            _wait_health(protocol[f"{role}_port"], process, protocol["startup_timeout_s"])
            result[f"{role}_healthy"] = True
            if protocol.get("representation") == "independent_pre_rope_svd":
                Path(env["SUBMERGE_SHADOW_ARMED_FILE"]).touch()
            if role == "producer":
                current_mib = _query_gpu_memory_mib()
                result["gpu_memory_before_consumer_mib"] = current_mib
                if current_mib > protocol["max_memory_before_peer_mib"]:
                    raise RuntimeError(
                        f"producer leaves insufficient peer headroom: {current_mib} MiB")
        prompt = _prompts("classroom", 1)[0]
        for role in protocol.get("prefix_warmup_roles", []):
            if role not in ("producer", "consumer"):
                raise ValueError(f"invalid prefix warmup role: {role}")
            warmup_payload = {
                "model": protocol["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0, "max_tokens": 1, "ignore_eos": True,
                "return_token_ids": True,
            }
            warmup = _post_json(protocol[f"{role}_port"], warmup_payload)
            (out / role / "prefix_warmup_response.json").write_text(
                json.dumps(warmup, ensure_ascii=False, indent=2) + "\n")
            if not warmup.get("choices"):
                raise RuntimeError(f"prefix warmup failed on {role}")
            warmup_metrics[role] = _read_metrics(protocol[f"{role}_port"])
            (out / role / "metrics_after_warmup.prom").write_text(warmup_metrics[role])
        prefill_payload = {
            "model": protocol["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": 1, "ignore_eos": True,
            "return_token_ids": True,
            "kv_transfer_params": {"do_remote_decode": True},
        }
        prefill = _post_json(protocol["producer_port"], prefill_payload)
        actual_prompt_ids = find_field(prefill, "prompt_token_ids")
        if len(actual_prompt_ids) != protocol["expected_prompt_tokens"]:
            raise ValueError(f"producer prompt length mismatch: {len(actual_prompt_ids)}")
        result["producer_submitted_prompt_tokens"] = len(actual_prompt_ids)
        (out / "prefill_response.json").write_text(json.dumps(prefill, ensure_ascii=False, indent=2) + "\n")
        transfer = decode_transfer_params(prefill)
        (out / "transfer_params.json").write_text(json.dumps(transfer, indent=2) + "\n")
        if protocol.get("representation") == "independent_pre_rope_svd":
            payload = _post_binary(protocol["producer_port"], b"", "/_pd/compressed/export")
            (out / "compressed_payload.bin").write_bytes(payload)
            receipt_body = _post_binary(protocol["consumer_port"], payload,
                                        "/_pd/compressed/import")
            receipt = json.loads(receipt_body)
            (out / "compressed_import_receipt.json").write_text(
                json.dumps(receipt, indent=2) + "\n")
            result["compressed_control_channel"] = {
                "payload_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                "producer_export_http_bytes": len(payload),
                "consumer_import_http_bytes": len(payload),
                "consumer_receipt": receipt,
                "accounting_rule": "one unique P-to-controller-to-D payload is added once to NIXL bytes",
            }
            result["total_pd_payload_bytes"] = len(payload)
        record = _stream_request(
            protocol["consumer_port"], protocol["model"], prompt, protocol["max_tokens"],
            "remote_decode", ignore_eos=True, return_token_ids=True,
            kv_transfer_params=transfer)
        (out / "decode_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        result["decode_status"] = record["status"]
        if record["status"] != "ok":
            raise RuntimeError(f"remote decode failed: {record.get('error', record)}")
        result["decode_output_token_ids"] = record["output_token_ids"]
        reference_rows = [json.loads(line) for line in
                          Path(protocol["aggregate_records"]).read_text().splitlines() if line.strip()]
        reference = next(row for row in reference_rows
                         if row["request_id"] == protocol["aggregate_request_id"])
        result["aggregate_exact_token_match"] = record["output_token_ids"] == reference["output_token_ids"]
        for role, port in (("producer", protocol["producer_port"]),
                           ("consumer", protocol["consumer_port"])):
            metrics = _read_metrics(port)
            (out / role / "metrics.prom").write_text(metrics)
            result[f"{role}_nixl_transfer"] = nixl_transfer_summary(metrics)
            result[f"{role}_cache_config"] = cache_config_summary(metrics)
            final_prefix = prefix_cache_summary(metrics)
            before_prefix = prefix_cache_summary(warmup_metrics[role]) \
                if role in warmup_metrics else {key: 0 for key in final_prefix}
            result[f"{role}_prefix_cache"] = {
                "warmup_performed": role in warmup_metrics,
                "measurement_delta": {key: final_prefix[key] - before_prefix[key]
                                      for key in final_prefix},
                "cumulative": final_prefix,
            }
        if protocol.get("representation") == "independent_pre_rope_svd":
            from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
            result["compressed_consumer_audit"] = compressed_consumer_audit(
                out, full_attention_layers_from_config(protocol["model"]))
            for role in ("producer", "consumer"):
                result[f"{role}_physical_cache"] = physical_cache_summary(
                    out / role / "physical_cache.jsonl")
            if protocol.get("audit_latent_values"):
                from submerge.eval.pd_compressed_state import compare_latent_directories
                result["latent_transfer_audit"] = compare_latent_directories(
                    str(out / "producer" / "latent_audit"),
                    str(out / "consumer" / "latent_audit"))
            result["total_pd_payload_bytes"] += \
                result["consumer_nixl_transfer"]["bytes_transferred"]
        if protocol.get("enable_kv_discard"):
            producer_metrics = (out / "producer/metrics.prom").read_text()
            running = metric_value(producer_metrics, "vllm:num_requests_running")
            waiting = metric_value(producer_metrics, "vllm:num_requests_waiting")
            if running != 0 or waiting != 0:
                raise RuntimeError(f"cannot discard producer KV with running={running}, waiting={waiting}")
            before = _query_gpu_memory_mib()
            response = _post_json(protocol["producer_port"], {}, path="/_pd/kv/discard")
            time.sleep(0.5)
            after = _query_gpu_memory_mib()
            result["kv_discard"] = {
                "running_requests_before": running, "waiting_requests_before": waiting,
                "response": response, "gpu_before_mib": before, "gpu_after_mib": after,
                "gpu_reduction_mib": before - after,
                "weights_discarded": False,
            }
            record_pool_release_observation(result, before, after)
        if protocol.get("stop_producer_after_decode"):
            before = _query_gpu_memory_mib()
            result["producer_stopped"] = _stop(processes["producer"])
            after = _query_gpu_memory_mib()
            result["producer_exit"] = {
                "gpu_before_mib": before, "gpu_after_consumer_only_mib": after,
                "whole_card_reduction_mib": before - after,
                "released_producer_kv_pool_bytes": protocol["kv_cache_memory_bytes"],
                "includes_model_process_release": True,
            }
            record_pool_release_observation(result, before, after)
        checks = {
            "producer_healthy": True, "consumer_healthy": True,
            "transfer_metadata_received": True,
            "decode_ok": record["status"] == "ok",
            "aggregate_exact_token_match": result["aggregate_exact_token_match"],
        }
        if protocol.get("representation") == "independent_pre_rope_svd":
            checks["compressed_consumer_state"] = \
                result["compressed_consumer_audit"]["status"] == "compressed_consumer_pass"
            if protocol.get("audit_latent_values"):
                checks["latent_transfer_exact"] = \
                    result["latent_transfer_audit"]["status"] == "latent_transfer_exact"
        for role in protocol.get("required_checks", {}).get("local_prefix_hits_on", []):
            checks[f"local_prefix_hits_{role}"] = \
                result[f"{role}_prefix_cache"]["measurement_delta"]["local_hits"] > 0
        if protocol.get("required_checks", {}).get("zero_nixl_bytes_transferred"):
            checks["zero_nixl_bytes_after_local_hit"] = \
                result["consumer_nixl_transfer"]["bytes_transferred"] == 0 \
                and result["consumer_prefix_cache"]["measurement_delta"]["local_hits"] > 0
        if protocol.get("required_checks", {}).get("positive_nixl_bytes_transferred"):
            checks["positive_nixl_bytes_transferred"] = \
                result["consumer_nixl_transfer"]["bytes_transferred"] > 0 \
                and result["consumer_nixl_transfer"]["successful_transfers"] > 0
        if protocol.get("enable_kv_discard"):
            checks["kv_only_physical_release"] = result["physical_kv_pool_release_observed"]
        if protocol.get("stop_producer_after_decode"):
            checks["producer_exit_released_kv_pool"] = result["producer_stopped"] \
                and result["physical_kv_pool_release_observed"] \
                and result["producer_exit"]["gpu_after_consumer_only_mib"] < \
                    result["producer_exit"]["gpu_before_mib"]
        result["checks"] = checks
        result["status"] = "pd_nixl_smoke_pass" if all(checks.values()) else "pd_nixl_smoke_failed"
    except Exception as exc:
        result.update({"status": "pd_nixl_smoke_failed", "error_type": type(exc).__name__,
                       "error": str(exc)})
    finally:
        for role in ("consumer", "producer"):
            result[f"{role}_stopped"] = _stop(processes[role])
            if monitors.get(role) is not None:
                result.update({f"{role}_host_rss": monitors[role].stop()})
        result.update(gpu_monitor.stop())
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        result["both_engines_stopped"] = result["producer_stopped"] and result["consumer_stopped"]
        if result["both_engines_stopped"] is False or result["gpu_memory_after_mib"] > 64:
            result["status"] = "pd_nixl_smoke_failed"
        if protocol.get("required_checks", {}).get("whole_card_peak_below_14336_mib") \
                and result.get("gpu_memory_used_mib_max", 0) > protocol["memory_warning_threshold_mib"]:
            result["status"] = "pd_nixl_smoke_failed"
            result["memory_warning_gate_pass"] = False
        (out / "run_state.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != "pd_nixl_smoke_pass":
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    run(Path(args.protocol), Path(args.out_dir))


if __name__ == "__main__":
    main()
