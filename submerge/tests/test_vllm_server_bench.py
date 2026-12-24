import json
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.rev7_vllm_server_bench import (GPUMemoryMonitor, ProcessTreeMemoryMonitor,
                                            _arrival_offsets,
                                            _chat_template_arguments, _cpu_offload_arguments,
                                            _execute_round, _kv_transfer_arguments,
                                            _live_disk_storage, _measurement_summary,
                                            _parse_nvidia_smi_memory,
                                            _percentile, _prompts, _stream_request,
                                            _submerge_capture_summary, _submerge_server_command)
from submerge.constants import FULL_ATTN_LAYERS


class _SSEHandler(BaseHTTPRequestHandler):
    include_usage = True
    cached_tokens = None

    def do_POST(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        chunks = [
            {"choices": [{"delta": {"content": "A"}}]},
            {"choices": [{"delta": {"content": "B"}}]},
        ]
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        if self.include_usage:
            usage = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
            if self.cached_tokens is not None:
                usage["usage"]["prompt_tokens_details"] = {"cached_tokens": self.cached_tokens}
            self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True

    def log_message(self, *args):
        pass


@contextmanager
def _server(handler_class):
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
    except PermissionError as exc:
        pytest.skip(f"local TCP sockets are not permitted in this environment: {exc}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_socket_permission_restriction_is_an_explicit_skip(monkeypatch):
    def denied(*args):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(sys.modules[__name__], "ThreadingHTTPServer", denied)
    with pytest.raises(pytest.skip.Exception, match="local TCP sockets"):
        with _server(_SSEHandler):
            pass


def test_stream_request_reads_ttft_usage_and_output():
    with _server(_SSEHandler) as server:
        record = _stream_request(server.server_address[1], "test-model", "hello", 4, "r0")
    assert record["status"] == "ok"
    assert record["text"] == "AB"
    assert record["completion_tokens"] == 2
    assert record["prompt_tokens"] == 5
    assert record["ttft_ms"] >= 0
    assert record["tpot_ms"] >= 0
    assert record["e2e_ms"] >= record["ttft_ms"]


def test_stream_request_records_cached_and_computed_prompt_tokens():
    class CachedUsage(_SSEHandler):
        cached_tokens = 3

    with _server(CachedUsage) as server:
        record = _stream_request(server.server_address[1], "test-model", "hello", 4, "cached")
    assert record["status"] == "ok"
    assert record["cached_prompt_tokens"] == 3
    assert record["computed_prompt_tokens"] == 2


def test_stream_request_rejects_missing_token_usage():
    class NoUsage(_SSEHandler):
        include_usage = False

    with _server(NoUsage) as server:
        record = _stream_request(server.server_address[1], "test-model", "hello", 4, "r1")
    assert record["status"] == "error"
    assert "lacks completion token usage" in record["error"]


def test_percentile_uses_nearest_rank():
    assert _percentile([3, 1, 2], 0.50) == 2
    assert _percentile([3, 1, 2], 0.99) == 3
    assert _percentile([], 0.50) is None


def test_gpu_monitor_records_whole_card_peak():
    called = threading.Event()

    def query():
        called.set()
        return 123

    monitor = GPUMemoryMonitor(query_fn=query)
    monitor.start()
    assert called.wait(timeout=2)
    result = monitor.stop()
    assert result["gpu_memory_used_mib_max"] == 123
    assert _parse_nvidia_smi_memory("123\n") == 123


def test_process_tree_monitor_records_peak_rss():
    called = threading.Event()

    def query():
        called.set()
        return 2048

    monitor = ProcessTreeMemoryMonitor(0, query_fn=query)
    monitor.start()
    assert called.wait(timeout=2)
    result = monitor.stop()
    assert result["host_process_tree_rss_mib_max"] == 2.0


def test_shared_prompts_keep_long_prefix_and_unique_prompts_vary():
    unique = _prompts("unique", 8)
    shared = _prompts("shared", 8)
    assert len(unique) == len(shared) == 8
    assert len(set(unique)) == 4
    assert len({text.split("\n\nQuestion")[0] for text in shared}) == 1
    assert all(text.endswith(("What is the main topic?", "Why is the reservoir important?",
                             "Which processes are described?", "What does the report measure?"))
               for text in shared)
    classroom = _prompts("classroom", 2)
    assert len(classroom[0]) > 4 * len(shared[0])
    assert classroom[0].split("\n\nQuestion")[0] == classroom[1].split("\n\nQuestion")[0]


class _CompletionHandler(_SSEHandler):
    def do_POST(self):
        self.server.received_path = self.path
        self.server.received_payload = json.loads(
            self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for index, text in enumerate(("A", "B")):
            self.wfile.write(f'data: {json.dumps({"choices": [{"text": text, "token_ids": [50 + index]}]})}\n\n'.encode())
        usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True


def test_token_prompt_uses_completions_without_another_chat_template():
    with _server(_CompletionHandler) as server:
        record = _stream_request(server.server_address[1], "test-model", [10, 20, 30], 4, "tokens")
    assert server.received_path == "/v1/completions"
    assert server.received_payload["prompt"] == [10, 20, 30]
    assert "messages" not in server.received_payload
    assert record["status"] == "ok"
    assert record["text"] == "AB"
    assert record["prompt_format"] == "token_ids"
    assert record["prompt_tokens"] == 3
    with _server(_CompletionHandler) as server:
        record = _stream_request(server.server_address[1], "test-model", [10, 20, 30], 4,
                                 "tokens", return_token_ids=True)
    assert server.received_payload["return_token_ids"] is True
    assert record["output_token_ids"] == [50, 51]


def test_measurement_summary_aggregates_only_successful_requests():
    rows = [{"status": "ok", "ttft_ms": 10.0, "tpot_ms": 5.0,
             "e2e_ms": 20.0, "completion_tokens": 3} for _ in range(3)]
    rows.append({"status": "error"})
    result = _measurement_summary(rows, 2000.0)
    assert result["n_ok"] == 3
    assert result["n_failed"] == 1
    assert result["throughput_requests_per_s"] == 1.5
    assert result["throughput_completion_tokens_per_s"] == 4.5
    assert result["ttft_ms"]["p50"] == 10.0
    assert result["e2e_ms"]["p99"] == 20.0


def test_arrival_offsets_are_seeded_and_nonnegative():
    first = _arrival_offsets(5, 100.0, 7)
    assert first == _arrival_offsets(5, 100.0, 7)
    assert first[0] == 0.0
    assert all(b > a for a, b in zip(first, first[1:]))
    assert first != _arrival_offsets(5, 100.0, 8)
    assert _arrival_offsets(3, 0.0, 7) == [0.0, 0.0, 0.0]


def test_arrival_time_includes_client_queue_in_latency():
    with _server(_SSEHandler) as server:
        record = _stream_request(server.server_address[1], "test-model", "hello", 4, "queued",
                                 arrival_time=time.perf_counter() - 0.05)
    assert record["status"] == "ok"
    assert record["queue_delay_ms"] >= 40.0
    assert record["ttft_ms"] >= record["queue_delay_ms"]
    assert record["e2e_ms"] >= record["ttft_ms"]


def test_execute_round_records_reproducible_open_loop_schedule():
    arrivals = []

    def request(port, model, prompt, max_tokens, request_id, arrival_time=None, ignore_eos=False):
        arrivals.append(arrival_time)
        time.sleep(0.002)
        delay = (time.perf_counter() - arrival_time) * 1000 if arrival_time is not None else 0.0
        return {"status": "ok", "ttft_ms": delay + 1, "tpot_ms": 1.0,
                "e2e_ms": delay + 3, "completion_tokens": 2, "prompt_tokens": 3,
                "queue_delay_ms": delay}

    records, wall_ms, info = _execute_round(
        0, "model", ["a", "b", "c", "d"], [0, 1, 2, 3], 2, 1, 0, "measurement",
        arrival_rate=200.0, arrival_seed=7, request_fn=request)
    assert len(records) == 4
    assert wall_ms > 0
    assert arrivals == sorted(arrivals)
    assert all(value is not None for value in arrivals)
    assert info["arrival_mode"] == "poisson_open_loop"
    assert info["arrival_schedule_sha256"] == _execute_round(
        0, "model", ["a", "b", "c", "d"], [0, 1, 2, 3], 2, 1, 0, "measurement",
        arrival_rate=200.0, arrival_seed=7, request_fn=request)[2]["arrival_schedule_sha256"]
    summary = _measurement_summary(records, wall_ms)
    assert summary["n_ok"] == 4
    assert summary["queue_delay_ms"]["p50"] >= 0.0


def test_cpu_offload_arguments_are_explicit_and_default_is_unchanged():
    assert _cpu_offload_arguments(0, "auto") == []
    assert _cpu_offload_arguments(2.0, "uva") == [
        "--cpu-offload-gb", "2.0", "--offload-backend", "uva"]
    with pytest.raises(ValueError, match="non-negative"):
        _cpu_offload_arguments(-0.1, "auto")


def test_negative_prefix_flag_is_accepted_by_benchmark_cli():
    result = subprocess.run([sys.executable, "scripts/rev7_vllm_server_bench.py",
                             "--no-enable_prefix_caching", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--no-enable_prefix_caching" in result.stdout


def test_kv_transfer_arguments_preserve_connector_and_disk_configuration():
    extra = json.dumps({"kv_offload_backend": "disk", "disk_path": "/tmp/kv"})
    arguments = _kv_transfer_arguments(
        "SimpleCPUOffloadConnector", "kv_both", extra, "fail")
    assert arguments[0] == "--kv-transfer-config"
    assert json.loads(arguments[1]) == {
        "kv_connector": "SimpleCPUOffloadConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"kv_offload_backend": "disk", "disk_path": "/tmp/kv"},
        "kv_load_failure_policy": "fail",
    }
    assert _kv_transfer_arguments(None, "kv_both", "{}", "fail") == []
    with pytest.raises(ValueError, match="JSON object"):
        _kv_transfer_arguments("Connector", "kv_both", "[]", "fail")


def test_live_disk_storage_records_pre_shutdown_file(tmp_path):
    path = tmp_path / "kv.rank_0"
    path.write_bytes(b"x" * 4096)
    extra = json.dumps({"kv_offload_backend": "disk", "disk_path": str(tmp_path / "kv")})
    result = _live_disk_storage(extra)
    assert result["exists"] is True
    assert result["file_bytes"] == 4096
    assert result["allocated_bytes"] >= 4096
    path.unlink()
    assert _live_disk_storage(extra)["exists"] is False


def test_multi_mode_cli_flags_and_registry_requirement(tmp_path):
    result = subprocess.run([sys.executable, "scripts/rev7_vllm_server_bench.py",
                             "--submerge_multi_independent", "--submerge_cohort",
                             "--prompt_registry", "registry.json", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--submerge_multi_independent" in result.stdout
    assert "--submerge_cohort" in result.stdout
    result = subprocess.run([sys.executable, "scripts/rev7_vllm_server_bench.py",
                             "--submerge_mode", "active", "--submerge_multi_independent",
                             "--disable_thinking",
                             "--prompt_mode", "shared", "--n_requests", "2",
                             "--out_dir", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 1
    assert "requires a prompt registry" in result.stderr


def test_ignore_eos_is_sent_and_recorded():
    class IgnoreEOSHandler(_SSEHandler):
        def do_POST(self):
            self.server.payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            super().do_POST()

    with _server(IgnoreEOSHandler) as server:
        record = _stream_request(server.server_address[1], "model", "hello", 4, "r0",
                                 ignore_eos=True)
    assert server.payload["ignore_eos"] is True
    assert record["ignore_eos"] is True


def test_kv_transfer_params_are_forwarded_to_remote_prefill_request():
    class TransferHandler(_SSEHandler):
        def do_POST(self):
            self.server.payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            super().do_POST()

    params = {"do_remote_prefill": True, "remote_engine_id": "engine-p"}
    with _server(TransferHandler) as server:
        record = _stream_request(server.server_address[1], "model", "hello", 4, "remote",
                                 kv_transfer_params=params)
    assert server.payload["kv_transfer_params"] == params
    assert record["status"] == "ok"


def test_chat_template_arguments_explicitly_disable_thinking():
    expected = ["--default-chat-template-kwargs=" + json.dumps({"enable_thinking": False})]
    assert _chat_template_arguments(False) == []
    assert _chat_template_arguments(True) == expected
    command = _submerge_server_command(
        ["python", "-m", "vllm.entrypoints.openai.api_server"], "active")
    command.extend(_chat_template_arguments(True))
    assert command[-1] == expected[0]


def test_submerge_server_command_preserves_native_and_registers_custom_architecture():
    native = ["python", "-m", "vllm.entrypoints.openai.api_server", "--model", "model"]
    assert _submerge_server_command(native, "native") is native
    command = _submerge_server_command(native, "active")
    assert command[:2] == ["python", "-c"]
    assert "register_submerge_model()" in command[2]
    assert command[3:-3] == native[3:]
    assert command[3] == "--model"
    assert command[-1] == "--disable-chunked-prefill"
    assert json.loads(command[-2]) == {
        "architectures": ["SubmergeQwen3_5ForCausalLM"]}
    with pytest.raises(ValueError, match="native api_server module"):
        _submerge_server_command(["python", "server.py"], "active")


def test_submerge_capture_summary_requires_all_layers_and_counts_logical_bytes(tmp_path):
    for layer in FULL_ATTN_LAYERS:
        path = tmp_path / "shadow" / f"layer_{layer}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "production_compression_enabled": True,
            "attention_uses_compressed_reconstruction": True,
            "native_paged_attention_bypassed": True,
            "reference_storage_not_freed": True,
            "active_merge_enabled": False,
            "layer": {"tokens": 17, "decode_steps": 16, "prefill_count": 1,
                      "compressed_bytes": 1000, "dense_reference_bytes": 2000},
        }))
    summary = _submerge_capture_summary(tmp_path, "active", expected_tokens=17,
                                        expected_decode_steps=16, expected_prefill_count=1)
    assert summary["submerge_compressed_attention_recorded"] is True
    assert summary["submerge_logical_bytes_ratio"] == 0.5
    assert summary["request_prefill_count"] == 1
    assert summary["last_request_decode_steps"] == 16
    with pytest.raises(RuntimeError, match="invalid SubMerge serving capture"):
        _submerge_capture_summary(tmp_path, "active", expected_tokens=18,
                                  expected_decode_steps=16, expected_prefill_count=1)
    with pytest.raises(RuntimeError, match="invalid SubMerge serving capture"):
        _submerge_capture_summary(tmp_path, "active", expected_tokens=17,
                                  expected_decode_steps=127, expected_prefill_count=5)
    assert summary["physical_memory_saving_claimed"] is False
    assert len(summary["submerge_shadow_records"]) == 8
    broken = json.loads((tmp_path / "shadow" / "layer_3.json").read_text())
    broken["production_compression_enabled"] = False
    (tmp_path / "shadow" / "layer_3.json").write_text(json.dumps(broken))
    with pytest.raises(RuntimeError, match="invalid SubMerge serving capture"):
        _submerge_capture_summary(tmp_path, "active")
    assert _submerge_capture_summary(tmp_path, "native")["submerge_shadow_records"] is None


def test_prefix_first_requires_the_complete_hybrid_protocol(tmp_path):
    result = subprocess.run([sys.executable, "scripts/rev7_vllm_server_bench.py",
                             "--submerge_prefix_first", "--out_dir", str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "prefix-first hybrid requires" in result.stderr
    help_result = subprocess.run([sys.executable, "scripts/rev7_vllm_server_bench.py",
                                  "--submerge_prefix_first", "--hybrid_workload", "x", "--help"],
                                 capture_output=True, text=True)
    assert help_result.returncode == 0
    assert "--submerge_prefix_first" in help_result.stdout
    assert "--hybrid_workload" in help_result.stdout


def test_hybrid_schedule_excludes_warmup_from_measurement():
    from scripts.rev7_vllm_server_bench import _hybrid_schedule

    rows = [{"phase": "warmup", "expected_path": "prefix_only"},
            {"phase": "measurement", "expected_path": "prefix_only"},
            {"phase": "measurement", "expected_path": "submerge"},
            {"phase": "measurement", "expected_path": "submerge"}]
    assert _hybrid_schedule(rows) == ([0], [1, 2, 3])
    with pytest.raises(ValueError, match="warmup and measurement"):
        _hybrid_schedule(rows[1:])


def test_eviction_round_submits_target_and_waits_for_reset(monkeypatch, tmp_path):
    from scripts import rev7_vllm_server_bench as module
    from submerge.eval import vllm_cache_reset

    calls = []

    def fake_round(port, model, prompts, indices, *args, **kwargs):
        return ([{"request_id": f"request-{indices[0]}", "status": "ok"}], 1.0, {})

    def fake_reset(control, token_ids, *, submit, timeout_s=30.0):
        calls.append(list(token_ids))
        submit()
        return {"success": True, "target_sha256": "target"}

    monkeypatch.setattr(module, "_execute_round", fake_round)
    monkeypatch.setattr(vllm_cache_reset, "request_native_prefix_reset", fake_reset)
    workload = [{"prompt_token_ids": [9], "reset_prefix_cache_before": False},
                {"prompt_token_ids": [10], "reset_prefix_cache_before": True},
                {"prompt_token_ids": [11], "reset_prefix_cache_before": True}]
    records, _, info = module._execute_eviction_round(
        0, "model", [[9], [10], [11]], [0, 1, 2], workload, tmp_path, 0, 4, True)
    assert calls == [[10], [11]]
    assert [row["request_id"] for row in records] == ["request-0", "request-1", "request-2"]
    assert info["native_prefix_reset_count"] == 2
