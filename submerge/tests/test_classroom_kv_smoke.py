import json
from pathlib import Path

from scripts.rev7_classroom_kv_smoke import (build_arm_command, cache_metric_delta,
                                             cache_metric_snapshot, compare_arm_tokens,
                                             engine_log_evidence, storage_snapshot)


def _protocol():
    return {
        "models": {"bf16": "/models/bf16"},
        "prompt_mode": "shared",
        "n_requests": 2,
        "warmup_requests": 1,
        "concurrency": 1,
        "max_num_seqs": 1,
        "repetitions": 1,
        "max_tokens": 8,
        "max_model_len": 512,
        "gpu_memory_utilization": 0.46,
        "model_dtype": "bfloat16",
        "kv_cache_metrics": True,
        "enable_logging_iteration_details": True,
        "connector": {
            "name": "SimpleCPUOffloadConnector",
            "kv_role": "kv_both",
            "kv_load_failure_policy": "fail",
            "disk": {"kv_offload_backend": "disk", "disk_capacity_bytes": 1024},
        },
    }


def test_arm_command_enforces_native_token_recording_and_disk_path(tmp_path):
    arm = {"arm_id": "disk", "model": "bf16", "prefix": True,
           "kv_cache_dtype": "fp8", "calculate_kv_scales": True, "connector": "disk"}
    command = build_arm_command(_protocol(), arm, tmp_path / "arm", 18000)
    assert command[command.index("--kv_cache_dtype") + 1] == "fp8"
    assert command[command.index("--max_num_seqs") + 1] == "1"
    assert "--kv_cache_metrics" in command
    assert "--enable_logging_iteration_details" in command
    assert "--return_token_ids" in command
    assert "--disable_thinking" in command
    extra = json.loads(command[command.index("--kv_connector_extra_config") + 1])
    assert extra["disk_path"] == str(tmp_path / "arm/kv_disk")
    assert extra["kv_offload_backend"] == "disk"


def test_arm_command_allows_natural_eos_for_quality_trace(tmp_path):
    protocol = _protocol()
    protocol["ignore_eos"] = False
    arm = {"arm_id": "native", "model": "bf16", "prefix": True}
    command = build_arm_command(protocol, arm, tmp_path / "arm", 18000)
    assert "--ignore_eos" not in command


def _write_records(path: Path, token_ids: list[int], cached: int) -> None:
    path.mkdir(exist_ok=True)
    row = {"request_id": "measurement_00_000", "status": "ok",
           "output_token_ids": token_ids, "cached_prompt_tokens": cached,
           "computed_prompt_tokens": 10 - cached}
    (path / "records.jsonl").write_text(json.dumps(row) + "\n")


def test_compare_arm_tokens_requires_identical_request_outputs(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    _write_records(left, [1, 2, 3], 0)
    _write_records(right, [1, 2, 3], 8)
    result = compare_arm_tokens(left, right)
    assert result["all_exact_token_match"] is True
    assert result["records"][0]["right_computed_prompt_tokens"] == 2
    _write_records(right, [1, 2, 4], 8)
    assert compare_arm_tokens(left, right)["all_exact_token_match"] is False


def test_storage_snapshot_reports_file_and_allocated_bytes(tmp_path):
    payload = b"kv-cache" * 128
    (tmp_path / "block.bin").write_bytes(payload)
    result = storage_snapshot(tmp_path)
    assert result["file_count"] == 1
    assert result["file_bytes"] == len(payload)
    assert result["allocated_bytes"] >= len(payload)
    assert len(result["files"]["block.bin"]["sha256"]) == 64


def test_engine_evidence_returns_observed_log_lines(tmp_path):
    path = tmp_path / "server.log"
    path.write_text("Prefix cache hit rate: 50.0%\nSimpleCPUOffloadConnector backend=disk\n")
    evidence = engine_log_evidence(path)
    assert len(evidence["prefix"]) == 1
    assert len(evidence["connector"]) == 1
    assert evidence["external_hit"] == []


def test_cache_metrics_measure_local_and_external_hit_deltas(tmp_path):
    warmup = tmp_path / "warmup.prom"
    after = tmp_path / "after.prom"
    warmup.write_text(
        'vllm:prefix_cache_hits_total{engine="0"} 2\n'
        'vllm:external_prefix_cache_hits_total{engine="0",cache_hit_source="HOST"} 1\n')
    after.write_text(
        'vllm:prefix_cache_hits_total{engine="0"} 5\n'
        'vllm:external_prefix_cache_hits_total{engine="0",cache_hit_source="HOST"} 4\n')
    before_snapshot = cache_metric_snapshot(warmup)
    after_snapshot = cache_metric_snapshot(after)
    delta = cache_metric_delta(after_snapshot, before_snapshot)
    assert delta["vllm:prefix_cache_hits|GPU"] == 3
    assert delta["vllm:external_prefix_cache_hits|HOST"] == 3
