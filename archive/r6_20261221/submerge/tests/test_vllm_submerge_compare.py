from copy import deepcopy

import pytest

from scripts.rev7_vllm_submerge_compare import compare_runs


def _runs():
    common = {"status": "production_server_smoke_pass", "model": "model",
              "n_requests": 1, "concurrency": 1, "max_tokens": 2, "prompt_mode": "shared",
              "ignore_eos": True, "enable_prefix_caching": False, "repetitions": 1,
              "warmup_requests": 1, "wall_ms": 100.0,
              "throughput_completion_tokens_per_s": 20.0,
              "ttft_ms": {"p50": 30.0}, "tpot_ms": {"p50": 10.0},
              "e2e_ms": {"p50": 50.0}, "gpu_memory_used_mib_max": 100}
    native = {**common, "submerge_mode": "native"}
    active = {**common, "submerge_mode": "active", "wall_ms": 200.0,
              "throughput_completion_tokens_per_s": 10.0,
              "ttft_ms": {"p50": 60.0}, "tpot_ms": {"p50": 20.0},
              "e2e_ms": {"p50": 100.0}, "gpu_memory_used_mib_max": 120,
              "submerge_compressed_attention_recorded": True,
              "reference_storage_not_freed": True, "active_merge_enabled": False,
              "request_prefill_count": 2, "last_request_decode_steps": 1,
              "last_request_tokens": 5, "submerge_logical_bytes_ratio": 0.5}
    records = [{"request_id": "measurement_00_000", "status": "ok", "prompt_tokens": 4,
                "completion_tokens": 2, "tpot_ms": 10.0, "ttft_ms": 30.0, "text": "ab"}]
    active_records = [{**records[0], "tpot_ms": 20.0, "ttft_ms": 60.0}]
    return native, active, records, active_records


def test_compare_runs_checks_protocol_and_computes_paired_ratios():
    result = compare_runs(*_runs())
    assert result["n_pairs"] == 1
    assert result["active_over_native"]["wall_ms"] == 2.0
    assert result["active_over_native"]["throughput_completion_tokens_per_s"] == 0.5
    assert result["active_over_native"]["tpot_ms_p50"] == 2.0
    assert result["exact_text_match_rate"] == 1.0
    assert result["gpu_memory_peak_delta_mib"] == 20
    assert result["task_quality_evaluated"] is False
    assert result["physical_memory_saving_claim_allowed"] is False


def test_compare_runs_rejects_invalid_lifecycle_or_protocol():
    native, active, records, active_records = _runs()
    active["request_prefill_count"] = 5
    with pytest.raises(ValueError, match="lifecycle"):
        compare_runs(native, active, records, active_records)
    native, active, records, active_records = _runs()
    native["prompt_mode"] = "unique"
    with pytest.raises(ValueError, match="protocol mismatch"):
        compare_runs(native, active, records, active_records)
    native, active, records, active_records = _runs()
    active_records[0]["prompt_tokens"] = 3
    with pytest.raises(ValueError, match="invalid request pair"):
        compare_runs(native, active, records, active_records)
