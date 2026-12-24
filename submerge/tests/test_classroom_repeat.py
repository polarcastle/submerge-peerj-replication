import json

import pytest

from scripts.rev7_classroom_repeat import aggregate, distribution
from scripts.rev7_pd_matched_audit import audit as audit_matched
from scripts.rev7_pd_nixl_repeat import aggregate as aggregate_pd


def test_repeat_distribution_uses_sample_sd():
    result = distribution([1.0, 2.0, 3.0])
    assert result["n"] == 3
    assert result["mean"] == 2.0
    assert result["sd"] == 1.0
    assert result["median"] == 2.0


def test_native_repeat_aggregate_uses_all_request_observations(tmp_path):
    for round_id in range(2):
        root = tmp_path / f"round_{round_id:02d}" / "arm"
        root.mkdir(parents=True)
        record = {"request_id": "measurement_00_000", "status": "ok",
                  "ttft_ms": 10.0 + round_id, "tpot_ms": 2.0, "e2e_ms": 20.0,
                  "output_token_ids": [1, 2]}
        (root / "arm").mkdir()
        (root / "arm/records.jsonl").write_text(json.dumps(record) + "\n")
        (root / "arm/summary.json").write_text(json.dumps(
            {"status": "production_server_smoke_pass", "gpu_memory_used_mib_max": 100}))
        state = {"status": "classroom_kv_smoke_executed", "arms": {"arm": {
            "cache_metrics_measurement_delta": {"vllm:prefix_cache_hits|GPU": 4.0}}}}
        (root / "run_state.json").write_text(json.dumps(state))
    result = aggregate(tmp_path, 2, ["arm"], "synthetic")
    assert result["arms"]["arm"]["n_request_observations"] == 2
    assert result["arms"]["arm"]["ttft_ms"]["mean"] == 10.5
    assert result["arms"]["arm"]["local_hit_tokens_total"] == 8


def test_native_repeat_rejects_cross_arm_output_mismatch(tmp_path):
    for round_id in range(2):
        for arm in ("cold", "cached"):
            root = tmp_path / f"round_{round_id:02d}" / arm
            (root / arm).mkdir(parents=True)
            record = {"request_id": "measurement_00_000", "status": "ok",
                      "ttft_ms": 10.0, "tpot_ms": 2.0, "e2e_ms": 20.0,
                      "output_token_ids": [1, 2 if arm == "cold" else 3]}
            (root / arm / "records.jsonl").write_text(json.dumps(record) + "\n")
            (root / arm / "summary.json").write_text(json.dumps(
                {"status": "production_server_smoke_pass", "gpu_memory_used_mib_max": 100}))
            state = {"status": "classroom_kv_smoke_executed", "arms": {arm: {
                "cache_metrics_measurement_delta": {}}}}
            (root / "run_state.json").write_text(json.dumps(state))
    try:
        aggregate(tmp_path, 2, ["cold", "cached"], "synthetic")
    except ValueError as exc:
        assert "between cache arms" in str(exc)
    else:
        raise AssertionError("cross-arm output mismatch must fail the repeat audit")


def test_pd_repeat_aggregate_checks_release_and_output_stability(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps({"required_checks": {}}))
    for round_id in range(2):
        root = tmp_path / f"round_{round_id:02d}"
        root.mkdir()
        state = {"status": "pd_nixl_smoke_pass", "gpu_memory_used_mib_max": 14000,
                 "decode_output_token_ids": [1, 2], "aggregate_exact_token_match": True,
                 "physical_kv_reduction_claimed": False,
                 "physical_kv_pool_release_observed": True,
                 "consumer_nixl_transfer": {"successful_transfers": 1,
                     "bytes_transferred": 87162880, "descriptors": 104,
                     "transfer_time_seconds": 0.002, "post_time_seconds": 0.001},
                 "producer_exit": {"whole_card_reduction_mib": 6000,
                                   "released_producer_kv_pool_bytes": 224 * 2**20}}
        record = {"ttft_ms": 100.0 + round_id, "tpot_ms": 20.0, "e2e_ms": 200.0}
        (root / "run_state.json").write_text(json.dumps(state))
        (root / "decode_record.json").write_text(json.dumps(record))
    result = aggregate_pd(tmp_path, 2)
    assert result["n_independent_process_pairs"] == 2
    assert result["ttft_ms"]["mean"] == 100.5
    assert result["outputs_stable_and_match_aggregate"] is True


def test_pd_repeat_rejects_whole_card_release_as_kv_saving_claim(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps({"required_checks": {}}))
    root = tmp_path / "round_00"
    root.mkdir()
    state = {"status": "pd_nixl_smoke_pass", "gpu_memory_used_mib_max": 14000,
             "decode_output_token_ids": [1, 2], "aggregate_exact_token_match": True,
             "physical_kv_reduction_claimed": True,
             "physical_kv_pool_release_observed": True,
             "consumer_nixl_transfer": {"successful_transfers": 1,
                 "bytes_transferred": 87162880, "descriptors": 104,
                 "transfer_time_seconds": 0.002, "post_time_seconds": 0.001},
             "producer_exit": {"whole_card_reduction_mib": 6000,
                               "released_producer_kv_pool_bytes": 224 * 2**20}}
    (root / "run_state.json").write_text(json.dumps(state))
    (root / "decode_record.json").write_text(json.dumps(
        {"ttft_ms": 100.0, "tpot_ms": 20.0, "e2e_ms": 200.0}))
    try:
        aggregate_pd(tmp_path, 1)
    except ValueError as exc:
        assert "release mismatch" in str(exc)
    else:
        raise AssertionError("KV-saving claim must invalidate the repeat aggregate")


def test_pd_repeat_accepts_zero_transfer_only_after_consumer_prefix_hit(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps(
        {"required_checks": {"zero_nixl_bytes_transferred": True}}))
    root = tmp_path / "round_00"
    root.mkdir()
    state = {"status": "pd_nixl_smoke_pass", "gpu_memory_used_mib_max": 14000,
             "decode_output_token_ids": [1, 2], "aggregate_exact_token_match": True,
             "physical_kv_reduction_claimed": False, "physical_kv_pool_release_observed": True,
             "consumer_nixl_transfer": {"successful_transfers": 0, "bytes_transferred": 0,
                 "descriptors": 0, "transfer_time_seconds": 0.0, "post_time_seconds": 0.0},
             "consumer_prefix_cache": {"measurement_delta": {"local_hits": 1443}},
             "producer_exit": {"whole_card_reduction_mib": 6000,
                               "released_producer_kv_pool_bytes": 256 * 2**20}}
    (root / "run_state.json").write_text(json.dumps(state))
    (root / "decode_record.json").write_text(json.dumps(
        {"ttft_ms": 30.0, "tpot_ms": 20.0, "e2e_ms": 100.0}))
    result = aggregate_pd(tmp_path, 1)
    assert result["exact_prefix_transfer_avoidance_observed"] is True
    state["consumer_prefix_cache"]["measurement_delta"]["local_hits"] = 0
    (root / "run_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="output or release mismatch"):
        aggregate_pd(tmp_path, 1)


def test_pd_matched_audit_compares_tokens_and_latency():
    native = {"status": "classroom_repeat_complete", "n_rounds": 10,
              "cross_arm_exact_token_match": True, "arms": {}}
    for index, arm in enumerate(["fp8_no_prefix_pd_matched", "fp8_prefix_pd_matched"]):
        native["arms"][arm] = {"ttft_ms": {"mean": 100.0 - 50 * index},
                               "tpot_ms": {"mean": 12.0}, "e2e_ms": {"mean": 200.0},
                               "gpu_peak_mib": {"mean": 7000}}
    pd = {"status": "pd_nixl_repeat_complete", "n_independent_process_pairs": 10,
          "ttft_ms": {"mean": 150.0}, "tpot_ms": {"mean": 20.0},
          "e2e_ms": {"mean": 300.0}, "whole_card_peak_mib": {"mean": 14000}}
    rows = {arm: [{"request_id": "measurement_00_000", "status": "ok",
                   "output_token_ids": [1, 2]}] for arm in native["arms"]}
    result = audit_matched(native, pd, rows, {"output_token_ids": [1, 2]})
    assert result["status"] == "pd_matched_native_audit_pass"
    assert result["pd_over_native_prefix_ttft_ratio"] == 3.0
    assert result["native_prefix_over_cold_ttft_ratio"] == 0.5
