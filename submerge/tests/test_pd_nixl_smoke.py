import json

import pytest

from scripts.rev7_pd_nixl_smoke import (cache_config_summary, compressed_consumer_audit,
                                        decode_transfer_params, nixl_transfer_summary,
                                        physical_cache_summary,
                                        record_pool_release_observation, server_command)


def test_decode_transfer_params_extracts_nested_metadata_and_prompt_ids():
    response = {"choices": [{"prompt_token_ids": [10, 20],
                             "kv_transfer_params": {"remote_engine_id": "p",
                                                    "remote_request_id": "req",
                                                    "do_remote_decode": True}}]}
    result = decode_transfer_params(response)
    assert result == {"remote_engine_id": "p", "remote_request_id": "req",
                      "do_remote_prefill": True, "prompt_token_ids": [10, 20]}


def test_decode_transfer_params_rejects_missing_remote_request():
    with pytest.raises(ValueError, match="remote_request_id"):
        decode_transfer_params({"prompt_token_ids": [1],
                                "kv_transfer_params": {"remote_engine_id": "p"}})


def test_pool_release_observation_never_becomes_kv_saving_claim():
    result = {"physical_kv_reduction_claimed": False,
              "physical_kv_pool_release_observed": False}
    record_pool_release_observation(result, 13703, 7076)
    assert result["physical_kv_pool_release_observed"] is True
    assert result["physical_kv_reduction_claimed"] is False
    record_pool_release_observation(result, 100, 100)
    assert result["physical_kv_pool_release_observed"] is False
    assert result["physical_kv_reduction_claimed"] is False


def test_nixl_server_command_enforces_gdn_compatible_transfer_configuration():
    protocol = {"model": "/model", "kv_cache_dtype": "auto", "max_model_len": 2048,
                "gpu_memory_utilization": 0.4, "producer_port": 18000,
                "kv_cache_memory_bytes": 268435456}
    command = server_command(protocol, "producer")
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    assert transfer["kv_connector"] == "NixlConnector"
    assert transfer["kv_role"] == "kv_producer"
    assert transfer["kv_connector_extra_config"]["backends"] == ["UCX"]
    assert transfer["kv_load_failure_policy"] == "fail"
    assert "--enable-prefix-caching" in command
    assert "--disable-chunked-prefill" in command
    assert command[command.index("--kv-cache-memory-bytes") + 1] == "268435456"
    cold = dict(protocol, enable_prefix_caching=False)
    assert "--no-enable-prefix-caching" in server_command(cold, "producer")


def test_kv_discard_uses_custom_producer_entry_and_metrics_are_parsed():
    from scripts.rev7_pd_nixl_smoke import metric_value

    protocol = {"model": "/model", "kv_cache_dtype": "fp8", "max_model_len": 2048,
                "gpu_memory_utilization": 0.45, "producer_port": 18000,
                "enable_kv_discard": True}
    command = server_command(protocol, "producer")
    assert command[1:3] == ["-c", "from submerge.eval.pd_kv_release import main; main()"]
    metrics = 'vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting{engine="0"} 2\n'
    assert metric_value(metrics, "vllm:num_requests_running") == 0
    assert metric_value(metrics, "vllm:num_requests_waiting") == 2


def test_nixl_transfer_summary_reads_actual_consumer_telemetry():
    metrics = """vllm:nixl_bytes_transferred_count{engine=\"0\"} 1.0
vllm:nixl_bytes_transferred_sum{engine=\"0\"} 87162880.0
vllm:nixl_num_descriptors_sum{engine=\"0\"} 104.0
vllm:nixl_xfer_time_seconds_sum{engine=\"0\"} 0.0022
vllm:nixl_post_time_seconds_sum{engine=\"0\"} 0.000957
"""
    assert nixl_transfer_summary(metrics) == {
        "successful_transfers": 1, "bytes_transferred": 87162880,
        "descriptors": 104, "transfer_time_seconds": 0.0022,
        "post_time_seconds": 0.000957,
    }


def test_compressed_consumer_requires_remote_state_and_no_dense_reference(tmp_path):
    shadow = tmp_path / "consumer" / "shadow" / "block_0_generation_1"
    shadow.mkdir(parents=True)
    record = {"latent_backing_bound": True, "reference_storage_not_freed": False,
              "attention_uses_compressed_reconstruction": True,
              "layer": {"layer_idx": 3, "remote_state_imported": True,
                        "prefill_count": 0, "dense_reference_bytes": 0}}
    (shadow / "layer_3.json").write_text(json.dumps(record))
    result = compressed_consumer_audit(tmp_path, [3])
    assert result["status"] == "compressed_consumer_pass"
    record["layer"]["prefill_count"] = 1
    (shadow / "layer_3.json").write_text(json.dumps(record))
    assert compressed_consumer_audit(tmp_path, [3])["status"] == "compressed_consumer_failed"


def test_physical_cache_summary_uses_committed_pool_bytes(tmp_path):
    path = tmp_path / "physical.jsonl"
    path.write_text("\n".join(json.dumps({"pool_id": 7, "physical_bytes": size,
        "num_committed_blocks": blocks}) for size, blocks in [(100, 1), (300, 3)]))
    result = physical_cache_summary(path)
    assert result["physical_bytes_max_sum"] == 300
    assert result["pools"]["7"]["committed_blocks_max"] == 3


def test_cache_config_summary_reads_actual_pool_labels():
    metrics = 'vllm:cache_config_info{kv_cache_memory_bytes="234881024",cache_dtype="auto",enable_prefix_caching="False",block_size="320"} 1.0\n'
    result = cache_config_summary(metrics)
    assert result["kv_cache_memory_bytes"] == "234881024"
    assert result["enable_prefix_caching"] == "False"
    assert result["block_size"] == "320"
