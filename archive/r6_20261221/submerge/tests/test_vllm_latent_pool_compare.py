import json
import torch

from scripts.rev7_debug_pool_compare import compare_dirs
from scripts.rev7_vllm_offline_pool_compare import compare_offline
from scripts.rev7_vllm_latent_pool_compare import cache_view_metrics, compare
from scripts.rev7_vllm_release_memory_analysis import (analyze_offline_three_arm,
                                                       analyze_release_memory)


def _write_arm(root, pooled, text="same output", release=False):
    root.mkdir(exist_ok=True)
    (root / "summary.json").write_text(json.dumps({
        "status": "production_server_smoke_pass", "latent_pool_enabled": pooled,
        "reference_storage_not_freed": not release,
        "submerge_shadow_records": [{"latent_backing_bound": pooled,
                                     "layer": {"compressed_bytes": 100,
                                               "dense_reference_bytes": 200}}],
    }))
    (root / "records.jsonl").write_text(json.dumps({
        "request_id": "r0", "prompt_tokens": 3, "completion_tokens": 2, "text": text}) + "\n")
    (root / "server.log").write_text(
        "Setting attention block size to 320 tokens\n"
        "kv lcm block sizes 3840\n"
        "403 KV cache blocks (3.94 GiB) fit\n"
        "GPU KV cache size: 51,584 tokens, Maximum concurrency for 768 tokens per request: 67.17x\n")


def test_latent_pool_compare_checks_outputs_binding_and_cache_metrics(tmp_path):
    retained = tmp_path / "retained"
    pooled = tmp_path / "pooled"
    _write_arm(retained, False)
    _write_arm(pooled, True)
    result = compare(retained, pooled)
    assert result["status"] == "latent_pool_output_consistency_pass"
    assert result["exact_match_rate"] == 1.0
    assert result["same_logical_bytes"] is True
    assert result["cache_metrics"]["pooled"]["gpu_kv_cache_tokens"] == 51584
    assert result["cache_metrics"]["pooled"]["reported_max_concurrency"] == 67.17
    assert result["physical_memory_saving_claimed"] is False
    (pooled / "cache_views.jsonl").write_text("\n".join(json.dumps({
        "layer_idx": 3, "raw": {"shape": [2, 2, 3, 4], "stride": [100, 50, 10, 1],
                                "dtype": "torch.bfloat16", "bytes": bytes_value}})
        for bytes_value in (100, 200)) + "\n")
    views = cache_view_metrics(pooled)
    assert views["n_layers"] == 1
    assert views["n_binding_events"] == 2
    assert views["raw_bytes_per_layer_sum"] == 200
    assert views["raw_strided_span_bytes_per_layer_sum"] == 348
    _write_arm(pooled, True, text="different")
    (pooled / "records.jsonl").write_text(json.dumps({
        "request_id": "r0", "prompt_tokens": 3, "completion_tokens": 2,
        "text": "different"}) + "\n")
    assert compare(retained, pooled)["status"] == "latent_pool_output_consistency_failed"


def test_debug_tensor_capture_alignment_ignores_observation_count(tmp_path):
    retained = tmp_path / "retained"
    pooled = tmp_path / "pooled"
    retained.mkdir()
    pooled.mkdir()
    state = {name: torch.ones(1) for name in ("reference_k", "reference_v", "key_basis",
                                               "value_basis", "latent_k", "latent_v")}
    torch.save(state, retained / "layer_3_block_2_generation_1_step_0_observed_prefill_3.pt")
    torch.save(state, pooled / "layer_3_block_2_generation_1_step_0_observed_prefill_2.pt")
    result = compare_dirs(retained, pooled)
    assert result["status"] == "pool_tensor_consistency_pass"
    assert result["records"][0]["pooled_file"].endswith("observed_prefill_2.pt")
    pooled_state = dict(state, reference_k=None, reference_v=None)
    torch.save(pooled_state, pooled / "layer_3_block_2_generation_1_step_0_observed_prefill_2.pt")
    assert compare_dirs(retained, pooled)["status"] == "pool_tensor_difference_detected"
    released = compare_dirs(retained, pooled, allow_released_reference=True)
    assert released["status"] == "pool_tensor_consistency_pass"
    assert released["records"][0]["reference_k"]["comparison_excluded"] is True


def test_offline_pool_comparison_requires_identical_token_outputs(tmp_path):
    for name, pooled, token in (("retained", False, 7), ("pooled", True, 7)):
        directory = tmp_path / name
        directory.mkdir()
        schedule = {"event": "prepare_inputs", "request_ids": ["0"],
                    "num_tokens": 206, "query_start_loc": [0, 206]}
        (directory / "gdn_metadata.jsonl").write_text(json.dumps(schedule) + "\n")
        (directory / "summary.json").write_text(json.dumps({
            "status": "submerge_latent_pool_smoke_pass" if pooled
                      else "submerge_multi_independent_smoke_pass",
            "latent_pool_enabled": pooled, "dense_reference_released": False,
            "registry_manifest": [{"content_hash": "same"}],
            "generated_token_ids": [[token, 8], [9, 10]],
            "generated_token_counts": [2, 2], "output_texts": ["a", "b"],
            "state_records": [{"layer": {"compressed_bytes": 100, "dense_reference_bytes": 200}}],
        }))
    result = compare_offline(tmp_path / "retained", tmp_path / "pooled")
    assert result["status"] == "offline_latent_pool_output_consistency_pass"
    assert result["exact_match_rate"] == 1.0
    (tmp_path / "pooled" / "gdn_metadata.jsonl").write_text(json.dumps({
        "event": "prepare_inputs", "request_ids": ["0", "1"],
        "num_tokens": 412, "query_start_loc": [0, 206, 412]}) + "\n")
    assert compare_offline(tmp_path / "retained", tmp_path / "pooled")["status"] \
        == "offline_latent_pool_schedule_mismatch"
    (tmp_path / "pooled" / "gdn_metadata.jsonl").write_text(json.dumps(schedule) + "\n")
    summary = json.loads((tmp_path / "pooled" / "summary.json").read_text())
    summary["generated_token_ids"][0][0] = 6
    (tmp_path / "pooled" / "summary.json").write_text(json.dumps(summary))
    assert compare_offline(tmp_path / "retained", tmp_path / "pooled")["status"].endswith("failed")


def test_offline_three_arm_memory_analysis_separates_pool_and_release():
    pool = {"status": "offline_latent_pool_output_consistency_pass",
            "same_logical_bytes": True, "same_prefill_schedule": True,
            "dense_reference_released": False, "source_sha256": {"retained": "same"},
            "memory_observation": {
                "retained": {"max_allocated_bytes": 500, "max_reserved_bytes": 700,
                             "dense_reference_bytes": 100},
                "pooled": {"max_allocated_bytes": 450, "max_reserved_bytes": 650,
                           "dense_reference_bytes": 100}}}
    release = {"status": "offline_latent_pool_output_consistency_pass",
               "same_logical_bytes": True, "same_prefill_schedule": True,
               "dense_reference_released": True, "source_sha256": {"retained": "same"},
               "exact_match_rate": 1.0,
               "memory_observation": {
                   "pooled": {"max_allocated_bytes": 350, "max_reserved_bytes": 500,
                              "dense_reference_bytes": 0}}}
    result = analyze_offline_three_arm(pool, release)
    assert result["release_vs_pool"]["dense_reference_bytes"] == 100
    assert result["pool_vs_retained"]["max_allocated_bytes"] == 50
    assert result["release_vs_retained"]["max_reserved_bytes"] == 200
    assert result["physical_memory_saving_claimed"] is False


def test_release_memory_analysis_keeps_observation_and_claim_separate():
    metrics = {"gpu_kv_cache_tokens": 51584, "kv_cache_gib": 3.94, "attention_block_size": 320}
    result = analyze_release_memory({
        "status": "latent_pool_output_consistency_pass",
        "same_logical_bytes": True,
        "exact_match_rate": 1.0,
        "cache_metrics": {"retained": metrics, "pooled": metrics},
        "cache_views": {"pooled": {"n_layers": 8, "n_binding_events": 16}},
        "raw_view_bytes_pooled_over_retained": 0.4375,
        "raw_strided_span_bytes_pooled_over_retained": 0.9986,
        "memory_observation": {
            "retained": {"max_allocated_bytes": 200, "max_reserved_bytes": 300,
                         "dense_reference_bytes": 100},
            "pooled": {"max_allocated_bytes": 150, "max_reserved_bytes": 200,
                       "dense_reference_bytes": 0},
        },
    })
    assert result["allocated_bytes_reduction_observed"] == 50
    assert result["reserved_bytes_reduction_observed"] == 100
    assert result["dense_reference_bytes_released"] == 100
    assert result["observed_process_memory_reduction"] is True
    assert result["native_pool_capacity_unchanged"] is True
    assert result["whole_card_memory_saving_claimed"] is False
    assert result["stable_capacity_improvement_claimed"] is False
