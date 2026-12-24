import hashlib
import json

import pytest

from scripts.rev7_vllm_serving_compare import compare_serving, _validate_slo_configuration
from scripts.rev7_vllm_slo_aggregate import aggregate_slo


def _summary(wall_ms, tpot, ttft, throughput, peak):
    return {"status": "production_server_smoke_pass", "model": "model",
            "max_model_len": 768,
            "n_requests": 1, "concurrency": 2, "max_tokens": 2, "prompt_mode": "shared",
            "ignore_eos": True, "enable_prefix_caching": False,
            "enable_chunked_prefill": False, "repetitions": 1,
            "warmup_requests": 1, "disable_thinking": True,
            "default_chat_template_kwargs": {"enable_thinking": False},
            "n_ok": 1, "n_failed": 0, "wall_ms": wall_ms,
            "completion_rate": 1.0, "oom_count": 0, "warmup_failed": 0,
            "throughput_completion_tokens_per_s": throughput,
            "ttft_ms": {"p50": ttft, "p95": ttft},
            "tpot_ms": {"p50": tpot, "p95": tpot},
            "e2e_ms": {"p50": wall_ms, "p95": wall_ms},
            "gpu_memory_used_mib_max": peak, "completion_tokens": 2}


def _arms():
    arms = {
        "native": _summary(1000, 5, 10, 2, 100),
        "independent_svd": _summary(2000, 10, 20, 1, 110),
        "cohort": _summary(3000, 15, 30, 2 / 3, 120),
    }
    records = {
        "native": [{"request_id": "r0", "status": "ok", "prompt_tokens": 3,
                    "completion_tokens": 2, "text": "a b", "tpot_ms": 5, "ttft_ms": 10}],
        "independent_svd": [{"request_id": "r0", "status": "ok", "prompt_tokens": 3,
                             "completion_tokens": 2, "text": "a b", "tpot_ms": 10, "ttft_ms": 20}],
        "cohort": [{"request_id": "r0", "status": "ok", "prompt_tokens": 3,
                    "completion_tokens": 2, "text": "a c", "tpot_ms": 15, "ttft_ms": 30}],
    }
    for name, role in (("independent_svd", "independent_svd"), ("cohort", "cohort_member")):
        arms[name]["submerge_shadow_records"] = [{"layer": {
            "content_hash": "member", "layer_idx": 3, "role": role,
            "compressed_bytes": 200 if name == "independent_svd" else 100,
        }}]
    return arms, records


def test_compare_serving_computes_metrics_storage_and_outputs():
    arms, records = _arms()
    result = compare_serving(arms, records)
    assert result["ratios"]["cohort_over_native_throughput"] == pytest.approx(1 / 3)
    assert result["storage_comparison"]["logical_cohort_over_independent"] == 0.5
    assert result["output_comparison"]["cohort_vs_independent"]["token_f1_mean"] == 0.0
    assert result["gpu_memory_peak_delta_mib"]["cohort_minus_independent"] == 10
    assert result["slo_goodput_evaluated"] is False


def test_storage_comparison_uses_actual_components_and_release_state():
    arms, records = _arms()
    names = ("shared_basis_amortized", "master_cache", "deltaC_factors", "residual_delta",
             "residual_index", "value_latent", "private_value_basis")
    for name in ("independent_svd", "cohort"):
        layer = arms[name]["submerge_shadow_records"][0]["layer"]
        total = layer["compressed_bytes"]
        layer["bytes_breakdown"] = {field: 0 for field in names}
        layer["bytes_breakdown"]["value_latent"] = total
        layer["dense_reference_bytes"] = 200 if name == "independent_svd" else 0
    arms["cohort"]["reference_storage_not_freed"] = False
    result = compare_serving(arms, records)
    storage = result["storage_comparison"]
    assert storage["bytes_breakdown"]["value_latent"] == 100
    assert storage["cohort_dense_reference_bytes"] == 0
    assert storage["dense_reference_retained"] is False
    assert result["dense_reference_retained"] is False


def test_slo_goodput_is_limited_by_latency_and_quality():
    arms, records = _arms()
    protocol = {"pre_registered": True, "test_tuning_allowed": False,
                "completion_rate_min": 1.0, "oom_count_max": 0,
                "latency": {"tpot_ms_max": 10, "ttft_ms_max": 20},
                "quality": {"min_token_f1_vs_independent": 0.9}}
    result = compare_serving(arms, records, protocol)
    assert result["slo_goodput_evaluated"] is True
    assert result["slo"]["arms"]["native"]["slo_goodput_requests_per_s"] == 1.0
    assert result["slo"]["arms"]["independent_svd"]["slo_goodput_requests_per_s"] == 0.5
    assert result["slo"]["arms"]["cohort"]["slo_goodput_requests_per_s"] == 0.0
    arms, records = _arms()
    arms["cohort"]["oom_count"] = 1
    result = compare_serving(arms, records, protocol)
    assert result["slo"]["arms"]["cohort"]["completion_ok"] is False
    assert result["slo"]["arms"]["cohort"]["slo_goodput_requests_per_s"] == 0.0
    arms, records = _arms()
    protocol["cohort"] = {"tau": 0.90, "eta": 0.15, "basis_transition": True}
    arms["cohort"]["submerge_shadow_records"][0]["layer"]["merge"] = {
        "merged": True, "tau": 0.99, "eta": 0.15, "basis_transition": True}
    with pytest.raises(ValueError, match="cohort configuration mismatch"):
        compare_serving(arms, records, protocol)


def test_slo_configuration_checks_complete_metadata_and_fallbacks():
    arms, _ = _arms()
    fields = ("model", "prompt_mode", "concurrency", "warmup_requests", "max_tokens",
              "ignore_eos", "max_model_len", "enable_prefix_caching", "enable_chunked_prefill",
              "disable_thinking", "default_chat_template_kwargs")
    protocol = {
        "workload": {field: arms["native"][field] for field in fields},
        "expected_request_states_per_submerge_arm": 3,
        "expected_prefill_count_per_layer": 3,
        "cohort": {"tau": 0.90, "eta": 0.15, "basis_transition": True},
    }
    protocol["workload"].update({"n_requests_per_arm_round": 1,
                                 "repetitions_per_arm_round": 1})
    for name in ("independent_svd", "cohort"):
        arms[name]["submerge_multi_audit"] = {
            "expected_states": 3, "expected_prefill_count": 3, "expected_warmup_states": 1}
    arms["cohort"]["submerge_shadow_records"][0]["layer"]["merge"] = {
        "merged": False, "reason": "below_tau", "tau": 0.90}
    _validate_slo_configuration(arms, protocol)
    del arms["native"]["max_model_len"]
    with pytest.raises(ValueError, match="max_model_len"):
        _validate_slo_configuration(arms, protocol)


def test_compare_serving_rejects_protocol_mismatch():
    arms, records = _arms()
    arms["independent_svd"]["max_tokens"] = 3
    with pytest.raises(ValueError, match="protocol mismatch"):
        compare_serving(arms, records)


def test_slo_aggregate_preserves_all_interleaved_rounds(tmp_path):
    arms, records = _arms()
    protocol = {
        "pre_registered": True, "test_tuning_allowed": False,
        "completion_rate_min": 1.0, "oom_count_max": 0,
        "latency": {"tpot_ms_max": 25, "ttft_ms_max": 250},
        "quality": {"min_token_f1_vs_independent": 0.9},
        "scope": "synthetic aggregator test; not production evidence",
        "workload": {"registry_sha256": "registry", "expected_prompt_token_counts": [3]},
        "rounds": [
            {"round": 0, "order": ["native", "independent_svd", "cohort"]},
            {"round": 1, "order": ["independent_svd", "cohort", "native"]},
            {"round": 2, "order": ["cohort", "native", "independent_svd"]},
        ],
    }
    protocol_path = tmp_path / "slo_protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    (tmp_path / "protocol.json").write_text(json.dumps({
        "registry_sha256": "registry", "expected_prompt_token_counts": [3]}))
    for specification in protocol["rounds"]:
        round_dir = tmp_path / f"round_{specification['round']}"
        round_dir.mkdir()
        (round_dir / "execution_order.json").write_text(json.dumps(specification))
        comparison = compare_serving(arms, records, protocol)
        comparison["slo_protocol_sha256"] = protocol_sha
        (round_dir / "comparison.json").write_text(json.dumps(comparison))
    result = aggregate_slo(tmp_path)
    assert result["execution_order_verified"] == [0, 1, 2]
    assert result["n_rounds"] == 3
    assert result["arms"]["native"]["median_round_slo_goodput_requests_per_s"] == 1.0
    assert result["arms"]["independent_svd"]["n_requests"] == 3
    assert result["arms"]["cohort"]["n_slo_pass"] == 0
    assert result["arms"]["cohort"]["pooled_slo_goodput_requests_per_s"] == 0.0
    assert result["task_quality_evaluated"] is False
    assert result["production_slo_guarantee_claimed"] is False
    with pytest.raises(ValueError, match="execution order"):
        (tmp_path / "round_1" / "execution_order.json").write_text(json.dumps(protocol["rounds"][0]))
        aggregate_slo(tmp_path)
