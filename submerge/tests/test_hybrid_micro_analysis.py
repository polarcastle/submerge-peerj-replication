import json

from scripts.rev7_hybrid_micro_analyze import compare_micro


def _summary(prefix, hybrid=False):
    return {"status": "production_server_smoke_pass", "model": "model", "n_requests": 3,
            "warmup_requests": 1, "max_tokens": 4, "ignore_eos": True,
            "enable_chunked_prefill": False, "disable_thinking": True, "concurrency": 2,
            "enable_prefix_caching": prefix, "submerge_prefix_first": hybrid,
            "wall_ms": 100.0, "throughput_requests_per_s": 3.0,
            "throughput_completion_tokens_per_s": 12.0,
            "ttft_ms": {"p50": 10.0}, "tpot_ms": {"p50": 2.0, "p95": 3.0},
            "gpu_memory_used_mib_max": 1000, "rounds": [{"native_prefix_resets": []}]}


def test_micro_aggregation_sums_ledgers_and_uses_all_raw_latency_records(tmp_path):
    for index in range(6):
        root = tmp_path / f"micro_{index:02d}"
        workload = [{"request_id": f"p{index}a", "cohort_id": f"p{index}",
                     "expected_path": "prefix_only", "phase": "warmup",
                     "prompt_token_ids": [1, 2, 3, 4, 5], "prompt_tokens": 5},
                    {"request_id": f"p{index}b", "cohort_id": f"p{index}",
                     "expected_path": "prefix_only", "phase": "measurement",
                     "prompt_token_ids": [1, 2, 3, 4, 9], "prompt_tokens": 5},
                    {"request_id": f"f{index}a", "cohort_id": f"f{index}",
                     "expected_path": "submerge", "phase": "measurement",
                     "prompt_token_ids": [20, 21], "prompt_tokens": 2},
                    {"request_id": f"f{index}b", "cohort_id": f"f{index}",
                     "expected_path": "submerge", "phase": "measurement",
                     "prompt_token_ids": [30, 31], "prompt_tokens": 2}]
        (root / "dataset").mkdir(parents=True)
        (root / "workload.jsonl").write_text("".join(json.dumps(row) + "\n" for row in workload))
        fuzzy = [{"request_id": row["request_id"], "gold_answers": ["answer"],
                  "construction": {"question_type": "fact", "numeric_tolerance": 0.0}}
                 for row in workload if row["expected_path"] == "submerge"]
        (root / "dataset/requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fuzzy))
        (root / "manifest.json").write_text(json.dumps(
            {"documents": [f"doc{2 * index}", f"doc{2 * index + 1}"], "plan_sha256": str(index)}))
        for arm in ("prefix_only", "submerge_only", "hybrid"):
            summary = _summary(prefix=arm != "submerge_only", hybrid=arm == "hybrid")
            records = [{"workload": {"request_id": f"p{index}b"}, "text": "prefix",
                        "output_token_ids": [1, 2, 3, 4], "ttft_ms": 10.0, "tpot_ms": 2.0,
                        "completion_tokens": 4}]
            for row in fuzzy:
                records.append({"workload": {"request_id": row["request_id"]}, "text": "answer",
                                "output_token_ids": [5, 6, 7, 8],
                                "ttft_ms": 10.0, "tpot_ms": 2.0, "completion_tokens": 4})
            if arm == "prefix_only":
                summary.update({"prefix_audit_only": True,
                                "native_prefix": {"reused_prefix_tokens": 4}})
            else:
                summary["submerge_shadow_records"] = [
                    {"layer": {"compressed_bytes": 60, "dense_reference_bytes": 100,
                               "role": "cohort_member", "cohort_id": f"f{index}", "tokens": 128,
                               "rank_k": 96, "rank_v": 128}} for _ in range(2)]
            if arm != "submerge_only":
                summary["native_prefix"] = {"reused_prefix_tokens": 4,
                    "n_native_events": 1, "n_prefill_events": 0,
                    "n_cache_hit_events": 1, "native_prefix_path_validated": True,
                    "full_attention_layers": [3, 7]}
            if arm == "hybrid":
                summary.update({"hybrid_execution_validated": True,
                                "reference_storage_not_freed": True,
                                "submerge_multi_audit": {"n_request_states": 2,
                                                         "merged_layer_ids": [3, 7]}})
            path = root / arm
            path.mkdir()
            (path / "summary.json").write_text(json.dumps(summary))
            (path / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    result = compare_micro(tmp_path, tmp_path / "comparison.json")
    assert result["n_measurement_requests"] == 18
    assert result["native_prefix"]["reused_prefix_tokens"] == 24
    assert result["mixed_logical_bytes"]["prefix_only"] == 6 * 22 * 32768
    assert result["mixed_logical_bytes"]["hybrid"] == 6 * (12 * 32768 + 120)
    assert result["runtime"]["hybrid"]["ttft_ms_p50"] == 10.0
    assert result["runtime"]["hybrid"]["tpot_ms_p50"] == 2.0
    assert result["memory_warning_gate_pass"] is True
    assert result["path_output_gate_pass"] is True
