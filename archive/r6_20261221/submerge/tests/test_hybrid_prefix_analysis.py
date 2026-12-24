import json

import pytest

from scripts.rev7_hybrid_prefix_analyze import compare


def _summary(prefix, hybrid=False):
    return {"status": "production_server_smoke_pass", "model": "model", "n_requests": 3,
            "warmup_requests": 1, "max_tokens": 4, "ignore_eos": True,
            "enable_chunked_prefill": False, "disable_thinking": True, "concurrency": 2,
            "enable_prefix_caching": prefix, "submerge_prefix_first": hybrid,
            "wall_ms": 100.0, "throughput_requests_per_s": 3.0,
            "throughput_completion_tokens_per_s": 12.0,
            "ttft_ms": {"p50": 10.0}, "tpot_ms": {"p50": 2.0, "p95": 3.0},
            "gpu_memory_used_mib_max": 1000}


def _write_arm(root, name, records, summary):
    (root / name).mkdir()
    (root / name / "summary.json").write_text(json.dumps(summary))
    (root / name / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))


def test_hybrid_comparison_separates_native_prefix_and_fuzzy_ledgers(tmp_path):
    workload = [
        {"request_id": "prefix_a", "cohort_id": "p", "expected_path": "prefix_only",
         "phase": "warmup", "prompt_token_ids": [1, 2, 3, 4, 5], "prompt_tokens": 5},
        {"request_id": "prefix_b", "cohort_id": "p", "expected_path": "prefix_only",
         "phase": "measurement", "prompt_token_ids": [1, 2, 3, 4, 9], "prompt_tokens": 5},
        {"request_id": "fuzzy_a", "cohort_id": "f", "expected_path": "submerge",
         "phase": "measurement", "prompt_token_ids": [20, 21], "prompt_tokens": 2},
        {"request_id": "fuzzy_b", "cohort_id": "f", "expected_path": "submerge",
         "phase": "measurement", "prompt_token_ids": [30, 31], "prompt_tokens": 2},
    ]
    (tmp_path / "workload.jsonl").write_text("".join(json.dumps(row) + "\n" for row in workload))
    (tmp_path / "dataset").mkdir()
    fuzzy = [{"request_id": request_id, "gold_answers": ["answer"],
              "construction": {"question_type": "fact", "numeric_tolerance": 0.0}}
             for request_id in ("fuzzy_a", "fuzzy_b")]
    (tmp_path / "dataset/requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fuzzy))
    shadow = [{"layer": {"compressed_bytes": 60, "dense_reference_bytes": 100,
                         "role": "cohort_member", "cohort_id": "f", "tokens": 128,
                         "rank_k": 96, "rank_v": 128}},
              {"layer": {"compressed_bytes": 60, "dense_reference_bytes": 100,
                         "role": "cohort_member", "cohort_id": "f", "tokens": 128,
                         "rank_k": 96, "rank_v": 128}}]
    for arm in ("prefix_only", "submerge_only", "hybrid"):
        summary = _summary(prefix=arm != "submerge_only", hybrid=arm == "hybrid")
        records = [{"workload": {"request_id": "prefix_b"},
                    "text": "prefix" if arm != "submerge_only" else "compressed",
                    "output_token_ids": [1, 2, 3, 4]}]
        for request_id in ("fuzzy_a", "fuzzy_b"):
            records.append({"workload": {"request_id": request_id}, "text": "answer",
                            "output_token_ids": [5, 6, 7, 8]})
        if arm == "prefix_only":
            summary.update({"prefix_audit_only": True,
                            "native_prefix": {"reused_prefix_tokens": 4}})
        if arm != "prefix_only":
            summary["submerge_shadow_records"] = shadow
        if arm == "hybrid":
            summary.update({"hybrid_execution_validated": True,
                            "native_prefix": {"reused_prefix_tokens": 4},
                            "reference_storage_not_freed": True, "submerge_multi_audit": {}})
        _write_arm(tmp_path, arm, records, summary)
    result = compare(tmp_path, tmp_path / "comparison.json", "prefix_only", "submerge_only", "hybrid")
    assert result["path_output_gate_pass"] is True
    native = 12 * 32768
    assert result["native_prefix_ledger"]["logical_bytes_after_observed_prefix_reuse"] == native
    assert result["mixed_logical_bytes"]["hybrid_saving_vs_prefix_only"] == pytest.approx(
        (22 * 32768 - (native + 120)) / (22 * 32768))
    assert result["quality_reference_answer_scorer"]["hybrid"]["qa_f1"] == 1.0
    assert result["physical_memory_saving_claimed"] is False
