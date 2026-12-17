import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.rev7_audit_dense_kv_capacity import audit_capacity


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def _arm(root: Path, budget: int, phase: str, arm: str, protocol: dict, feasible: bool) -> dict:
    directory = root / f"budget_{budget:03d}" / phase / arm
    directory.mkdir(parents=True)
    status = {"full": "production_server_smoke_pass", "retained": "submerge_multi_independent_smoke_pass",
              "pool": "submerge_latent_pool_smoke_pass", "release": "submerge_latent_pool_smoke_pass"}[arm]
    row = {"status": status if feasible else "fixed_budget_capacity_infeasible", "arm": arm, "phase": phase,
           "model": protocol["model"], "kv_cache_memory_bytes": budget * 2**20,
           "enable_extensible_kv_cache": False, "block_size": 64, "max_tokens": 8, "max_model_len": 4096,
           "prompt_token_counts": [2048, 2048], "required_blocks": 66, "generation_attempted": feasible,
           "latent_pool_enabled": arm in {"pool", "release"}, "dense_reference_released": arm == "release",
           "reference_storage_not_freed": arm != "release", "task_quality_evaluated": False,
           "production_performance_claim_allowed": False, "gpu_memory_used_mib_max": 4000,
           "gpu_memory_after_mib": 3000}
    if not feasible:
        (directory / "engine.log").write_text(
            "To serve at least one request with the model's max seq len; "
            "larger than the available KV cache memory")
        row["capacity_audit"] = None
        row["capacity_infeasibility_reason"] = "engine initialization exceeds the manual fixed KV budget"
        _write(directory / "summary.json", row)
        return row
    (directory / "engine.log").write_text("completed\n")
    (directory / "armed.flag").touch()
    (directory / "gdn_metadata.jsonl").write_text(json.dumps({
        "event": "prefill_barrier", "running": 0, "waiting": 2,
        "armed_file": str((directory / "armed.flag").resolve()),
        "running_request_ids": [], "waiting_request_ids": ["0", "1"]}) + "\n" + json.dumps({
        "event": "prepare_inputs", "request_ids": ["a", "b"],
        "query_start_loc": [0, 2048, 4096], "num_tokens": 4096}) + "\n")
    for layer in range(2):
        block_count = 67
        with (directory / "cache_views.jsonl").open("a") as handle:
            handle.write(json.dumps({"layer_idx": layer, "raw": {
                "shape": [block_count, 2, 64, 224], "stride": [28672, 224, 448, 1], "dtype": "torch.bfloat16",
                "bytes": block_count * 57344, "block_stride_bytes": 57344,
                "untyped_storage_bytes": 2 * block_count * 57344, "untyped_storage_data_ptr": 1234}}) + "\n")
    records = []
    for index, content_hash in enumerate(("a", "b")):
        for layer_idx in range(2):
            layer = {"layer_idx": layer_idx, "content_hash": content_hash, "registered": True,
                     "role": "independent_svd", "merge": None, "cohort_id": "cohort_demo",
                     "master_request_id": "master", "rank_k": 96, "rank_v": 128,
                     "compressed_bytes": 1000 + layer_idx, "dense_reference_bytes": 0 if arm == "release" else 2000,
                     "decode_steps": 7, "prefill_index": index + 1, "prefill_count": 2}
            records.append({"status": "shadow_capture_recorded", "request": {"registered": True},
                            "multi_request_independent": True, "active_merge_enabled": False,
                            "production_compression_enabled": arm != "full",
                            "latent_backing_bound": arm in {"pool", "release"},
                            "reference_storage_not_freed": arm != "release", "layer": layer})
            _write(directory / "shadow" / f"block_{index}" / f"layer_{layer_idx}.json", records[-1])
    row.update({"n_request_states": 2, "n_full_attention_layers": 2, "expected_prefill_count": 2,
                "expected_warmup_states": 0, "n_merged_layers": 0, "generated_token_counts": [8, 8],
                "generated_token_ids": [[1] * 8, [2] * 8], "output_texts": ["first", "second"],
                "state_records": records, "registry_manifest": {"requests": 2}})
    from scripts.rev7_vllm_dense_kv_capacity import _pool_metrics
    row["capacity_audit"] = _pool_metrics(directory, 2, 64)
    _write(directory / "summary.json", row)
    return row


def _fixture(root: Path) -> None:
    protocol = {"model": "synthetic-dense", "budgets_mib": [112, 128], "block_size": 64,
                "max_tokens": 8, "max_model_len": 4096, "rK": 96, "rV": 128,
                "capacity_input_tokens": 2048, "matched_input_tokens": 2048}
    _write(root / "protocol.json", protocol)
    cases, budget_results = [], []
    for budget in (112, 128):
        _write(root / f"budget_{budget:03d}" / "protocol.json", dict(protocol, budget_mib=budget))
        for phase in ("capacity", "matched"):
            arms = {arm: _arm(root, budget, phase, arm, protocol,
                              budget == 128 or (budget == 112 and phase == "matched"
                                                and arm in {"pool", "release"}))
                    for arm in ("full", "retained", "pool", "release")}
            comparisons = {}
            for before, after in (("retained", "release"), ("pool", "release")):
                if arms[before]["generation_attempted"] and arms[after]["generation_attempted"]:
                    comparison = {"status": "latent_pool_output_consistency_pass", "exact_match_rate": 1.0,
                                  "same_logical_bytes": True, "same_prefill_schedule": True,
                                  "max_physical_bytes": {"before": 2 * 67 * 57344, "after": 2 * 67 * 57344},
                                  "dense_reference_bytes": {"before": 8000, "after": 0}}
                else:
                    comparison = {"status": "not_evaluated_incomplete_arm",
                                  "reason": "the non-pooled baseline cannot fit this fixed budget; no outputs were generated"}
                comparisons[f"{before}_vs_{after}"] = comparison
                _write(root / f"budget_{budget:03d}" / phase / f"comparison_{before}_vs_{after}.json", comparison)
            cases.append({"budget_mib": budget, "phase": phase, "input_tokens": 2048,
                          "arms": arms, "comparisons": comparisons})
        budget_results.append({"budget_mib": budget, "pool_only_capacity_feasibility_observed": False,
                               "matched_pool_only_capacity_feasibility_observed": budget == 112,
                               "all_output_and_backing_comparisons_pass": budget in {112, 128},
                               "evaluated_comparison_count": 1 if budget == 112 else 4 if budget == 128 else 0,
                               "all_required_statuses_completed": True})
    _write(root / "summary.json", {"status": "dense_kv_capacity_sweep_complete", "protocol": protocol,
                                   "protocol_sha256": hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest(),
                                   "all_required_statuses_completed": True, "cases": cases,
                                   "all_output_and_backing_comparisons_pass": True,
                                   "budget_results": budget_results})


def test_capacity_audit_recomputes_states_backing_and_comparisons(tmp_path):
    _fixture(tmp_path)
    result = audit_capacity(tmp_path, expected_layers=2)
    assert result["status"] == "dense_kv_capacity_sweep_audit_pass"
    assert len(result["budgets"]) == 2
    assert result["budgets"][0]["evaluated_comparison_count"] == 1
    assert result["budgets"][0]["all_output_and_backing_comparisons_pass"] is True
    assert result["budgets"][1]["evaluated_comparison_count"] == 4
    assert result["budgets"][1]["phases"]["matched"]["comparisons"]["pool_vs_release"][
        "same_per_request_layer_compressed_bytes"] is True
    assert "budget_112/capacity/full/engine.log" in result["source_sha256"]


def test_capacity_audit_rejects_changed_per_layer_bytes(tmp_path):
    _fixture(tmp_path)
    summary_path = tmp_path / "summary.json"
    summary = json.loads(summary_path.read_text())
    changed = copy.deepcopy(summary)
    changed["cases"][2]["arms"]["pool"]["state_records"][0]["layer"]["compressed_bytes"] += 1
    _write(summary_path, changed)
    with pytest.raises(ValueError, match="comparison status mismatch"):
        audit_capacity(tmp_path, expected_layers=2)


def test_capacity_audit_rejects_missing_barrier_trace(tmp_path):
    _fixture(tmp_path)
    path = tmp_path / "budget_128/matched/full/gdn_metadata.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows
                            if row["event"] != "prefill_barrier"))
    with pytest.raises(ValueError, match="barrier trace"):
        audit_capacity(tmp_path, expected_layers=2)


def test_legacy_reference_reports_output_delta_without_masking(tmp_path):
    _fixture(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    case = next(case for case in summary["cases"]
                if case["budget_mib"] == 128 and case["phase"] == "matched")
    case["arms"]["pool"]["generated_token_ids"][0][0] += 1
    reference = tmp_path / "legacy"
    _write(reference / "summary.json", {
        "status": "dense_kv_capacity_probe_complete", "cases": [case],
        "protocol": dict(summary["protocol"], budget_mib=128)})
    result = audit_capacity(tmp_path, expected_layers=2, reference=reference)
    reproduction = result["reference_reproduction"]
    assert reproduction["all_status_and_backing_checks_pass"] is True
    assert reproduction["all_output_checks_pass"] is False
    assert reproduction["checks"]["matched/pool"]["same_outputs"] is False


def test_capacity_audit_rejects_incomplete_sweep(tmp_path):
    _fixture(tmp_path)
    path = tmp_path / "summary.json"
    summary = json.loads(path.read_text())
    summary["status"] = "dense_kv_capacity_sweep_incomplete"
    _write(path, summary)
    with pytest.raises(ValueError, match="not completed"):
        audit_capacity(tmp_path, expected_layers=2)
