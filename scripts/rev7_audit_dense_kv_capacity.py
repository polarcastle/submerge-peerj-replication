#!/usr/bin/env python
"""Independently audit fixed-budget dense-cache sweeps without running an engine."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_vllm_dense_kv_capacity import ARMS, _pool_metrics, _required_blocks
from scripts.rev7_vllm_offline_pool_compare import _prefill_schedule


def _read(path: Path):
    return json.loads(path.read_text())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _source_hashes(root: Path, output_name: str) -> dict[str, str]:
    paths = [path for path in root.rglob("*")
             if path.is_file() and path.suffix in {".json", ".jsonl", ".log"}
             and path.name != output_name]
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def _implementation_hashes() -> dict[str, str]:
    paths = [ROOT / "scripts/rev7_vllm_dense_kv_capacity.py",
             ROOT / "scripts/rev7_vllm_offline_pool_compare.py",
             ROOT / "scripts/rev7_audit_dense_kv_capacity.py",
             ROOT / "submerge/eval/vllm_submerge_model.py",
             ROOT / "submerge/eval/vllm_latent_cache.py"]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def _state_bytes(summary: dict, expected_layers: int) -> dict[str, int]:
    rows = summary["state_records"]
    _require(len(rows) == 2 * expected_layers, "unexpected state-record count")
    return {key: sum(row["layer"][key] for row in rows)
            for key in ("compressed_bytes", "dense_reference_bytes")}


def _audit_arm(directory: Path, summary: dict, protocol: dict, budget: int,
               phase: str, expected_layers: int) -> dict:
    arm, status = summary["arm"], summary["status"]
    _require(arm in ARMS and summary["phase"] == phase, "arm or phase mismatch")
    _require(summary["model"] == protocol["model"], "model mismatch")
    _require(summary["kv_cache_memory_bytes"] == budget * 2**20, "KV budget mismatch")
    _require(summary["enable_extensible_kv_cache"] is False
             and summary["block_size"] == protocol["block_size"], "allocation protocol mismatch")
    _require(summary["max_tokens"] == protocol["max_tokens"]
             and summary["max_model_len"] == protocol["max_model_len"], "generation protocol mismatch")
    _require(summary["latent_pool_enabled"] is (arm in {"pool", "release"})
             and summary["dense_reference_released"] is (arm == "release")
             and summary["reference_storage_not_freed"] is (arm != "release"), "arm flags mismatch")
    _require(summary["task_quality_evaluated"] is False
             and summary["production_performance_claim_allowed"] is False, "unsupported claim flag")
    required = _required_blocks([[0] * count for count in summary["prompt_token_counts"]],
                                protocol["max_tokens"], protocol["block_size"])
    _require(summary["required_blocks"] == required, "required-block mismatch")
    log = (directory / "engine.log").read_text()
    log_sha256 = hashlib.sha256(log.encode()).hexdigest()
    metadata_path = directory / "gdn_metadata.jsonl"
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines()
                if line.strip()] if metadata_path.exists() else []
    barrier_events = [row for row in metadata if row.get("event") == "prefill_barrier"]
    expected_armed = str((directory / "armed.flag").resolve())
    evidence = {"status": status, "generation_attempted": summary["generation_attempted"],
                "required_blocks": required, "engine_log_sha256": log_sha256,
                "gpu_memory_used_mib_max": summary["gpu_memory_used_mib_max"],
                "gpu_memory_after_mib": summary["gpu_memory_after_mib"]}
    if status == "fixed_budget_capacity_infeasible":
        _require(summary["generation_attempted"] is False, "infeasible arm generated outputs")
        _require(not barrier_events and not (directory / "armed.flag").exists(),
                 "ungenerated arm unexpectedly entered the synchronized scheduler")
        _require("generated_token_ids" not in summary and "state_records" not in summary,
                 "infeasible arm contains outputs or states")
        _require(not list((directory / "shadow").glob("block_*_generation_*/layer_*.json")),
                 "infeasible arm contains state files")
        audit = summary.get("capacity_audit")
        if audit is None:
            _require("To serve at least one request with the model's max seq len" in log
                     and "larger than the available KV cache memory" in log,
                     "initialization infeasibility lacks root-cause evidence")
            _require(summary.get("capacity_infeasibility_reason") is not None,
                     "missing initialization-infeasibility reason")
        else:
            _require(_pool_metrics(directory, expected_layers, protocol["block_size"]) == audit,
                     "infeasible scheduler backing audit differs from cache views")
            _require(audit["schedulable_blocks"] < required
                     and audit["schedulable_blocks"] == audit["capacity_blocks"] - 1,
                     "invalid scheduler infeasibility excluding the null block")
        evidence["capacity_audit"] = audit
        evidence["infeasibility_scope"] = ("engine_initialization" if audit is None
                                          else "scheduler_block_count")
        return evidence
    expected_status = ("production_server_smoke_pass" if arm == "full"
                       else "submerge_multi_independent_smoke_pass" if arm == "retained"
                       else "submerge_latent_pool_smoke_pass")
    _require(status == expected_status, "unexpected successful-arm status")
    _require(barrier_events and all(row.get("armed_file") == expected_armed for row in barrier_events)
             and any(row.get("running") == 0 and row.get("waiting") == 2
                     for row in barrier_events), "missing or cross-arm prefill barrier trace")
    _require(summary["generation_attempted"] is True
             and summary["generated_token_counts"] == [protocol["max_tokens"]] * 2
             and len(summary["generated_token_ids"]) == 2
             and all(len(ids) == protocol["max_tokens"] for ids in summary["generated_token_ids"])
             and len(summary["output_texts"]) == 2, "fixed-length generation incomplete")
    metrics = _pool_metrics(directory, expected_layers, protocol["block_size"])
    _require(summary["capacity_audit"] == metrics, "backing audit differs from cache views")
    _require(metrics["backing_allocation_count"] == 1
             and metrics["schedulable_blocks"] == metrics["capacity_blocks"] - 1
             and metrics["reserved_null_blocks"] == 1
             and metrics["unique_untyped_storage_bytes"] == metrics["max_physical_bytes"]
             == metrics["final_physical_bytes"] and metrics["max_committed_blocks"]
             == metrics["capacity_blocks"] and metrics["commit_record_count"] == 0,
             "unexpected direct-backing accounting")
    _require(required <= metrics["schedulable_blocks"], "successful arm exceeds usable scheduler capacity")
    _require(summary["n_request_states"] == 2
             and summary["n_full_attention_layers"] == expected_layers
             and summary["expected_prefill_count"] == 2
             and summary["expected_warmup_states"] == 0
             and summary["n_merged_layers"] == 0, "request or layer audit incomplete")
    rows = summary["state_records"]
    _require(len(rows) == 2 * expected_layers, "unexpected state-record count")
    by_request = {}
    for row in rows:
        layer = row["layer"]
        _require(row["status"] == "shadow_capture_recorded"
                 and row["request"]["registered"] and layer["registered"]
                 and row["multi_request_independent"] is True
                 and row["active_merge_enabled"] is False
                 and row["production_compression_enabled"] is (arm != "full")
                 and row["latent_backing_bound"] is (arm in {"pool", "release"})
                 and row["reference_storage_not_freed"] is (arm != "release"), "state flags mismatch")
        _require(layer["role"] == "independent_svd" and layer["merge"] is None
                 and layer["cohort_id"] == "cohort_demo" and layer["master_request_id"] == "master"
                 and layer["rank_k"] == protocol["rK"] and layer["rank_v"] == protocol["rV"]
                 and layer["compressed_bytes"] > 0, "state domain, rank or bytes mismatch")
        _require((layer["dense_reference_bytes"] == 0) is (arm == "release"),
                 "dense-reference release mismatch")
        by_request.setdefault(layer["content_hash"], []).append(layer)
    _require(len(by_request) == 2, "state request identities are not distinct")
    for content_hash, layers in by_request.items():
        _require({row["layer_idx"] for row in layers} == set(range(expected_layers)),
                 "missing full-attention layers")
        _require(len({row["decode_steps"] for row in layers}) == 1
                 and layers[0]["decode_steps"] == protocol["max_tokens"] - 1, "decode steps mismatch")
        _require(len({row["prefill_index"] for row in layers}) == 1
                 and {row["prefill_count"] for row in layers} == {2}, "prefill lifecycle mismatch")
        _require(all(row["content_hash"] == content_hash for row in layers), "state identity mismatch")
    evidence.update({"capacity_audit": metrics,
                     "generated_token_ids": summary["generated_token_ids"],
                     "output_texts": summary["output_texts"],
                     "state_count": len(rows), "state_bytes": _state_bytes(summary, expected_layers),
                     "compressed_bytes_by_request_layer": {f"{row['layer']['content_hash']}/{row['layer']['layer_idx']}":
                                                            row["layer"]["compressed_bytes"] for row in rows},
                     "registry_manifest": summary["registry_manifest"],
                     "prefill_barrier_events": barrier_events,
                     "prefill_schedule": _prefill_schedule(directory)})
    _require(evidence["prefill_schedule"] is not None, "missing prefill schedule")
    return evidence


def _audit_comparison(before: dict, after: dict, saved: dict) -> dict:
    if before["status"] == "fixed_budget_capacity_infeasible" \
            or after["status"] == "fixed_budget_capacity_infeasible":
        _require(saved["status"] == "not_evaluated_incomplete_arm"
                 and "no outputs were generated" in saved["reason"], "invalid skipped comparison")
        return {"status": saved["status"], "reason": saved["reason"]}
    _require(before["registry_manifest"] == after["registry_manifest"], "comparison registry mismatch")
    exact = before["generated_token_ids"] == after["generated_token_ids"] \
        and before["output_texts"] == after["output_texts"]
    same_bytes = before["compressed_bytes_by_request_layer"] == after["compressed_bytes_by_request_layer"]
    same_schedule = before["prefill_schedule"] == after["prefill_schedule"]
    passed = exact and same_bytes and same_schedule
    _require(saved["status"] == ("latent_pool_output_consistency_pass" if passed
                                 else "latent_pool_output_consistency_failed"),
             "saved comparison status mismatch")
    _require(saved["same_logical_bytes"] is same_bytes
             and saved["same_prefill_schedule"] is same_schedule
             and saved["exact_match_rate"] == float(exact), "comparison fields mismatch")
    before_memory, after_memory = before["capacity_audit"], after["capacity_audit"]
    _require(saved["max_physical_bytes"] == {"before": before_memory["max_physical_bytes"],
                                             "after": after_memory["max_physical_bytes"]}
             and saved["dense_reference_bytes"] == {
                 "before": before["state_bytes"]["dense_reference_bytes"],
                 "after": after["state_bytes"]["dense_reference_bytes"]}, "comparison memory fields mismatch")
    return {"status": saved["status"], "exact_token_and_text_match": exact,
            "same_per_request_layer_compressed_bytes": same_bytes, "same_prefill_schedule": same_schedule,
            "dense_reference_bytes": {"before": before["state_bytes"]["dense_reference_bytes"],
                                      "after": after["state_bytes"]["dense_reference_bytes"]}}


def audit_capacity(root: Path, expected_layers: int = 28, reference: Path | None = None) -> dict:
    root = Path(root)
    summary, protocol = _read(root / "summary.json"), _read(root / "protocol.json")
    _require(summary["status"] in {"dense_kv_capacity_probe_complete", "dense_kv_capacity_sweep_complete"},
             "capacity run has not completed its protocol")
    _require(summary["protocol"] == protocol and summary["all_required_statuses_completed"] is True,
             "summary protocol or statuses incomplete")
    _require(summary["protocol_sha256"] == hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest(),
             "protocol hash mismatch")
    _require({case["budget_mib"] for case in summary["cases"]} == set(protocol["budgets_mib"]),
             "case budgets differ from frozen protocol")
    budgets = []
    for saved_budget in summary["budget_results"]:
        budget = saved_budget["budget_mib"]
        budget_protocol = _read(root / f"budget_{budget:03d}" / "protocol.json")
        _require(budget_protocol == dict(protocol, budget_mib=budget), "per-budget protocol mismatch")
        phases = {}
        for case in summary["cases"]:
            if case["budget_mib"] != budget:
                continue
            phase = case["phase"]
            arms = {arm: _audit_arm(root / f"budget_{budget:03d}" / phase / arm,
                                    case["arms"][arm], protocol, budget, phase, expected_layers)
                    for arm in ARMS}
            _require(case["input_tokens"] == protocol[f"{phase}_input_tokens"]
                     and all(arms[arm]["required_blocks"] == arms["full"]["required_blocks"]
                             for arm in ARMS), "workload mismatch within phase")
            comparisons = {name: _audit_comparison(arms[name.split("_vs_")[0]], arms[name.split("_vs_")[1]],
                                                   _read(root / f"budget_{budget:03d}" / phase /
                                                         f"comparison_{name}.json"))
                           for name in case["comparisons"]}
            _require(case["comparisons"] == {name: _read(root / f"budget_{budget:03d}" / phase /
                                                          f"comparison_{name}.json")
                                              for name in comparisons}, "comparison payload changed")
            phases[phase] = {"arms": arms, "comparisons": comparisons}
        _require(set(phases) == {"capacity", "matched"}, "missing capacity phase")
        evaluated = sum(row["status"] != "not_evaluated_incomplete_arm" for phase in phases.values()
                        for row in phase["comparisons"].values())
        comparison_pass = evaluated > 0 and all(
            row["status"] == "latent_pool_output_consistency_pass"
            for phase in phases.values() for row in phase["comparisons"].values()
            if row["status"] != "not_evaluated_incomplete_arm")
        _require(saved_budget["evaluated_comparison_count"] == evaluated
                 and saved_budget["all_output_and_backing_comparisons_pass"] is comparison_pass,
                 f"per-budget comparison aggregation mismatch: budget={budget}, "
                 f"saved=({saved_budget['evaluated_comparison_count']}, "
                 f"{saved_budget['all_output_and_backing_comparisons_pass']}), "
                 f"recomputed=({evaluated}, {comparison_pass})")
        for phase, flag in (("capacity", "pool_only_capacity_feasibility_observed"),
                            ("matched", "matched_pool_only_capacity_feasibility_observed")):
            observed = phases[phase]["arms"]["full"]["status"] == "fixed_budget_capacity_infeasible" \
                and all(phases[phase]["arms"][arm]["status"] == "submerge_latent_pool_smoke_pass"
                        for arm in ("pool", "release"))
            _require(saved_budget[flag] is observed, f"{flag} mismatch")
        full = phases["capacity"]["arms"]["full"]["capacity_audit"]
        pool = phases["capacity"]["arms"]["pool"]["capacity_audit"]
        ratios = None if full is None or pool is None else {
            "pool_over_full_capacity_blocks": pool["capacity_blocks"] / full["capacity_blocks"],
            "pool_over_full_schedulable_blocks": pool["schedulable_blocks"] / full["schedulable_blocks"],
            "pool_over_full_direct_backing_bytes": pool["unique_untyped_storage_bytes"]
                / full["unique_untyped_storage_bytes"]}
        budgets.append({"budget_mib": budget, "phases": phases, "capacity_ratios": ratios,
                        "evaluated_comparison_count": evaluated,
                        "all_output_and_backing_comparisons_pass": comparison_pass})
    evaluated_total = sum(row["evaluated_comparison_count"] for row in budgets)
    comparisons_pass = evaluated_total > 0 and all(
        row["evaluated_comparison_count"] == 0 or row["all_output_and_backing_comparisons_pass"]
        for row in budgets)
    _require(summary["all_output_and_backing_comparisons_pass"] is comparisons_pass,
             "overall comparison aggregation mismatch")
    reference_result = None
    if reference is not None:
        prior = _read(Path(reference) / "summary.json")
        _require(prior["status"] == "dense_kv_capacity_probe_complete", "reference run incomplete")
        prior_cases = {(case["phase"], arm): case["arms"][arm] for case in prior["cases"]
                       for arm in ARMS}
        current = next(row for row in budgets if row["budget_mib"] == prior["protocol"]["budget_mib"])
        checks = {}
        for (phase, arm), before in prior_cases.items():
            after = current["phases"][phase]["arms"][arm]
            checks[f"{phase}/{arm}"] = {
                "same_status": before["status"] == after["status"],
                "same_outputs": before.get("generated_token_ids") == after.get("generated_token_ids")
                    and before.get("output_texts") == after.get("output_texts"),
                "same_direct_backing": (before.get("capacity_audit") or {}).get("unique_untyped_storage_bytes")
                    == (after.get("capacity_audit") or {}).get("unique_untyped_storage_bytes")}
        _require(all(row["same_status"] and row["same_direct_backing"] for row in checks.values()),
                 "128 MiB reference status or backing reproduction differs")
        reference_result = {"path": str(reference),
                            "all_status_and_backing_checks_pass": True,
                            "all_output_checks_pass": all(row["same_outputs"] for row in checks.values()),
                            "checks": checks,
                            "scope": "legacy probe without per-arm barrier traces; output changes after verified synchronization are reported, not masked as bitwise reproduction"}
    return {"status": "dense_kv_capacity_sweep_audit_pass", "source_root": str(root),
            "source_sha256": _source_hashes(root, "capacity_sweep_audit.json"),
            "implementation_sha256": _implementation_hashes(),
            "protocol": protocol, "budgets": budgets, "reference_reproduction": reference_result,
            "allocation_mode": "manual_fixed_budget_non_extensible_direct_torch_zeros",
            "whole_card_observation_scope": "0.5 s whole-card samples; not process-only peak or stable capacity",
            "scope": "fixed-budget scheduler feasibility and direct backing allocation; not production capacity, stable memory saving, task quality or publication readiness",
            "stable_capacity_improvement_claimed": False, "physical_memory_saving_claimed": False,
            "task_quality_evaluated": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--expected_layers", type=int, default=28)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.out) if args.out else root / "capacity_sweep_audit.json"
    if output.exists():
        raise SystemExit(f"refuse to overwrite audit: {output}")
    result = audit_capacity(root, args.expected_layers, args.reference)
    result["source_sha256"] = _source_hashes(root, output.name)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "out": str(output),
                      "pool_only_budgets_mib": [row["budget_mib"] for row in result["budgets"]
                                                if row["phases"]["capacity"]["arms"]["full"]["status"]
                                                == "fixed_budget_capacity_infeasible"
                                                and row["phases"]["capacity"]["arms"]["pool"]["generation_attempted"]],
                      "reference_status_backing_reproduction": None if result["reference_reproduction"] is None
                      else result["reference_reproduction"]["all_status_and_backing_checks_pass"],
                      "reference_exact_output_reproduction": None if result["reference_reproduction"] is None
                      else result["reference_reproduction"]["all_output_checks_pass"]}, indent=2))


if __name__ == "__main__":
    main()
