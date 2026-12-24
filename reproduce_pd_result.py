#!/usr/bin/env python
"""Recompute the PD paper's repeated audits without running a model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.rev7_classroom_kv_audit import audit
from scripts.rev7_classroom_kv_smoke import compare_arm_tokens
from scripts.rev7_classroom_quality import score
from scripts.rev7_classroom_repeat import distribution
from scripts.rev7_pd_compatibility import run as run_compatibility
from reproduce_hybrid_result import run as run_hybrid
from submerge.analysis.course_qa import paired_summary
from submerge.analysis.criterion_metrics import (decision_metrics, mcnemar_exact,
                                                 paired_cluster_bootstrap)
from scripts.rev7_pd_matched_audit import audit as audit_matched
from scripts.rev7_pd_matched_audit import records as matched_records


def distribution_matches(record: dict) -> bool:
    values = record.get("values", [])
    if not values or len(values) != record.get("n"):
        return False
    expected = distribution(values)
    return all(record.get(key) == value for key, value in expected.items())


def native_repeat_matches(summary: dict, arms: list[str], observations: int) -> bool:
    if summary.get("status") != "classroom_repeat_complete" \
            or summary.get("n_rounds") != 10 \
            or summary.get("cross_arm_exact_token_match") is not True \
            or set(summary.get("arms", {})) != set(arms):
        return False
    for name in arms:
        arm = summary["arms"][name]
        if arm.get("n_independent_processes") != 10 \
                or arm.get("n_request_observations") != observations \
                or arm.get("output_ids_stable_across_rounds") is not True:
            return False
        metrics = ["ttft_ms", "tpot_ms", "e2e_ms", "gpu_peak_mib",
                   "local_hit_tokens_per_process", "external_hit_tokens_per_process"]
        if not all(distribution_matches(arm.get(key, {})) for key in metrics):
            return False
    return True


def pd_repeat_matches(summary: dict) -> bool:
    if summary.get("status") != "pd_nixl_repeat_complete" \
            or summary.get("n_independent_process_pairs") != 10 \
            or summary.get("outputs_stable_and_match_aggregate") is not True \
            or summary.get("physical_kv_pool_release_observed_all_rounds") is not True \
            or summary.get("physical_kv_reduction_claimed") is not False \
            or summary.get("released_producer_kv_pool_bytes_each") != 224 * 2**20:
        return False
    metrics = ["ttft_ms", "tpot_ms", "e2e_ms", "whole_card_peak_mib",
               "producer_exit_whole_card_reduction_mib"]
    return all(distribution_matches(summary.get(key, {})) for key in metrics)


def submerge_results(root: Path) -> dict:
    evidence = root / "evidence/course_qa_optimization"
    selection = json.loads((evidence / "multisource_selection.json").read_text())
    audit = json.loads((evidence / "multisource_audit.json").read_text())["results"]
    designs = {}
    for design, result_name, filename, expected_cohorts in (
            ("D4_pairs", "pairs", "multisource_pairs_comparison.json", 24),
            ("D5_group4", "group4", "multisource_group4_comparison.json", 12)):
        comparison = json.loads((evidence / filename).read_text())
        cohorts = audit[result_name]["cohorts"]
        if cohorts["n_cohorts"] != expected_cohorts \
                or cohorts["eligible_member_layers"] != 8 * cohorts["n_nonmaster_members"] \
                or (design == "D4_pairs" and cohorts["n_nonmaster_members"] != 24) \
                or (design == "D5_group4" and cohorts["n_nonmaster_members"] != 36):
            raise ValueError(f"{design} cohort, member and layer counts are inconsistent")
        recomputed = paired_summary(comparison["records"], n_boot=2000, seed=42)
        if recomputed != comparison["primary"] or recomputed["n_samples"] != 48 \
                or recomputed["exact_token_match_vs_svd"] != 1.0:
            raise ValueError(f"{design} statistics or output identity do not reproduce")
        arms = comparison["arms"]
        designs[design] = {
            "cohorts": cohorts,
            "logical_bytes": {name: arms[name]["logical_bytes"]
                              for name in ["fullkv", "svd_only", "submerge"]},
            "saving_vs_independent_svd": recomputed["logical_saving_vs_svd"],
            "submerge_minus_fullkv_qa_f1": recomputed["submerge_minus_fullkv_qa_f1"],
            "exact_token_match_vs_fullkv": recomputed["exact_token_match_vs_fullkv"],
        }
    if selection["included_pair_count"] != selection["eligible_pair_count"] \
            or selection["included_pair_count"] != 24 \
            or selection["n_source_document_clusters"] != 12:
        raise ValueError("the exhaustive 12-source selection is not preserved")
    projection_rows = [json.loads((root / "evidence/e22" / name).read_text())
                       for name in ["compare_original.json", "compare_pair1.json", "compare_pair2.json"]]
    projection = {
        "n_cases": sum(row["n_cases"] for row in projection_rows),
        "projection_better_cases": sum(row["n_cases"] - row["reuse_better_cases"]
                                       for row in projection_rows),
        "copy_mean_error": sum(row["reuse_err_mean"] for row in projection_rows) / 3,
        "recompute_50_mean_error": sum(row["dhd_mean"]["0.5"] for row in projection_rows) / 3,
        "projection_mean_error": sum(row["project_err_mean"] for row in projection_rows) / 3,
        "projection_below_recompute_50_pairs": sum(
            row["project_err_mean"] < row["dhd_mean"]["0.5"] for row in projection_rows),
    }
    if projection["n_cases"] != 36 or projection["projection_better_cases"] != 36 \
            or projection["projection_below_recompute_50_pairs"] != 3:
        raise ValueError("projection ablation is incomplete")
    return {"selection_integrity": True, "designs": designs, "projection": projection}


def original_controls(root: Path) -> dict:
    auxiliary = json.loads(
        (root / "evidence/course_qa_optimization/auxiliary_audit.json").read_text())
    d4 = auxiliary["results"]["D4_C1_prefix_prefix"]
    records = d4["comparison"]["records"]
    kivi = {}
    for name in ["kivi2", "kivi4"]:
        kivi[name] = {
            "logical_bytes": int(sum(row[f"{name}_bytes"] for row in records)),
            "qa_f1": sum(row[f"{name}_score"] for row in records) / len(records),
        }
        if kivi[name]["logical_bytes"] != d4["arms"][name]["logical_bytes"] \
                or kivi[name]["qa_f1"] != d4["arms"][name]["qa_f1"] \
                or kivi[name]["logical_bytes"] >= d4["arms"]["submerge"]["logical_bytes"]:
            raise ValueError(f"{name} control does not reproduce")

    risk_root = root / "evidence/risk_comparison"
    rows = [json.loads(line) for line in (risk_root / "decisions.jsonl").read_text().splitlines() if line]
    safe = [row["safe"] for row in rows]
    reference = [row["rev6_two_stage"] for row in rows]
    candidate = [row["rc_psm"] for row in rows]
    bootstrap = paired_cluster_bootstrap(rows, reference, candidate, n_boot=1000, seed=42)
    expected = json.loads((risk_root / "bootstrap.json").read_text())
    mcnemar = mcnemar_exact(safe, reference, candidate)
    summary = json.loads((risk_root / "summary.json").read_text())
    metrics = {row["method"]: row for row in summary["metrics"]}
    risk_pass = len(rows) == 1233 and sum(safe) == 298 \
        and summary["formal_400_400_gate_satisfied"] is False \
        and summary["in_sample_calibration_and_evaluation"] is False \
        and mcnemar == expected["mcnemar_rc_psm_vs_rev6_two_stage"] \
        and mcnemar["p_value_exact"] == 0.38331031799316406 \
        and all(bootstrap[key] == expected[key] for key in ["safe_recall", "fmr"]) \
        and all(decision_metrics(safe, decisions) == {
            key: value for key, value in metrics[name].items()
            if key in decision_metrics(safe, decisions)}
            for name, decisions in [("rev6_two_stage", reference), ("rc_psm", candidate)])
    return {"kivi": kivi, "risk_pass": risk_pass, "mcnemar": mcnemar,
            "n_pairs": len(rows), "n_safe": sum(safe), "n_unsafe": len(rows) - sum(safe)}


def reproduce(root: Path) -> dict:
    precision = audit(root / "evidence/precision")
    eviction = audit(root / "evidence/eviction")
    nixl = json.loads((root / "evidence/nixl_pd/run_state.json").read_text())
    required = ["producer_healthy", "consumer_healthy", "transfer_metadata_received",
                "decode_ok", "aggregate_exact_token_match", "producer_exit_released_kv_pool"]
    nixl_checks = {name: bool(nixl["checks"].get(name)) for name in required}
    nixl_checks.update({
        "peak_below_warning": nixl["gpu_memory_used_mib_max"] <= 14336,
        "producer_kv_pool_release_224_mib":
            nixl["producer_exit"]["released_producer_kv_pool_bytes"] == 224 * 2**20,
        "whole_card_release_measured": nixl["producer_exit"]["whole_card_reduction_mib"] > 0,
        "engines_stopped": nixl["both_engines_stopped"] is True,
        "gpu_idle": nixl["gpu_memory_after_mib"] <= 64,
    })
    reference_rows = [json.loads(line) for line in
                      (root / "evidence/precision/fp8_prefix_fp8kv/records.jsonl").read_text().splitlines()]
    reference = next(row for row in reference_rows if row["request_id"] == "measurement_00_000")
    nixl_checks["aggregate_recomputed_from_packaged_tokens"] = \
        nixl["decode_output_token_ids"] == reference["output_token_ids"]
    classroom = json.loads((root / "evidence/classroom_trace/scenario.json").read_text())
    trace_hash = hashlib.sha256((root / "evidence/classroom_trace/trace.jsonl").read_bytes()).hexdigest()
    native_repeat = json.loads((root / "evidence/repeat_native/summary.json").read_text())
    eviction_repeat = json.loads((root / "evidence/repeat_eviction/summary.json").read_text())
    pd_repeat = json.loads((root / "evidence/repeat_pd/summary.json").read_text())
    matched_root = root / "evidence/repeat_native_pd_matched"
    matched_native = json.loads((matched_root / "summary.json").read_text())
    matched_comparison = json.loads((matched_root / "comparison.json").read_text())
    matched_recomputed = audit_matched(
        matched_native, pd_repeat,
        {arm: matched_records(matched_root / arm / "records.jsonl")
         for arm in ["fp8_no_prefix_pd_matched", "fp8_prefix_pd_matched"]},
        json.loads((root / "evidence/nixl_pd/decode_record.json").read_text()))
    quality = {arm: score(root / "evidence/classroom_trace", arm)
               for arm in ["trace_no_prefix", "trace_prefix"]}
    packaged_quality = {arm: json.loads((root / f"evidence/classroom_trace/{arm}_quality.json").read_text())
                        for arm in quality}
    trace_tokens = compare_arm_tokens(root / "evidence/classroom_trace/trace_no_prefix",
                                      root / "evidence/classroom_trace/trace_prefix")
    compatibility = json.loads((root / "evidence/compatibility/audit_v2.json").read_text())
    precision_audit_v3 = json.loads((root / "evidence/precision/audit_v3.json").read_text())
    submerge = submerge_results(root)
    hybrid = run_hybrid(root)
    original = original_controls(root)
    checks = {
        "submerge_d4_d5_and_projection_recomputed":
            submerge["selection_integrity"] and len(submerge["designs"]) == 2,
        "hybrid_native_eviction_recomputed":
            hybrid["status"] == "hybrid_native_eviction_micro_reproduction_pass"
            and hybrid["n_merged_member_layers"] == 23
            and hybrid["synthetic_scale_recall_at_10"] == 0.506
            and hybrid["output_path_gates"]["native_prefix_hybrid_matches_native_prefix"]
            and hybrid["output_path_gates"]["fuzzy_hybrid_matches_submerge_only"],
        "matched_kivi_controls_recomputed":
            original["kivi"]["kivi2"]["logical_bytes"] == 621293568
            and original["kivi"]["kivi4"]["logical_bytes"] == 1015173120,
        "rc_psm_formal_boundary_recomputed": original["risk_pass"],
        "precision_audit": precision["status"] == "classroom_native_kv_smoke_pass",
        "eviction_audit": eviction["status"] == "classroom_native_kv_smoke_pass",
        "nixl_pd_audit": all(nixl_checks.values()),
        "classroom_trace_hash": trace_hash == classroom["trace_sha256"],
        "classroom_review_boundary_preserved":
            classroom["status"] == "draft_requires_teacher_and_second_review"
            and classroom["formal_review_gate_pass"] is False,
        "classroom_quality_recomputed": quality == packaged_quality,
        "classroom_outputs_exact": trace_tokens["all_exact_token_match"] is True
            and trace_tokens["n_requests"] == 7,
        "native_repeat_recomputed": native_repeat_matches(
            native_repeat, ["bf16_no_prefix", "bf16_prefix"], 20),
        "eviction_repeat_recomputed": native_repeat_matches(
            eviction_repeat, ["eviction_no_prefix", "eviction_native_prefix",
                              "eviction_cpu", "eviction_disk"], 10),
        "pd_repeat_recomputed": pd_repeat_matches(pd_repeat),
        "pd_matched_native_recomputed": native_repeat_matches(
            matched_native, ["fp8_no_prefix_pd_matched", "fp8_prefix_pd_matched"], 20)
            and matched_comparison == matched_recomputed
            and matched_recomputed["status"] == "pd_matched_native_audit_pass",
        "precision_six_pairwise_prefix_comparisons":
            precision_audit_v3 == precision and len(precision["output_comparisons"]) == 7,
        "compatibility_eight_cases_recomputed":
            compatibility == run_compatibility() and len(compatibility["cases"]) == 8,
        "figures_present": all((root / "figures" / name).is_file() for name in
                               ["submerge_svd_reuse_architecture.drawio",
                                "submerge_svd_reuse_architecture.drawio.png",
                                "classroom_submerge_main_results.png",
                                "classroom_kv_measured_repeat.png"]),
    }
    return {
        "status": "submerge_replication_pass" if all(checks.values()) else "submerge_replication_failed",
        "checks": checks,
        "submerge": submerge,
        "hybrid_native_eviction": hybrid,
        "original_controls": original,
        "nixl_checks": nixl_checks,
        "precision": precision,
        "eviction": eviction,
        "repeat_native": native_repeat,
        "repeat_eviction": eviction_repeat,
        "repeat_pd": pd_repeat,
        "pd_matched_native": matched_recomputed,
        "classroom_quality": quality,
        "scope": "offline recomputation of SVD/SubMerge, projection, hybrid, native and PD evidence; no model execution",
        "production_performance_claim_allowed": False,
        "natural_classroom_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = reproduce(ROOT)
    if args.out:
        out = Path(args.out)
        if out.exists():
            raise SystemExit(f"refuse to overwrite reproduction: {out}")
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": result["checks"],
                      "nixl_checks": result["nixl_checks"]}, indent=2))
    if result["status"] != "submerge_replication_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
