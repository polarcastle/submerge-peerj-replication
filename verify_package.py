#!/usr/bin/env python
"""Verify required PD files, structured evidence, hashes and offline reproduction."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from reproduce_pd_result import reproduce
from reproduce_aligned_pd_result import reproduce as reproduce_aligned

REQUIRED = [
    "README.md", "reproduce_pd_result.py", "reproduce_multisource_result.py",
    "reproduce_hybrid_result.py", "reproduce_risk_comparison.py",
    "reproduce_aligned_pd_result.py", "manuscript/main.md",
    "manuscript/multitopic.md", "reproduce_submerge_next_result.py",
    "reproduce_submerge_next_holdout.py",
    "scripts/rev7_submerge_next_holdout_components.py",
    "evidence/submerge_next_holdout/holdout_component_analysis.json",
    "evidence/pd_aligned/source_manifest.json",
    "evidence/course_qa_optimization/multisource_selection.json",
    "evidence/course_qa_optimization/multisource_pairs_comparison.json",
    "evidence/course_qa_optimization/multisource_group4_comparison.json",
    "evidence/course_qa_optimization/auxiliary_audit.json",
    "evidence/risk_comparison/decisions.jsonl", "evidence/risk_comparison/bootstrap.json",
    "evidence/risk_comparison/summary.json", "evidence/risk_comparison/labels_summary.json",
    "evidence/hybrid_native_eviction/full/comparison.json",
    "evidence/hybrid_native_eviction/vector_index_context_only_canonical_summary.json",
    "evidence/e22/compare_original.json", "evidence/e22/compare_pair1.json",
    "evidence/e22/compare_pair2.json",
    "evidence/precision/audit_v2.json", "evidence/precision/audit_v3.json",
    "evidence/eviction/audit_v2.json",
    "evidence/nixl_pd/run_state.json", "evidence/nixl_pd/decode_record.json",
    "evidence/repeat_native/summary.json", "evidence/repeat_eviction/summary.json",
    "evidence/repeat_pd/summary.json", "evidence/repeat_native_pd_matched/summary.json",
    "evidence/repeat_native_pd_matched/comparison.json",
    "evidence/repeat_native_pd_matched/fp8_no_prefix_pd_matched/records.jsonl",
    "evidence/repeat_native_pd_matched/fp8_prefix_pd_matched/records.jsonl",
    "evidence/compatibility/audit_v2.json",
    "evidence/classroom_trace/scenario.json", "evidence/classroom_trace/trace.jsonl",
    "evidence/classroom_trace/trace_no_prefix/records.jsonl",
    "evidence/classroom_trace/trace_prefix/records.jsonl",
    "evidence/classroom_trace/trace_no_prefix_quality.json",
    "evidence/classroom_trace/trace_prefix_quality.json",
    "figures/submerge_svd_reuse_architecture.drawio",
    "figures/submerge_svd_reuse_architecture.drawio.png",
    "figures/classroom_submerge_main_results.png",
    "figures/classroom_kv_measured_repeat.png",
    "figures/submerge_pd_data_path.drawio", "figures/submerge_pd_data_path.drawio.png",
    "figures/pd_transfer_measured.png", "figures/pd_transfer_measured.json",
    "scripts/rev7_pd_nixl_smoke.py", "scripts/rev7_classroom_kv_smoke.py",
    "scripts/rev7_classroom_repeat.py", "scripts/rev7_pd_nixl_repeat.py",
    "scripts/rev7_classroom_quality.py", "scripts/rev7_pd_compatibility.py",
    "scripts/rev7_pd_matched_audit.py", "scripts/rev7_pd_manuscript.py",
    "scripts/rev7_submerge_main_figure.py", "scripts/rev7_hybrid_micro_analyze.py",
    "scripts/rev7_hybrid_prefix_analyze.py", "scripts/rev7_vllm_submerge_multi_smoke.py",
    "scripts/rev7_classroom_kv_audit.py", "submerge/eval/pd_kv_release.py",
    "scripts/rev7_pd_compressed_reference.py", "scripts/rev7_pd_transfer_audit.py",
    "scripts/rev7_pd_aligned_analysis.py", "scripts/rev7_pd_cohort_analysis.py",
    "scripts/rev7_pd_packed_cohort_smoke.py", "scripts/rev7_pd_packed_cohort_repeat.py",
    "scripts/rev7_pd_pool_audit.py", "scripts/rev7_pd_validation_audit.py",
    "scripts/rev7_pd_aligned_package.py", "scripts/rev7_pd_transfer_figure.py",
    "submerge/eval/pd_compressed_state.py", "submerge/eval/pd_cohort_state.py",
    "submerge/eval/pd_compressed_server.py", "submerge/eval/pd_packed_connector.py",
]
REQUIRED += [
    "evidence/submerge_next_holdout/holdout_analysis.json",
    "evidence/submerge_next_holdout/holdout_pd_analysis.json",
    "scripts/rev7_submerge_next_holdout_pd_analyze.py",
    "scripts/rev7_submerge_next_holdout_analyze.py",
] + [f"evidence/submerge_next_holdout/pair_{index}_{topic}.json"
     for index, topic in enumerate(("deadlock", "normalization", "backpropagation",
                                    "raid", "scheduling", "btree"))]


def verify(root: Path, check_manifest: bool = True) -> dict:
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    json_files = list((root / "evidence").rglob("*.json"))
    jsonl_files = list((root / "evidence").rglob("*.jsonl"))
    for path in json_files:
        json.loads(path.read_text())
    for path in jsonl_files:
        for line in path.read_text().splitlines():
            if line.strip():
                json.loads(line)
    manifest_entries = 0
    if check_manifest:
        for line in (root / "manifest.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            payload = (root / name).read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"manifest mismatch: {name}")
            manifest_entries += 1
    reproduction = reproduce(root)
    aligned = reproduce_aligned(root)
    return {
        "status": "submerge_package_verification_pass"
            if not missing and reproduction["status"] == "submerge_replication_pass"
            and aligned["status"] == "submerge_aligned_pd_reproduction_pass" else "failed",
        "missing": missing, "json_files": len(json_files), "jsonl_files": len(jsonl_files),
        "manifest_entries": manifest_entries,
        "reproduction_status": reproduction["status"],
        "aligned_reproduction_status": aligned["status"],
        "production_performance_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_manifest", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = verify(ROOT, check_manifest=not args.no_manifest)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "submerge_package_verification_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
