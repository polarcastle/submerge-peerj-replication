#!/usr/bin/env python
"""Verify the curated package without requiring the full research workspace."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REQUIRED = (
    "README.md", "pyproject.toml", "environment.json", "manifest.sha256",
    "reproduce_core_result.py", "reproduce_a1_design_space.py",
    "reproduce_threshold_transfer.py", "reproduce_threshold_strata.py",
    "reproduce_model_matrix.py", "reproduce_theory_checks.py",
    "reproduce_accounting_examples.py", "reproduce_risk_comparison.py",
    "evidence/course_qa_optimization/development_quality_comparison.json",
    "evidence/course_qa_optimization/vllm_comparison.json",
    "evidence/course_qa_optimization/external_v1_comparison.json",
    "evidence/course_qa_optimization/external_v2_audit.json",
    "evidence/course_qa_optimization/tqa_license_audit.json",
    "evidence/course_qa_optimization/multisource_selection.json",
    "evidence/course_qa_optimization/multisource_dataset_audit.json",
    "evidence/course_qa_optimization/multisource_audit.json",
    "evidence/course_qa_optimization/multisource_pairs_comparison.json",
    "evidence/course_qa_optimization/multisource_group4_comparison.json",
    "evidence/course_qa_optimization/fig_shared_material_r2.png",
    "reproduce_multisource_result.py", "scripts/rev7_course_qa_multisource.py",
    "scripts/rev7_course_qa_multisource_remote.sh",
    "evidence/course_qa_optimization/auxiliary_audit.json",
    "evidence/course_qa_optimization/auxiliary_selection.json",
    "evidence/course_qa_optimization/auxiliary_controls_records.jsonl",
    "evidence/course_qa_optimization/fig_shared_material_r3.png",
    "reproduce_auxiliary_result.py", "scripts/rev7_course_qa_auxiliary.py",
    "scripts/rev7_course_qa_auxiliary_remote.sh",
    "reproduce_hybrid_result.py", "scripts/rev7_hybrid_micro_remote.sh",
    "scripts/rev7_hybrid_micro_analyze.py", "scripts/rev7_hybrid_evidence.py",
    "scripts/rev7_hybrid_delivery_audit.py",
    "reproduce_review4_result.py",
    "scripts/rev7_review4_prepare.py", "scripts/rev7_review4_remote.sh",
    "scripts/rev7_review4_sliced_prepare.py", "scripts/rev7_review4_sliced_runtime.py",
    "scripts/rev7_review4_quality.py", "scripts/rev7_review4_runtime.py",
    "scripts/rev7_review4_retrieval.py", "scripts/rev7_review4_layer_audit.py",
    "scripts/rev7_review4_evidence.py", "scripts/rev7_review4_delivery_audit.py",
    "scripts/rev7_review4_finalize.py",
    "scripts/rev7_model_conversion_audit.py", "scripts/convert_fp8_to_bf16.py",
    "evidence/review4_closure/protocol.json", "evidence/review4_closure/sliced_protocol.json",
    "evidence/review4_closure/sliced_protocol_correction.json",
    "evidence/review4_closure/index.json",
    "evidence/review4_closure/reproduction.json", "evidence/review4_closure/quality_comparison.json",
    "evidence/review4_closure/runtime_partial_comparison.json", "evidence/review4_closure/model_conversion_audit.json",
    "evidence/review4_closure/layer_audit/summary.json", "evidence/review4_closure/layer_audit/layer_rows.jsonl",
    "evidence/review4_closure/retrieval/summary.json", "evidence/review4_closure/retrieval/retrieval_vectors.json",
    "evidence/review4_closure/paper_revision_verification.json",
    "evidence/review4_closure/pytest_local.txt", "evidence/review4_closure/pytest_remote.txt",
    "evidence/hybrid_native_eviction/reproduction.json",
    "evidence/hybrid_native_eviction/paper_revision_verification.json",
    "evidence/hybrid_native_eviction/pytest_local.txt",
    "evidence/hybrid_native_eviction/pytest_remote.txt",
    "evidence/hybrid_native_eviction/full/index.json",
    "evidence/hybrid_native_eviction/full/comparison.json",
    "evidence/hybrid_native_eviction/full/protocol.json",
    "evidence/hybrid_native_eviction/full/vector_index_context_only_canonical/summary.json",
    "scripts/rev7_review4_cpu_offload_audit.py",
    "scripts/rev7_review4_cpu_offload_delivery_audit.py",
    "scripts/rev7_reader_revision_audit.py",
    "scripts/rev7_peerj_reference_format_audit.py",
    "evidence/peerj_reference_format/expected_references.json",
    "evidence/peerj_reference_format/audit.json",
    "scripts/rev7_e22_figure.py",
    "scripts/rev7_course_qa_figure.py",
    "submerge/tests/test_e22_figure.py",
    "evidence/review4_cpu_offload/protocol_smoke.json",
    "evidence/review4_cpu_offload/protocol_full.json",
    "evidence/review4_cpu_offload/protocol_memory_only.json",
    "evidence/review4_cpu_offload/partial_audit_correction.json",
    "evidence/review4_cpu_offload/smoke/cpu_offload_smoke_audit_v2.json",
    "evidence/review4_cpu_offload/full_partial/cpu_offload_partial_audit_v2.json",
    "evidence/review4_cpu_offload/memory_only/memory_only_audit_v2.json",
    "evidence/review4_cpu_offload/memory_only/original_micro03_hybrid/summary.json",
    "evidence/review4_cpu_offload/memory_only/original_micro03_hybrid/records.jsonl",
    "evidence/review4_cpu_offload/memory_only/original_failed_arm/summary.json",
    "evidence/review4_cpu_offload/memory_only/original_failed_arm/records.jsonl",
    "evidence/review4_cpu_offload/paper_revision_verification.json",
    "evidence/review4_cpu_offload/reader_revision_audit.json",
    "evidence/review4_cpu_offload/figure_visual_audit.json",
    "evidence/e22/compare_original.json", "evidence/e22/compare_pair1.json",
    "evidence/e22/compare_pair2.json", "evidence/e22/fig2_e22.png",
    "evidence/e22/fig2_layout_audit.json",
    "evidence/review4_cpu_offload/pytest_local.txt",
    "evidence/review4_cpu_offload/pytest_remote.txt",
)


def _manifest_entries(path: Path) -> list[tuple[str, str]]:
    entries = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not match:
            raise ValueError(f"invalid manifest row: {line!r}")
        entries.append((match.group(1), match.group(2)))
    return entries


def _check(checks: list[dict], name: str, function) -> None:
    try:
        detail = function()
        checks.append({"name": name, "status": "PASS", "detail": detail})
    except Exception as exc:
        checks.append({"name": name, "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"})


def verify(root: Path) -> dict:
    root = root.resolve()
    checks = []

    def required():
        missing = [name for name in REQUIRED if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"missing required files: {missing}")
        return f"{len(REQUIRED)} required files present"

    _check(checks, "required_files", required)
    manifest_path = root / "manifest.sha256"

    def manifest():
        entries = _manifest_entries(manifest_path)
        names = [name for _, name in entries]
        if len(names) != len(set(names)):
            raise ValueError("duplicate manifest paths")
        mismatches = []
        for expected, name in entries:
            path = (root / name).resolve()
            if root not in path.parents or not path.is_file():
                mismatches.append(name)
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                mismatches.append(name)
        if mismatches:
            raise ValueError(f"missing or mismatched files: {mismatches[:20]}")
        return f"{len(entries)} manifest entries match SHA-256"

    _check(checks, "manifest_sha256", manifest)

    def structured_records():
        counts = {"json": 0, "jsonl": 0, "rows": 0}
        for path in root.rglob("*"):
            if not path.is_file() or any(part in (".git", ".venv", ".venv-vllm", "__pycache__")
                                         for part in path.relative_to(root).parts):
                continue
            if path.suffix == ".json":
                json.loads(path.read_text())
                counts["json"] += 1
            elif path.suffix == ".jsonl":
                rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
                counts["jsonl"] += 1
                counts["rows"] += len(rows)
        return f"parsed {counts['json']} JSON and {counts['jsonl']} JSONL files ({counts['rows']} rows)"

    _check(checks, "structured_records", structured_records)
    failures = [row["name"] for row in checks if row["status"] == "FAIL"]
    return {"status": "curated_package_verification_pass" if not failures else "curated_package_verification_fail",
            "root": str(root), "checks": checks, "n_pass": len(checks) - len(failures),
            "n_fail": len(failures), "failed": failures,
            "scope": "curated package integrity only; not the full research-workspace gate, model inference or publication release verification"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = verify(Path(args.root))
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(encoded)
    sys.stdout.write(encoded)
    if result["n_fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
