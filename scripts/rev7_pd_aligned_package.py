#!/usr/bin/env python
"""Copy the completed aligned-PD evidence into the replication package."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_pd_aligned_analysis import summarize_rounds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--research_root", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    source = Path(args.research_root)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refuse to overwrite aligned evidence: {out}")
    out.mkdir(parents=True)
    copies = {
        "native_bf16_summary.json": "repeat_native_bf16_v2/summary.json",
        "native_bf16_protocol.json": "repeat_native_bf16_v2/protocol.json",
        "native_fp8_transfer_audit.json": "native_fp8_existing_transfer_audit.json",
        "independent_summary.json": "repeat_independent_svd_pd_v2/summary.json",
        "native_prefix_summary.json": "repeat_native_prefix_partial_v2/summary.json",
        "packed_independent_summary.json": "repeat_packed_independent_pair_v1/summary.json",
        "packed_cohort_summary.json": "repeat_packed_cohort_pd_v1/summary.json",
        "pool224_summary.json": "repeat_independent_svd_pd_pool224_v1/summary.json",
        "pool224_protocol.json": "repeat_independent_svd_pd_pool224_v1/protocol.json",
        "pool224_native_failure.json": "native_bf16_smoke/run_state.json",
        "validation_negative_audit.json": "validation_negative_audit.json",
        "frozen_validation_protocol.json": "frozen_rc_psm_pd_validation_v2.json",
        "frozen_plan.json": "frozen_rc_psm_pair_plan_v1.json",
        "aligned_analysis.json": "aligned_analysis_with_prefix.json",
        "cohort_analysis.json": "cohort_same_transport_analysis.json",
        "packed_cohort_diagnostic_run_state.json": "packed_cohort_pd_smoke_v4/run_state.json",
        "packed_independent_diagnostic_run_state.json": "packed_independent_pair_smoke_v1/run_state.json",
    }
    sources = {}
    for name, relative in copies.items():
        payload = (source / relative).read_bytes()
        (out / name).write_bytes(payload)
        sources[name] = {"path": relative, "sha256": hashlib.sha256(payload).hexdigest()}
    for name, relative in (("independent_rounds.jsonl", "repeat_independent_svd_pd_v2"),
                           ("native_prefix_rounds.jsonl", "repeat_native_prefix_partial_v2")):
        summary = summarize_rounds(source / relative)
        (out / name).write_text("\n".join(json.dumps(row, sort_keys=True)
            for row in summary["rounds"]) + "\n")
        sources[name] = {"path": relative + "/round_*/run_state.json and decode records",
                         "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()}
    (out / "source_manifest.json").write_text(json.dumps({
        "status": "aligned_pd_evidence_manifest", "files": sources}, indent=2) + "\n")
    print(json.dumps({"status": "aligned_pd_evidence_package_complete",
                      "files": len(sources), "out_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
