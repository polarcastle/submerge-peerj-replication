#!/usr/bin/env python
"""Independently recompute the final aligned-PD audit from selected raw records."""
import json
from pathlib import Path

from scripts.rev7_submerge_next_analyze import analyze


def verify_next_evidence(root: Path) -> dict:
    root = Path(root)
    recomputed = analyze(root)
    recorded = json.loads((root / "final_analysis_v2.json").read_text())
    if recomputed != recorded:
        raise ValueError("recomputed aligned-PD analysis differs from the recorded analysis")
    repeats = {}
    for name in ("independent", "aligned_allocated"):
        summary = json.loads((root / f"final_repeat_{name}" / "summary.json").read_text())
        if summary["status"] != "submerge_next_replicated_quality_negative_pass" \
                or summary["native_quality_pass"] or not all(summary["checks"].values()):
            raise ValueError(f"invalid replicated quality boundary: {name}")
        repeats[name] = summary
    multisource = json.loads((root / "alignment_multisource_summary.json").read_text())
    if multisource["status"] != "submerge_next_alignment_multisource_pass" \
            or multisource["quality_inference_allowed"]:
        raise ValueError("invalid multisource alignment audit")
    interval = json.loads((root / "alignment_multisource_interval.json").read_text())
    if interval["comparison"] != "aligned_longest_allocated_minus_current" \
            or interval["n_pairs"] != 12 or interval["bootstrap_95_interval"][0] >= 0:
        raise ValueError("invalid retrospective paired interval")
    cluster_interval = json.loads((root / "alignment_multisource_cluster_interval.json").read_text())
    if cluster_interval["n_document_clusters"] != 6 or cluster_interval["n_pairs"] != 12 \
            or cluster_interval["resampling_unit"] != "source_document_cluster" \
            or cluster_interval["bootstrap_95_interval"][0] >= 0:
        raise ValueError("invalid document-cluster interval")
    expected_payload = {"independent": 117298894, "longest": 116657646,
                        "aligned_longest": 116032596, "aligned_allocated": 114622084}
    if any(recomputed["arms"][name]["total_pd_payload_bytes"] != value
           for name, value in expected_payload.items()):
        raise ValueError("final payload mismatch")
    if any(recomputed["arms"][name]["native_quality_pass"] for name in expected_payload):
        raise ValueError("native quality failure must not become a pass")
    return {"status": "submerge_next_reproduction_pass", "final_status": recomputed["status"],
        "payload_bytes": expected_payload, "native_quality_pass": False,
        "replicated_negative_arms": sorted(repeats),
        "multisource_scope": "retrospective_24_pair_mechanism_ablation",
        "physical_allocator_saving_claimed": False, "production_performance_claimed": False}


def main() -> None:
    root = Path(__file__).resolve().parent / "evidence" / "submerge_next"
    print(json.dumps(verify_next_evidence(root), indent=2))


if __name__ == "__main__":
    main()
