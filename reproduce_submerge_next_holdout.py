#!/usr/bin/env python
"""Recompute the six-topic holdout audit from selected raw records."""
import hashlib
import json
from pathlib import Path

from scripts.rev7_submerge_next_holdout_components import verify_packaged
from scripts.rev7_submerge_next_holdout_pd_analyze import agreement, run


def verify_holdout_evidence(root: Path) -> dict:
    root = Path(root)
    recorded_quality = json.loads((root / "holdout_analysis.json").read_text())
    for pair in recorded_quality["pairs"]:
        index = pair["pair_index"]
        capture = json.loads((root / f"capture_{index}" / "summary.json").read_text())
        native = [json.loads(line) for line in
                  (root / f"native_{index}" / "records.jsonl").read_text().splitlines()]
        scores = [agreement(actual, row["output_token_ids"])
                  for actual, row in zip(capture["output_token_ids"], native)]
        if scores != pair["native_agreement"]:
            raise ValueError(f"capture/native agreement mismatch: {index}")
        plan_path = root / "plans" / f"pair_{index}.json"
        if hashlib.sha256(plan_path.read_bytes()).hexdigest() != pair["plan_sha256"]:
            raise ValueError(f"holdout plan hash mismatch: {index}")
    recomputed = run(root, root / "unused.json")
    recorded = json.loads((root / "holdout_pd_analysis.json").read_text())
    if recomputed != recorded:
        raise ValueError("recomputed holdout PD analysis differs from the recorded analysis")
    if recomputed["n_document_clusters"] != 6 or not recomputed["prompt_level_not_process_level_inference"]:
        raise ValueError("holdout inference unit is not six prompt clusters")
    components = verify_packaged(root)
    return {"status": "submerge_next_holdout_reproduction_pass",
        "n_pairs": recomputed["n_pairs"], "n_requests": 12,
        "all_pairs_native_quality_pass": recomputed["all_pairs_native_quality_pass"],
        "all_allocated_protocol_eta_match_plan": recomputed["all_allocated_protocol_eta_match_plan"],
        "interval_method": recomputed["interval_method"],
        "online_member_components": components,
        "payload_saving_cluster_95_interval": recomputed["allocated_payload_saving_cluster_95_interval"],
        "online_member_saving_cluster_95_interval":
            recomputed["allocated_vs_fixed_online_member_saving_cluster_95_interval"],
        "production_performance_claimed": False}


def main() -> None:
    root = Path(__file__).resolve().parent / "evidence" / "submerge_next_holdout"
    print(json.dumps(verify_holdout_evidence(root), indent=2))


if __name__ == "__main__":
    main()
