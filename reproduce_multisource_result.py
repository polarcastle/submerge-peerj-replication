#!/usr/bin/env python
"""Recompute the pre-specified D4/D5 source-cluster intervals from paired records."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from submerge.analysis.course_qa import paired_summary


def main() -> None:
    evidence = ROOT / "evidence/course_qa_optimization"
    selection = json.loads((evidence / "multisource_selection.json").read_text())
    if selection["included_pair_count"] != selection["eligible_pair_count"] \
            or selection["n_source_document_clusters"] != 12:
        raise ValueError("the exhaustive 12-source selection is not preserved")
    output = {"selection_integrity": True, "designs": {}}
    audit = json.loads((evidence / "multisource_audit.json").read_text())["results"]
    for design, result_name, filename, expected_cohorts in (
            ("D4_pairs", "pairs", "multisource_pairs_comparison.json", 24),
            ("D5_group4", "group4", "multisource_group4_comparison.json", 12)):
        cohorts = audit[result_name]["cohorts"]
        if cohorts["n_cohorts"] != expected_cohorts \
                or cohorts["eligible_member_layers"] != 8 * cohorts["n_nonmaster_members"]:
            raise ValueError(f"{design} cohort, member and layer counts are inconsistent")
        comparison = json.loads((evidence / filename).read_text())
        recomputed = paired_summary(comparison["records"], n_boot=2000, seed=42)
        if recomputed != comparison["primary"]:
            raise ValueError(f"{design} statistics differ from the released comparison")
        primary = recomputed["logical_saving_vs_svd"]
        if primary["n_clusters"] != 12 or recomputed["n_samples"] != 48 \
                or recomputed["exact_token_match_vs_svd"] != 1.0:
            raise ValueError(f"{design} sample, cluster or output identity gate failed")
        output["designs"][design] = {
            "n_questions": 48, "n_source_clusters": 12, "n_cohorts": expected_cohorts,
            "saving_vs_independent_svd": primary["observed"],
            "document_cluster_ci95": primary["ci95"],
            "qa_f1_submerge_minus_svd": recomputed["submerge_minus_svd_qa_f1"]["observed"],
            "exact_token_match_vs_svd": recomputed["exact_token_match_vs_svd"],
            "scope": "synthetic-generator document clusters only; no natural-course population inference",
        }
    output["status"] = "multisource_result_reproduction_pass"
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
