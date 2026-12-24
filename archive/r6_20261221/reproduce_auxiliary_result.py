#!/usr/bin/env python
"""Recompute third-review C2/C3 and matched-KIVI analyses from released rows."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from submerge.analysis.course_qa import paired_summary
from submerge.workloads.course_qa import read_jsonl


def main() -> None:
    evidence = ROOT / "evidence/course_qa_optimization"
    audit = json.loads((evidence / "auxiliary_audit.json").read_text())
    if audit["status"] != "course_qa_auxiliary_audit_pass":
        raise ValueError("auxiliary audit is incomplete")
    output = {"designs": {}, "negative_controls": audit["negative_controls"]}
    for name, result in audit["results"].items():
        comparison = result["comparison"]
        recomputed = paired_summary(comparison["records"], n_boot=2000, seed=42)
        if recomputed != comparison["primary"]:
            raise ValueError(f"statistics differ for {name}")
        output["designs"][name] = {
            "n_requests": comparison["n_samples"],
            "n_source_clusters": recomputed["logical_saving_vs_svd"]["n_clusters"],
            "submerge_saving_vs_svd": recomputed["logical_saving_vs_svd"],
            "submerge_minus_svd_qa_f1": recomputed["submerge_minus_svd_qa_f1"]["observed"],
            "exact_token_match_vs_svd": recomputed["exact_token_match_vs_svd"],
            "arms": result["arms"], "cohorts": result["cohorts"],
        }
    records = read_jsonl(evidence / "auxiliary_controls_records.jsonl")
    c6 = [row for row in records if row["pair_type"] == "C6_cross_tenant" and not row["is_master"]]
    c8 = [row for row in records if row["pair_type"] == "C8_unrelated_document"]
    observed = len(c6) == 24 and len(c8) == 12 \
        and all(row["policy_reject"] and not row["merge_hit"] for row in c6) \
        and all(not row["merge_hit"] for row in c8)
    if observed != audit["negative_controls"]["pass"]:
        raise ValueError("control outcome differs from the audit")
    output["status"] = "auxiliary_result_reproduction_pass"
    output["scope"] = "review-prompted analyses within one deterministic synthetic generator; no population, human-quality or serving-benefit inference"
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
