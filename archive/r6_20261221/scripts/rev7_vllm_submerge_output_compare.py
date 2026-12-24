#!/usr/bin/env python
"""Compare fixed-length cohort and independent-SVD outputs without claiming task quality."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.eta_sweep import token_f1


def _storage_comparison(independent: dict, cohort: dict) -> dict | None:
    if not independent.get("state_records") or not cohort.get("state_records"):
        return None
    independent_by_key = {(row["layer"]["content_hash"], row["layer"]["layer_idx"]): row["layer"]
                          for row in independent["state_records"]}
    cohort_by_key = {(row["layer"]["content_hash"], row["layer"]["layer_idx"]): row["layer"]
                     for row in cohort["state_records"]}
    if independent_by_key.keys() != cohort_by_key.keys():
        raise ValueError("storage records are not aligned by content and layer")
    per_layer = []
    for content_hash, layer_idx in sorted(independent_by_key, key=lambda item: (item[1], item[0])):
        baseline = independent_by_key[(content_hash, layer_idx)]["compressed_bytes"]
        merged = cohort_by_key[(content_hash, layer_idx)]
        merge = merged.get("merge") or {}
        per_layer.append({
            "content_hash": content_hash, "layer_idx": layer_idx,
            "independent_bytes": baseline, "cohort_bytes": merged["compressed_bytes"],
            "cohort_over_independent": merged["compressed_bytes"] / baseline,
            "role": merged["role"], "score": merge.get("score"),
        })
    independent_total = sum(row["independent_bytes"] for row in per_layer)
    cohort_total = sum(row["cohort_bytes"] for row in per_layer)
    return {
        "logical_cohort_over_independent": cohort_total / independent_total,
        "logical_savings_fraction": 1.0 - cohort_total / independent_total,
        "independent_bytes": independent_total, "cohort_bytes": cohort_total,
        "per_layer": per_layer,
        "dense_reference_retained": cohort.get("reference_storage_not_freed", True),
        "physical_memory_saving_claimed": False,
    }


def compare_outputs(independent: dict, cohort: dict) -> dict:
    if independent.get("status") != "submerge_multi_independent_smoke_pass" \
            or cohort.get("status") != "submerge_cohort_smoke_pass":
        raise ValueError("independent and cohort smoke must both pass")
    for field in ("prompt_token_counts", "generated_token_counts", "registry_manifest"):
        if independent.get(field) != cohort.get(field):
            raise ValueError(f"output protocol mismatch: {field}")
    independent_text = independent["output_texts"]
    cohort_text = cohort["output_texts"]
    if len(independent_text) != len(cohort_text) or not independent_text:
        raise ValueError("output lists are not aligned")
    rows = []
    for index, (baseline, merged) in enumerate(zip(independent_text, cohort_text)):
        rows.append({"index": index, "token_f1": token_f1(merged, baseline),
                     "exact_output_match": merged == baseline})
    exact = sum(row["exact_output_match"] for row in rows)
    return {
        "status": "cohort_output_agreement_complete",
        "n_pairs": len(rows),
        "token_f1_mean": sum(row["token_f1"] for row in rows) / len(rows),
        "token_f1_min": min(row["token_f1"] for row in rows),
        "exact_match_rate": exact / len(rows),
        "n_exact_matches": exact,
        "per_request": rows,
        "comparison_granularity": "decoded_text",
        "reference": "independent_svd",
        "scope": "fixed-length greedy-output agreement, not full task quality or a safety certificate",
        "storage_comparison": _storage_comparison(independent, cohort),
        "goodput_evaluated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--independent", default="results_rev7/e15_submerge_multi_independent/summary.json")
    parser.add_argument("--cohort", default="results_rev7/e15_submerge_cohort/summary.json")
    parser.add_argument("--out", default="results_rev7/e15_submerge_cohort/output_comparison.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing comparison: {out}")
    independent_raw = Path(args.independent).read_bytes()
    cohort_raw = Path(args.cohort).read_bytes()
    result = compare_outputs(json.loads(independent_raw), json.loads(cohort_raw))
    result["sources"] = {
        "independent_summary": args.independent, "cohort_summary": args.cohort,
        "independent_sha256": hashlib.sha256(independent_raw).hexdigest(),
        "cohort_sha256": hashlib.sha256(cohort_raw).hexdigest(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
