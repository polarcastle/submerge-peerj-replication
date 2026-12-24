#!/usr/bin/env python
"""Post-hoc paired quality sensitivity; never selects samples or changes the protocol."""
import argparse
import hashlib
import json
from pathlib import Path


def sensitivity(comparison: dict) -> dict:
    rows = comparison["records"]
    if not rows:
        raise ValueError("quality sensitivity requires paired records")
    result = {"status": "post_hoc_quality_sensitivity_complete", "n_samples": len(rows), "arms": {}}
    for arm in ("continuous", "release"):
        deltas = [row[f"{arm}_task_score_delta"] for row in rows]
        positive = sorted((value for value in deltas if value > 0), reverse=True)
        negative = sorted((value for value in deltas if value < 0))
        leave_one_out = [(sum(deltas) - value) / (len(deltas) - 1) for value in deltas] if len(deltas) > 1 else []
        net = sum(deltas)
        gross_positive = sum(positive)
        result["arms"][arm] = {
            "improved": len(positive), "degraded": len(negative),
            "unchanged": len(deltas) - len(positive) - len(negative),
            "net_task_score_delta": net,
            "gross_positive_delta": gross_positive, "gross_negative_delta": sum(negative),
            "top_three_positive_delta_share_of_net_delta":
                sum(positive[:3]) / net if net > 0 else None,
            "top_three_positive_delta_share_of_gross_positive":
                sum(positive[:3]) / gross_positive if gross_positive > 0 else None,
            "leave_one_out_task_score_delta_mean_range":
                [min(leave_one_out), max(leave_one_out)] if leave_one_out else None,
            "per_sample": [{"sample_id": row["sample_id"], "task": row["task"],
                            "task_score_delta": row[f"{arm}_task_score_delta"],
                            "quality_vs_fullkv": row[f"{arm}_quality_vs_fullkv"],
                            "exact_token_match": row[f"{arm}_exact_token_match"]} for row in rows],
            "interpretation": "post-hoc descriptive sensitivity only; no sample removal, model selection or significance claim",
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source, out = Path(args.comparison), Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite sensitivity analysis: {out}")
    result = sensitivity(json.loads(source.read_text()))
    result["source_comparison"] = str(source)
    result["source_comparison_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
