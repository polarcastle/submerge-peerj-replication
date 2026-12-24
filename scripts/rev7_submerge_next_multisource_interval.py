#!/usr/bin/env python
"""Compute the actual aligned-allocated versus current secondary-pair interval."""
import argparse
import json
from pathlib import Path

from rev7_submerge_next_evaluate import bootstrap_difference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    analysis = json.loads(Path(args.analysis).read_text())
    secondary = {1, 3, 5, 7, 9, 11}
    pair_ids = [row["pair_index"] for row in analysis["plans"]
                if row["document_index"] in secondary]
    baseline = []
    for pair in pair_ids:
        rows = [row for row in analysis["records"] if row["pair_index"] == pair
                and row["variant"] == "current" and row["eta"] == 0.15]
        error = (sum(row["squared_key_error"] for row in rows)
                 / sum(row["reference_squared_norm"] for row in rows)) ** 0.5
        baseline.append({"pair_index": pair, "aggregate_relative_key_error": error})
    candidate = [{"pair_index": row["pair_index"],
                  "aggregate_relative_key_error": row["aggregate_relative_key_error"]}
                 for row in analysis["plans"] if row["pair_index"] in pair_ids]
    result = bootstrap_difference(candidate, baseline, "aggregate_relative_key_error", 10000, 20261224)
    result.update({"comparison": "aligned_longest_allocated_minus_current",
                   "scope": "retrospective_secondary_12_pairs"})
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
