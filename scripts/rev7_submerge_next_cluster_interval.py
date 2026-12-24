#!/usr/bin/env python
"""Bootstrap retrospective pair differences at the source-document level."""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    analysis = json.loads(Path(args.analysis).read_text())
    secondary = {1, 3, 5, 7, 9, 11}
    documents = defaultdict(list)
    for plan in analysis["plans"]:
        if plan["document_index"] not in secondary:
            continue
        pair = plan["pair_index"]
        rows = [row for row in analysis["records"] if row["pair_index"] == pair
                and row["variant"] == "current" and row["eta"] == 0.15]
        baseline = (sum(row["squared_key_error"] for row in rows)
                    / sum(row["reference_squared_norm"] for row in rows)) ** 0.5
        documents[plan["document_index"]].append(plan["aggregate_relative_key_error"] - baseline)
    values = [statistics.fmean(documents[key]) for key in sorted(documents)]
    rng = random.Random(20261224)
    means = sorted(statistics.fmean(values[rng.randrange(len(values))]
                                    for _ in range(len(values))) for _ in range(10000))
    result = {"comparison": "aligned_longest_allocated_minus_current",
        "scope": "retrospective_secondary_12_pairs_in_6_documents",
        "n_pairs": sum(len(rows) for rows in documents.values()),
        "n_document_clusters": len(documents),
        "paired_candidate_minus_current": statistics.fmean(x for rows in documents.values() for x in rows),
        "cluster_mean_differences": {str(key): statistics.fmean(documents[key])
                                     for key in sorted(documents)},
        "bootstrap_95_interval": [means[250], means[9749]],
        "bootstrap_seed": 20261224, "bootstrap_resamples": 10000,
        "resampling_unit": "source_document_cluster"}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
