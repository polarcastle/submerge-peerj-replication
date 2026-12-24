#!/usr/bin/env python
"""Evaluate frozen merge variants on disjoint source-document splits."""
import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist" / "SubMerge_PD_replication"))

from submerge.merge.next_methods import evaluate_pair, load_snapshot


def source_document_index(request_id: str) -> int:
    match = re.match(r"cq_multisource_(\d+)_", request_id)
    if match is None:
        raise ValueError(f"cannot identify source document: {request_id}")
    return int(match.group(1))


def mean(values):
    return statistics.fmean(values) if values else None


def aggregate(records: list[dict]) -> dict:
    return {
        "n_pair_layers": len(records),
        "mean_relative_key_error": mean([r["relative_key_error"] for r in records]),
        "median_relative_key_error": statistics.median(r["relative_key_error"] for r in records),
        "mean_relative_to_independent_error": mean([r["relative_to_independent_error"] for r in records]),
        "mean_independent_reference_error": mean([r["independent_reference_error"] for r in records]),
        "mean_logical_saving_fraction": mean([r["logical_saving_fraction"] for r in records]),
        "positive_logical_gain_fraction": mean([float(r["positive_logical_gain"]) for r in records]),
        "mean_residual_rows": mean([r["residual_rows"] for r in records]),
        "master_index_1_fraction": mean([float(r["master_index"] == 1) for r in records]),
        "independent_bytes": sum(r["independent_bytes"] for r in records),
        "merged_bytes": sum(r["merged_bytes"] for r in records),
    }


def pair_means(records: list[dict], field: str) -> dict[int, float]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record["pair_index"]].append(record[field])
    return {pair: mean(values) for pair, values in grouped.items()}


def bootstrap_difference(candidate: list[dict], current: list[dict], field: str,
                         resamples: int, seed: int) -> dict:
    candidate_pairs = pair_means(candidate, field)
    current_pairs = pair_means(current, field)
    pairs = sorted(set(candidate_pairs) & set(current_pairs))
    differences = [candidate_pairs[pair] - current_pairs[pair] for pair in pairs]
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        means.append(mean([differences[rng.randrange(len(differences))]
                           for _ in range(len(differences))]))
    means.sort()
    return {
        "field": field,
        "n_pairs": len(pairs),
        "paired_candidate_minus_current": mean(differences),
        "bootstrap_95_interval": [means[int(0.025 * resamples)],
                                  means[int(0.975 * resamples) - 1]],
        "pair_differences": {str(pair): value for pair, value in zip(pairs, differences)},
    }


def evaluate(protocol_path: Path, out: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "frozen_before_offline_evaluation":
        raise ValueError("evaluation protocol is not frozen")
    manifest_path = ROOT / protocol["capture_manifest"]
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != protocol["capture_manifest_sha256"]:
        raise ValueError("capture manifest hash mismatch")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite evaluation: {out}")
    out.mkdir(parents=True)
    (out / "protocol.json").write_bytes(protocol_path.read_bytes())
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    states = defaultdict(dict)
    metadata = {}
    for row in manifest:
        states[(row["pair_index"], row["layer_idx"])][row["request_index"]] = row
        metadata[row["pair_index"]] = row["request_id"]
    result = {"status": "submerge_next_offline_running", "n_manifest_rows": len(manifest)}
    records_path = out / "records.jsonl"
    try:
        with records_path.open("w") as handle:
            for (pair_index, layer), pair_rows in sorted(states.items()):
                if set(pair_rows) != {2 * pair_index, 2 * pair_index + 1}:
                    raise RuntimeError(f"incomplete pair: {pair_index}")
                pair_states = [load_snapshot(manifest_path.parent / pair_rows[index]["path"])
                               for index in sorted(pair_rows)]
                document_index = source_document_index(pair_rows[min(pair_rows)]["request_id"])
                split = "development" if document_index % 2 == 0 else "validation"
                for variant in protocol["variants"]:
                    metrics = evaluate_pair(pair_states, eta=protocol["eta"], variant=variant)
                    metrics.update({"pair_index": pair_index,
                                    "pair_id": f"selected_pair_{pair_index:02d}",
                                    "request_id": pair_rows[2 * pair_index]["request_id"],
                                    "source_document_index": document_index, "split": split})
                    handle.write(json.dumps(metrics) + "\n")
                handle.flush()
        records = [json.loads(line) for line in records_path.read_text().splitlines()]
        expected_per_split = protocol["development_split"]["expected_pairs"]
        summaries = {}
        for split in ("development", "validation"):
            summaries[split] = {}
            for variant in protocol["variants"]:
                subset = [r for r in records if r["split"] == split and r["variant"] == variant]
                expected = expected_per_split * 8
                if len(subset) != expected:
                    raise RuntimeError(f"unexpected {split}/{variant} count: {len(subset)} != {expected}")
                summaries[split][variant] = aggregate(subset)
        admissible = [variant for variant in protocol["variants"]
                      if summaries["development"][variant]["mean_logical_saving_fraction"] > 0]
        if not admissible:
            raise RuntimeError("no variant has positive development logical savings")
        selected = min(admissible, key=lambda variant: (
            summaries["development"][variant]["mean_relative_key_error"],
            -summaries["development"][variant]["mean_logical_saving_fraction"],
            protocol["variants"].index(variant)))
        candidate_records = [r for r in records if r["split"] == "validation" and r["variant"] == selected]
        current_records = [r for r in records if r["split"] == "validation" and r["variant"] == "current"]
        result.update({
            "status": "submerge_next_offline_pass",
            "selected_variant": selected,
            "selection_scope": "development_only",
            "summaries": summaries,
            "validation_comparison": {
                "relative_key_error": bootstrap_difference(candidate_records, current_records,
                    "relative_key_error", protocol["validation"]["bootstrap_resamples"],
                    protocol["validation"]["bootstrap_seed"]),
                "logical_saving_fraction": bootstrap_difference(candidate_records, current_records,
                    "logical_saving_fraction", protocol["validation"]["bootstrap_resamples"],
                    protocol["validation"]["bootstrap_seed"]),
            },
            "output_quality_inferred": False,
            "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        })
    except Exception as exc:
        result.update({"status": "submerge_next_offline_failed",
                       "error_type": type(exc).__name__, "error": str(exc)})
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "submerge_next_offline_pass":
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    evaluate(Path(args.protocol), Path(args.out_dir))


if __name__ == "__main__":
    main()
