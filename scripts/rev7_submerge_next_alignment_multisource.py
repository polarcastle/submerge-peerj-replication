#!/usr/bin/env python
"""Retrospective 24-pair ablation of alignment and budgeted corrections."""
import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parents[1] if ROOT.name == "SubMerge_PD_replication" else ROOT
sys.path.insert(0, str(ROOT))

from scripts.rev7_submerge_next_capture import chat_ids, select_requests
from scripts.rev7_submerge_next_evaluate import source_document_index
from submerge.merge.next_methods import allocate_layer_rates, evaluate_pair, load_snapshot


def aggregate(records):
    return (sum(row["squared_key_error"] for row in records)
            / sum(row["reference_squared_norm"] for row in records)) ** 0.5


def run(protocol_path: Path, out: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    manifest_path = DATA_ROOT / protocol["capture_manifest"]
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != protocol["capture_manifest_sha256"]:
        raise ValueError("capture manifest hash mismatch")
    requests, selection = select_requests(Path(protocol["requests_source"]),
                                          Path(protocol["selection_source"]))
    if selection["selection_sha256"] != protocol["selection_sha256_expected"]:
        raise ValueError("request selection hash mismatch")
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(protocol["model"])
    token_ids = [chat_ids(tokenizer, row["prompt_text"]) for row in requests]
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    grouped = defaultdict(dict)
    for row in manifest:
        grouped[(row["pair_index"], row["layer_idx"])][row["request_id"]] = row
    records = []
    plans = []
    for pair in range(24):
        pair_records = []
        for layer in (3, 7, 11, 15, 19, 23, 27, 31):
            rows = grouped[(pair, layer)]
            states = [load_snapshot(manifest_path.parent / rows[requests[2 * pair + offset]["request_id"]]["path"])
                      for offset in range(2)]
            ids = (token_ids[2 * pair], token_ids[2 * pair + 1])
            for variant in protocol["variants"]:
                for eta in protocol["eta_grid"]:
                    metrics = evaluate_pair(states, eta=eta, variant=variant, token_ids=ids)
                    metrics.update({"pair_index": pair, "eta": eta})
                    pair_records.append(metrics)
                    records.append(metrics)
        budget = sum(row["merged_bytes"] for row in pair_records
                     if row["variant"] == "current" and row["eta"] == 0.15)
        plan = allocate_layer_rates([row for row in pair_records if row["variant"] == "aligned_longest"],
                                    budget_bytes=budget)
        plans.append({"pair_index": pair,
            "document_index": source_document_index(requests[2 * pair]["request_id"]),
            "budget_bytes": budget, "within_budget": plan["within_budget"],
            "aggregate_relative_key_error": plan["aggregate_relative_key_error"],
            "merged_bytes": plan["merged_bytes"], "layer_eta": plan["layer_eta"],
            "selection_path": plan["selection_path"]})
    summaries = {}
    for split, documents in (("development", protocol["development_document_indices"]),
                             ("secondary", protocol["secondary_document_indices"])):
        pair_ids = [pair for pair in range(24)
                    if source_document_index(requests[2 * pair]["request_id"]) in documents]
        summaries[split] = {}
        for variant in protocol["variants"]:
            selected = [row for row in records if row["pair_index"] in pair_ids
                        and row["variant"] == variant and row["eta"] == 0.15]
            summaries[split][variant] = {
                "aggregate_relative_key_error": aggregate(selected),
                "mean_relative_key_error": statistics.fmean(row["relative_key_error"] for row in selected),
                "member_bytes": sum(row["merged_bytes"] for row in selected),
                "independent_bytes": sum(row["independent_bytes"] for row in selected),
                "aligned_positions": sum(row["aligned_positions"] for row in selected),
                "unmatched_positions": sum(row["unmatched_positions"] for row in selected),
            }
        allocated = [row for row in plans if row["pair_index"] in pair_ids]
        summaries[split]["aligned_longest_allocated"] = {
            "aggregate_relative_key_error": aggregate([
                {"squared_key_error": row["aggregate_relative_key_error"] ** 2,
                 "reference_squared_norm": 1.0} for row in allocated]),
            "mean_pair_relative_key_error": statistics.fmean(
                row["aggregate_relative_key_error"] for row in allocated),
            "member_bytes": sum(row["merged_bytes"] for row in allocated),
            "within_budget_fraction": statistics.fmean(row["within_budget"] for row in allocated),
            "noninferiority_fallback_pairs": sum(row["selection_path"] ==
                "fixed_eta_noninferiority_fallback" for row in allocated),
        }
    result = {"status": "submerge_next_alignment_multisource_pass", "summaries": summaries,
        "plans": plans, "records": records, "quality_inference_allowed": False,
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest()}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summaries": summaries}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(Path(args.protocol), Path(args.out))


if __name__ == "__main__":
    main()
