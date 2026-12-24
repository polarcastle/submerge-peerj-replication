#!/usr/bin/env python
"""Evaluate exact-token alignment before principal-subspace merging."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parents[1] if ROOT.name == "SubMerge_PD_replication" else ROOT
sys.path.insert(0, str(ROOT))

from scripts.rev7_submerge_next_capture import chat_ids, load_prompt_spec
from scripts.rev7_submerge_next_fresh_plan import snapshot_path
from submerge.merge.next_methods import allocate_layer_rates, evaluate_pair, load_snapshot


def run(protocol_path: Path, out: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "frozen_before_offline_evaluation":
        raise ValueError("alignment protocol is not frozen")
    capture_dir = DATA_ROOT / protocol["capture_dir"]
    spec_path = DATA_ROOT / protocol["prompt_spec"]
    rows, selection = load_prompt_spec(spec_path, protocol["prompt_spec_sha256"])
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        json.loads((capture_dir / "protocol.json").read_text())["model"])
    token_ids = [chat_ids(tokenizer, row["prompt_text"]) for row in rows]
    manifest_path = capture_dir / "snapshot_manifest.jsonl"
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    grouped = defaultdict(dict)
    for row in manifest:
        grouped[row["layer_idx"]][row["request_id"]] = row
    records = []
    for layer, pair_rows in sorted(grouped.items()):
        states = [load_snapshot(snapshot_path(manifest_path, pair_rows[row["request_id"]]["path"]))
                  for row in rows]
        for variant in protocol["variants"]:
            for eta in protocol["eta_grid"]:
                metrics = evaluate_pair(states, eta=eta, variant=variant,
                                        token_ids=(token_ids[0], token_ids[1]))
                metrics.update({"layer_idx": layer, "variant": variant, "eta": eta})
                records.append(metrics)
    baseline = [row for row in records if row["variant"] == "current" and row["eta"] == 0.15]
    budget = sum(row["merged_bytes"] for row in baseline)
    allocated = allocate_layer_rates([row for row in records if row["variant"] == "aligned_longest"],
                                     budget_bytes=budget)
    summaries = {}
    for variant in protocol["variants"]:
        selected = [row for row in records if row["variant"] == variant and row["eta"] == 0.15]
        squared = sum(row["squared_key_error"] for row in selected)
        reference = sum(row["reference_squared_norm"] for row in selected)
        summaries[variant] = {
            "aggregate_relative_key_error": (squared / reference) ** 0.5,
            "mean_relative_key_error": sum(row["relative_key_error"] for row in selected) / 8,
            "member_bytes": sum(row["merged_bytes"] for row in selected),
            "independent_bytes": sum(row["independent_bytes"] for row in selected),
            "aligned_positions": sum(row["aligned_positions"] for row in selected),
            "unmatched_positions": sum(row["unmatched_positions"] for row in selected),
            "residual_rows": sum(row["residual_rows"] for row in selected),
        }
    result = {"status": "submerge_next_alignment_pass", "summaries": summaries,
        "current_budget_bytes": budget,
        "allocated": {key: value for key, value in allocated.items() if key != "records"},
        "selected_allocated_records": allocated["records"], "records": records,
        "prompt_spec_sha256": selection["selection_sha256"],
        "snapshot_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "quality_inference_allowed": False}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("records", "selected_allocated_records")}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(Path(args.protocol), Path(args.out))


if __name__ == "__main__":
    main()
