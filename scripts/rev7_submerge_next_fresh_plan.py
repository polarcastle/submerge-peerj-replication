#!/usr/bin/env python
"""Build the frozen fresh-prompt rate plan from captured keys only."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.merge.next_methods import allocate_layer_rates, evaluate_pair, load_snapshot


def snapshot_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    candidates = [path] if path.is_absolute() else [manifest_path.parent / path, ROOT / path]
    if not path.is_absolute() and ROOT.name == "SubMerge_PD_replication":
        candidates.append(ROOT.parents[1] / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(value)


def run(capture_dir: Path, allocation_protocol_path: Path, out: Path) -> dict:
    allocation = json.loads(allocation_protocol_path.read_text())
    capture_summary = json.loads((capture_dir / "summary.json").read_text())
    if capture_summary.get("status") != "submerge_next_capture_pass":
        raise ValueError("fresh capture did not pass")
    manifest_path = capture_dir / "snapshot_manifest.jsonl"
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    grouped = defaultdict(dict)
    for row in manifest:
        grouped[row["layer_idx"]][row["request_id"]] = row
    if len(grouped) != 8 or any(len(rows) != 2 for rows in grouped.values()):
        raise ValueError("fresh plan requires two requests at each of eight layers")
    records = []
    baseline = []
    for layer, rows in sorted(grouped.items()):
        states = [load_snapshot(snapshot_path(manifest_path, rows[request_id]["path"]))
                  for request_id in capture_summary["request_ids"]]
        for eta in allocation["eta_grid"]:
            for variant in ("current", "longest"):
                metrics = evaluate_pair(states, eta=eta, variant=variant)
                metrics.update({"eta": eta, "variant": variant})
                records.append(metrics)
                if variant == "current" and eta == 0.15:
                    baseline.append(metrics)
    budget = sum(row["merged_bytes"] for row in baseline)
    plan = allocate_layer_rates([row for row in records if row["variant"] == "longest"],
                                budget_bytes=budget)
    selected_records = plan.pop("records")
    result = {
        "status": "frozen_before_online_merge",
        "plan_id": "submerge_next_fresh_longest_allocated_v2",
        "prompt_spec_sha256": capture_summary["selection_sha256"],
        "snapshot_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "allocation_protocol_sha256": hashlib.sha256(allocation_protocol_path.read_bytes()).hexdigest(),
        "prompt_order": [1, 0],
        "aggregate_request_indices": [1, 0],
        "layer_eta": plan["layer_eta"],
        "budget_bytes": budget,
        "allocated_member_bytes": plan["merged_bytes"],
        "within_budget": plan["within_budget"],
        "current_aggregate_relative_key_error":
            (sum(row["squared_key_error"] for row in baseline)
             / sum(row["reference_squared_norm"] for row in baseline)) ** 0.5,
        "longest_fixed_aggregate_relative_key_error":
            (sum(row["squared_key_error"] for row in records
                 if row["variant"] == "longest" and row["eta"] == 0.15)
             / sum(row["reference_squared_norm"] for row in records
                   if row["variant"] == "longest" and row["eta"] == 0.15)) ** 0.5,
        "allocated_aggregate_relative_key_error": plan["aggregate_relative_key_error"],
        "selected_layer_metrics": selected_records,
        "grid_records": records,
        "native_outputs_used_for_planning": False,
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("grid_records", "selected_layer_metrics")}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture_dir", required=True)
    parser.add_argument("--allocation_protocol", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(Path(args.capture_dir), Path(args.allocation_protocol), Path(args.out))


if __name__ == "__main__":
    main()
