#!/usr/bin/env python
"""Analyze six frozen holdout pairs and create policy-gated online plans."""
import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_submerge_next_capture import chat_ids, load_prompt_spec
from scripts.rev7_submerge_next_fresh_plan import snapshot_path
from scripts.rev7_submerge_next_holdout_pd_analyze import INTERVAL_METHOD, interval
from submerge.merge.next_methods import build_gated_plan, load_snapshot


def agreement(actual, expected):
    return sum(a == b for a, b in zip(actual, expected)) / max(len(actual), len(expected), 1)


def cluster_interval(values, seed=20261224, resamples=10000):
    return interval(values, seed=seed, resamples=resamples)


def run(root: Path, out: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "frozen_before_inference":
        raise ValueError("holdout manifest is not frozen")
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained("/home/msi/models/Qwen3.5-4B-FP8")
    plans_dir = root / "plans"
    if plans_dir.exists() and any(plans_dir.iterdir()):
        raise FileExistsError(f"refuse to overwrite holdout plans: {plans_dir}")
    plans_dir.mkdir(exist_ok=True)
    pairs = []
    for item in manifest["pairs"]:
        index = item["pair_index"]
        spec_path = root / item["path"]
        requests, selection = load_prompt_spec(spec_path, item["sha256"])
        capture_dir = root / f"capture_{index}"
        capture = json.loads((capture_dir / "summary.json").read_text())
        native = [json.loads(line) for line in
                  (root / f"native_{index}" / "records.jsonl").read_text().splitlines()]
        outputs = capture["output_token_ids"]
        scores = [agreement(actual, row["output_token_ids"]) for actual, row in zip(outputs, native)]
        ids = [chat_ids(tokenizer, row["prompt_text"]) for row in requests]
        manifest_path = capture_dir / "snapshot_manifest.jsonl"
        rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
        grouped = defaultdict(dict)
        for row in rows:
            grouped[row["layer_idx"]][row["request_id"]] = row
        states = {layer: [load_snapshot(snapshot_path(manifest_path, pair_rows[request["request_id"]]["path"]))
                          for request in requests] for layer, pair_rows in grouped.items()}
        plan = build_gated_plan(states, (ids[0], ids[1]),
            eta_grid=[0.05, 0.10, 0.15, 0.20, 0.30], tau=0.90)
        plan.update({"status": "frozen_before_online_merge", "pair_index": index,
                     "topic": item["topic"], "prompt_spec_sha256": item["sha256"],
                     "native_outputs_used_for_planning": False})
        plan_path = plans_dir / f"pair_{index}.json"
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
        pairs.append({"pair_index": index, "topic": item["topic"],
            "native_agreement": scores,
            "native_exact_tokens": [sum(a == b for a, b in zip(actual, row["output_token_ids"]))
                for actual, row in zip(outputs, native)],
            "native_pair_pass": all(score >= 0.90 for score in scores),
            "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
            "plan": plan})
    cluster_means = [statistics.fmean(pair["native_agreement"]) for pair in pairs]
    pair_pass = [float(pair["native_pair_pass"]) for pair in pairs]
    result = {"status": "submerge_next_holdout_analysis_pass", "n_pairs": 6,
        "n_document_clusters": 6, "n_requests": 12, "rank_k": 160, "rank_v": 224,
        "pairs": pairs,
        "mean_native_agreement": statistics.fmean(cluster_means),
        "mean_native_agreement_cluster_95_interval": cluster_interval(cluster_means),
        "pairs_passing_0.90": int(sum(pair_pass)),
        "pair_pass_cluster_95_interval": cluster_interval(pair_pass),
        "interval_method": INTERVAL_METHOD,
        "native_quality_pass_for_every_pair": all(pair["native_pair_pass"] for pair in pairs),
        "prompt_level_not_process_level_inference": True,
        "production_performance_claimed": False}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "pairs"}, indent=2))
    for pair in pairs:
        print(pair["topic"], pair["native_agreement"], pair["plan"]["admitted_layers"],
              pair["plan"]["allocated_layer_eta"])
    return result


def refresh_recorded_intervals(root: Path, out: Path) -> dict:
    result = json.loads(out.read_text())
    cluster_means = [statistics.fmean(pair["native_agreement"]) for pair in result["pairs"]]
    pair_pass = [float(pair["native_pair_pass"]) for pair in result["pairs"]]
    result["mean_native_agreement_cluster_95_interval"] = interval(cluster_means)
    result["pair_pass_cluster_95_interval"] = interval(pair_pass)
    result["interval_method"] = INTERVAL_METHOD
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout_dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--refresh_intervals_only", action="store_true")
    args = parser.parse_args()
    if args.refresh_intervals_only:
        refresh_recorded_intervals(Path(args.holdout_dir), Path(args.out))
    else:
        run(Path(args.holdout_dir), Path(args.out))


if __name__ == "__main__":
    main()
