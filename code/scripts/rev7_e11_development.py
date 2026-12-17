#!/usr/bin/env python
"""rev7 E11 组件化特征运行；test 需 --allow_test 且已有冻结阈值。"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.analysis.criterion_metrics import source_group_clusters
from submerge.constants import MODEL_PATH
from submerge.eval.criterion_runner import CriterionRunner, compute_embedding_cache
from submerge.eval.hardmerge_runner import RequestFeatureStore, load_hardmerge
from submerge.eval.harness import load_model


def select_pairs(pairs: list[dict], split: str, pairs_per_type: int | None,
                 all_pairs: bool) -> list[dict]:
    eligible = [p for p in pairs if p["split"] == split
                and p["pair_type"] != "H9" and p["evaluation_scope"] != "isolation_only"]
    if all_pairs:
        return eligible
    if pairs_per_type is None:
        raise ValueError("set --pairs_per_type or --all_pairs")
    counts = Counter()
    selected = []
    for pair in eligible:
        if counts[pair["pair_type"]] < pairs_per_type:
            selected.append(pair)
            counts[pair["pair_type"]] += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="results_rev7/hardmerge")
    parser.add_argument("--out_dir", default="results_rev7/e11_development")
    parser.add_argument("--split", default="development", choices=["development", "calibration", "test"])
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--pairs_per_type", type=int, default=12)
    parser.add_argument("--all_pairs", action="store_true")
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--without_embeddings", action="store_true")
    args = parser.parse_args()
    if args.split == "test":
        if not args.allow_test:
            raise SystemExit("test requires --allow_test")
        frozen = ROOT / "results_rev7/e11_calibration/evaluation_on_development/frozen_thresholds.json"
        protocol = Path(args.dataset) / "label_protocol_frozen.json"
        if not frozen.is_file() or not protocol.is_file():
            raise SystemExit("test requires frozen calibration thresholds and label protocol")
    requests, pairs = load_hardmerge(args.dataset)
    selected = select_pairs(pairs, args.split, args.pairs_per_type, args.all_pairs)
    if not selected:
        raise SystemExit("no development pairs selected")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected_requests = [requests[x] for p in selected for x in (p["request_id_a"], p["request_id_b"])]
    model, tokenizer = load_model(MODEL_PATH)
    embeddings = None if args.without_embeddings else compute_embedding_cache(
        selected_requests, out / "embeddings.pt")
    store = RequestFeatureStore(model, tokenizer, out / "feature_cache", rank=args.rank,
                                max_tokens=args.max_tokens, keep_raw_keys=True,
                                persist_raw_keys=False, experiment_id="E11_development")
    runner = CriterionRunner(store, requests, out / "predictions.jsonl", embeddings=embeddings,
                             feature_log=out / "feature_extraction.jsonl")
    written = runner.run(selected)
    selected_ids = {p["pair_id"] for p in selected}
    records = []
    for line in (out / "predictions.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["pair_id"] in selected_ids \
                and rec["criterion_config_hash"] == runner.criterion_config_hash:
            records.append(rec)
    by_type = defaultdict(list)
    for rec in records:
        if rec["status"] == "features_ok":
            by_type[rec["pair_type"]].append(rec)
    extraction_log = out / "feature_extraction.jsonl"
    extraction = [json.loads(line) for line in extraction_log.open(encoding="utf-8")] \
        if extraction_log.exists() else []
    summary = {
        "status": f"{args.split}_features_complete_labels_pending",
        "split": args.split, "test_untouched": args.split != "test",
        "selection": {"all_pairs": args.all_pairs, "pairs_per_type": args.pairs_per_type},
        "n_selected_pairs": len(selected), "n_records": len(records), "n_new_records": len(written),
        "n_source_components": len(set(source_group_clusters(selected).values())),
        "n_unique_requests": len({x for p in selected for x in (p["request_id_a"], p["request_id_b"])}),
        "n_invalid_pairs": sum(r["status"] != "features_ok" for r in records),
        "invalid_pair_ids": [r["pair_id"] for r in records if r["status"] != "features_ok"],
        "raw_means_by_type": {kind: {
            "n": len(rows),
            "similarity": sum(r["similarity"] for r in rows) / len(rows),
            "projection_residual": sum(r["projection_residual"] for r in rows) / len(rows),
            "aligned_key_cosine": sum(r["aligned_key_cosine"] for r in rows) / len(rows),
            "embedding_prompt": (sum(r["embedding_prompt"] for r in rows) / len(rows)
                                 if rows[0]["embedding_prompt"] is not None else None),
            "embedding_question": (sum(r["embedding_question"] for r in rows) / len(rows)
                                   if rows[0]["embedding_question"] is not None else None),
        } for kind, rows in by_type.items()},
        "measured_cost": {
            "n_prefill_feature_calls": len(extraction),
            "total_prefill_feature_ms": sum(r["prefill_feature_ms"] for r in extraction),
            "max_peak_memory_mib": max((r["peak_memory_mib"] for r in extraction), default=0.0),
            "raw_keys_persisted": False,
            "feature_cache_bytes": sum(p.stat().st_size for p in (out / "feature_cache").glob("*.pt")),
        },
        "criterion_config_hash": runner.criterion_config_hash,
        "labels_ready": False,
        "formal_test_started": args.split == "test",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps({"status": summary["status"], "n_records": len(records),
                      "n_invalid_pairs": summary["n_invalid_pairs"],
                      "measured_cost": summary["measured_cost"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
