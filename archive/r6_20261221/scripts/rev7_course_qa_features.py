#!/usr/bin/env python
"""Extract CourseQA pair criteria or cohort replay features with explicit test guards."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.criterion_runner import CriterionRunner, compute_embedding_cache
from submerge.eval.course_qa_quality import select_quality_cohorts
from submerge.eval.hardmerge_runner import RequestFeatureStore, load_hardmerge
from submerge.eval.harness import load_model

SPLITS = ("development", "calibration", "validation", "test", "external")


def select_pairs(pairs: list[dict], split: str, *, all_pairs: bool,
                 pairs_per_type: int | None, pair_ids: set[str] | None,
                 include_isolation: bool) -> list[dict]:
    eligible = [pair for pair in pairs if pair["split"] == split
                and (include_isolation or pair["evaluation_scope"] != "isolation_only")]
    if pair_ids is not None:
        by_id = {pair["pair_id"]: pair for pair in eligible}
        missing = pair_ids - set(by_id)
        if missing:
            raise ValueError(f"missing or ineligible pair IDs: {sorted(missing)}")
        return [by_id[pair_id] for pair_id in sorted(pair_ids)]
    if all_pairs:
        return eligible
    if pairs_per_type is None:
        raise ValueError("set --all_pairs, --pairs_per_type or --pair_ids")
    counts = Counter()
    selected = []
    for pair in eligible:
        if counts[pair["pair_type"]] < pairs_per_type:
            selected.append(pair)
            counts[pair["pair_type"]] += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--selection", required=True, choices=("pairs", "cohorts"))
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--all_pairs", action="store_true")
    parser.add_argument("--pairs_per_type", type=int, default=None)
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--cohort_ids", default=None)
    parser.add_argument("--max_cohorts", type=int, default=None)
    parser.add_argument("--include_isolation", action="store_true")
    parser.add_argument("--without_embeddings", action="store_true")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--frozen_thresholds", default=None)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    dataset_protocol = json.loads((Path(args.dataset) / "protocol.json").read_text())
    if args.formal and dataset_protocol.get("status") != "formal_dataset_frozen":
        raise SystemExit("formal features require a reviewed formal dataset")
    if args.formal and (args.max_cohorts is not None or args.pair_ids or args.cohort_ids):
        raise SystemExit("formal features cannot use smoke selection")
    if args.split in ("test", "external"):
        if not args.allow_test or not args.frozen_thresholds:
            raise SystemExit("test/external features require --allow_test and --frozen_thresholds")
        if not Path(args.frozen_thresholds).is_file():
            raise SystemExit("frozen threshold file does not exist")
    requests, pairs = load_hardmerge(args.dataset)
    pair_ids = set(args.pair_ids.split(",")) if args.pair_ids else None
    cohort_ids = set(args.cohort_ids.split(",")) if args.cohort_ids else None
    if args.selection == "pairs":
        selected_pairs = select_pairs(pairs, args.split, all_pairs=args.all_pairs,
                                      pairs_per_type=args.pairs_per_type, pair_ids=pair_ids,
                                      include_isolation=args.include_isolation)
        selected_requests = [requests[request_id] for pair in selected_pairs
                             for request_id in (pair["request_id_a"], pair["request_id_b"])]
        selected_ids = [pair["pair_id"] for pair in selected_pairs]
    else:
        _, cohorts, _ = select_quality_cohorts(
            args.dataset, args.split, selection="all_cohorts", cohort_ids=cohort_ids,
            max_cohorts=args.max_cohorts)
        selected_pairs = []
        selected_requests = [requests[request_id] for cohort in cohorts
                             for request_id in cohort["request_ids"]]
        selected_ids = [cohort["cohort_id"] for cohort in cohorts]
    if not selected_requests:
        raise SystemExit("no CourseQA features selected")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(args.model)
    keep_raw = args.selection == "pairs"
    store = RequestFeatureStore(model, tokenizer, out / "feature_cache", rank=args.rank,
                                max_tokens=args.max_tokens, keep_raw_keys=keep_raw,
                                persist_raw_keys=False, experiment_id=f"CourseQA_{args.selection}")
    if args.selection == "pairs":
        embeddings = None if args.without_embeddings else compute_embedding_cache(
            selected_requests, out / "embeddings.pt")
        runner = CriterionRunner(store, requests, out / "predictions.jsonl", embeddings=embeddings,
                                 feature_log=out / "feature_extraction.jsonl")
        runner.run(selected_pairs)
    else:
        features = store.extract(selected_requests, log_path=out / "feature_extraction.jsonl")
        for request_id, feature in features.items():
            if feature["input_length"] != requests[request_id]["input_length"]:
                raise ValueError(f"feature extraction truncated {request_id}")
    extraction = []
    log_path = out / "feature_extraction.jsonl"
    if log_path.exists():
        extraction = [json.loads(line) for line in log_path.open() if line.strip()]
    summary = {
        "status": f"course_qa_{args.selection}_features_complete",
        "model": args.model, "dataset": args.dataset, "split": args.split,
        "selection": args.selection, "selected_ids": selected_ids,
        "n_selected": len(selected_ids),
        "n_unique_requests": len({request["request_id"] for request in selected_requests}),
        "rank": args.rank, "max_tokens": args.max_tokens,
        "raw_keys_persisted": False, "labels_ready": False,
        "n_prefill_feature_calls": len(extraction),
        "total_prefill_feature_ms": sum(row["prefill_feature_ms"] for row in extraction),
        "max_peak_memory_mib": max((row["peak_memory_mib"] for row in extraction), default=0.0),
        "feature_cache_bytes": sum(path.stat().st_size for path in (out / "feature_cache").glob("*.pt")),
        "frozen_thresholds_sha256": hashlib.sha256(Path(args.frozen_thresholds).read_bytes()).hexdigest()
            if args.frozen_thresholds else None,
        "formal_test_started": args.split in ("test", "external"),
        "test_tuning_allowed": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
