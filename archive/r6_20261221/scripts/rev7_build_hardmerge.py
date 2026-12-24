#!/usr/bin/env python
"""构造 rev7 HardMerge；--smoke 使用独立小目录，不触碰正式负载。"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import MODEL_PATH
from submerge.workloads.hardmerge import (build_pairs, load_documents, split_documents,
                                          validate_dataset, write_dataset)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--n_docs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_chars", type=int, default=2000)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = Path(args.out_dir or ("results_rev7/hardmerge_smoke" if args.smoke
                                else "results_rev7/hardmerge"))
    if not out.is_absolute():
        out = ROOT / out
    if (out / "requests.jsonl").exists() and not args.overwrite:
        raise SystemExit(f"dataset already exists: {out}; use --overwrite to regenerate this rev7 directory")

    docs, load_stats = load_documents(args.tasks, args.min_chars, ROOT / "data/hf_cache")
    if args.smoke and args.n_docs is None:
        args.n_docs = 12
    if args.n_docs is not None:
        grouped = {}
        for doc in docs:
            grouped.setdefault(doc["source_group_id"], doc)
        candidates = sorted(grouped.values(), key=lambda d: d["source_doc_id"])
        import random
        random.Random(args.seed).shuffle(candidates)
        docs = candidates[:args.n_docs]
    split_map = split_documents(docs, args.seed)
    docs = [split_map[d["source_doc_id"]] for d in docs]

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    requests, pairs = build_pairs(docs, tokenizer=tokenizer, seed=args.seed)
    validate_dataset(requests, pairs)
    stats = write_dataset(requests, pairs, load_stats, out, args.seed)
    stats["mode"] = "smoke" if args.smoke else "formal_candidates"
    stats["labels_complete"] = False
    (out / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(out), "n_documents": len(docs),
                      "n_requests": len(requests), "n_pairs": len(pairs),
                      "n_labels_pending": stats["n_labels_pending"],
                      "by_split_and_type": stats["pairs_by_split_and_type"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
