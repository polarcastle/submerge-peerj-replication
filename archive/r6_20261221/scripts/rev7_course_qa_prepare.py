#!/usr/bin/env python
"""Freeze a CourseQA dataset from reviewed source JSONL records."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.workloads.course_qa import CONTEXT_POLICIES, read_jsonl, write_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", required=True,
                        help="directory containing documents.jsonl, questions.jsonl and reviews.jsonl")
    parser.add_argument("--model", required=True, help="tokenizer matching the formal generation model")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context_policy", default="question_centered", choices=CONTEXT_POLICIES)
    parser.add_argument("--formal", action="store_true",
                        help="enforce all course, source, document-count and two-reviewer gates")
    args = parser.parse_args()
    source = Path(args.source_dir)
    documents = read_jsonl(source / "documents.jsonl")
    questions = read_jsonl(source / "questions.jsonl")
    reviews_path = source / "reviews.jsonl"
    reviews = read_jsonl(reviews_path) if reviews_path.is_file() else []
    if args.formal and not reviews_path.is_file():
        raise SystemExit("formal CourseQA requires reviews.jsonl")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    stats = write_dataset(documents, questions, reviews, tokenizer, args.out_dir,
                          seed=args.seed, formal=args.formal, context_policy=args.context_policy)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
