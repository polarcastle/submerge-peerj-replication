#!/usr/bin/env python
"""将授权、脱敏的本地 JSONL trace 分解为可复用类型。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.serving.replay import TraceReplayAnalyzer, analyses_to_dicts
from submerge.serving.schema import PromptEnvelope


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL；每行符合 PromptEnvelope schema")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--shingle_width", type=int, default=16)
    parser.add_argument("--shingle_step", type=int, default=16)
    parser.add_argument("--content_overlap_threshold", type=float, default=0.5)
    parser.add_argument("--context_similarity_threshold", type=float, default=0.85)
    parser.add_argument("--question_similarity_threshold", type=float, default=0.9)
    args = parser.parse_args()

    requests = []
    with Path(args.input).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                requests.append(PromptEnvelope.from_dict(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"invalid trace record at line {line_number}: {exc}") from exc
    analyzer = TraceReplayAnalyzer(
        block_size=args.block_size, shingle_width=args.shingle_width,
        shingle_step=args.shingle_step,
        content_overlap_threshold=args.content_overlap_threshold,
        context_similarity_threshold=args.context_similarity_threshold,
        question_similarity_threshold=args.question_similarity_threshold)
    summary, rows = analyzer.analyze(requests)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    with (out / "requests.jsonl").open("w", encoding="utf-8") as target:
        for row in analyses_to_dicts(rows):
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
