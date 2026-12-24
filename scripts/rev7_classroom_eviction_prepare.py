#!/usr/bin/env python
"""Freeze token-identical classroom prompts with intervening unrelated lessons."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import chat_token_ids
from scripts.rev7_vllm_server_bench import _prompts


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(model: str, out: Path, n_fillers: int) -> dict:
    if n_fillers < 2:
        raise ValueError("natural eviction smoke needs at least two unrelated lessons")
    if out.exists():
        raise FileExistsError(f"refuse to overwrite eviction workload: {out}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model)
    target = _prompts("classroom", 2)
    texts = [target[0]]
    for index in range(n_fillers):
        document = (f"Unrelated lesson {index} discusses topic-{index}. "
                    f"Its unique course identifier is course-{index}. ") * 64
        texts.append(f"Read this unrelated lesson and identify its identifier.\n\n{document}"
                     f"\n\nQuestion: Which course identifier is assigned?")
    texts.append(target[1])
    rows = []
    for index, text in enumerate(texts):
        ids = chat_token_ids(tokenizer, text)
        rows.append({
            "request_id": "target_cold" if index == 0 else
                "target_warm" if index == len(texts) - 1 else f"unrelated_{index - 1}",
            "phase": "warmup" if index == 0 else "measurement",
            "expected_path": "prefix_only",
            "prompt_token_ids": ids,
            "prompt_tokens": len(ids),
            "prompt_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
            "role": "target_cold" if index == 0 else
                "target_after_unrelated_lessons" if index == len(texts) - 1 else "eviction_filler",
        })
    target_cold = rows[0]["prompt_token_ids"]
    target_warm = rows[-1]["prompt_token_ids"]
    common = 0
    for left, right in zip(target_cold, target_warm):
        if left != right:
            break
        common += 1
    if common < 576 or len({row["prompt_sha256"] for row in rows}) != len(rows):
        raise AssertionError("eviction workload lacks a long shared target or unique requests")
    _write_jsonl(out, rows)
    return {
        "status": "classroom_eviction_workload_frozen",
        "n_rows": len(rows), "n_warmup": 1, "n_measurement": len(rows) - 1,
        "n_fillers": n_fillers, "target_common_prefix_tokens": common,
        "prompt_tokens": [row["prompt_tokens"] for row in rows],
        "workload_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "scope": "synthetic scheduling smoke; not teacher-reviewed classroom data",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_fillers", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(prepare(args.model, Path(args.out), args.n_fillers), indent=2))


if __name__ == "__main__":
    main()
