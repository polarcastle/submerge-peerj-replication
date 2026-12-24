#!/usr/bin/env python
"""Score actual ClassroomQA draft outputs against their preserved reference answers."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.eta_sweep import token_f1


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def score(root: Path, arm: str) -> dict:
    rows = [json.loads(line) for line in (root / arm / "records.jsonl").read_text().splitlines()
            if line.strip()]
    if len(rows) != 7:
        raise ValueError(f"expected seven measurement rows, got {len(rows)}")
    results = []
    for row in rows:
        workload = row.get("workload", {})
        answers = workload.get("gold_answers") or []
        if row["status"] != "ok" or not answers or not workload.get("question_text"):
            raise ValueError(f"missing quality fields or failed request: {row['request_id']}")
        text = row["text"]
        score = max(token_f1(text, answer) for answer in answers)
        exact = any(_normalized(text) == _normalized(answer) for answer in answers)
        results.append({"request_id": row["request_id"], "scenario": workload["role"],
                        "question": workload["question_text"], "answers": answers,
                        "output_text": text, "answer_token_f1": score,
                        "exact_answer_match": exact})
    by_scenario = defaultdict(list)
    for row in results:
        by_scenario[row["scenario"]].append(row["answer_token_f1"])
    return {
        "status": "classroom_trace_quality_scored",
        "arm": arm, "n_requests": len(results),
        "mean_answer_token_f1": sum(row["answer_token_f1"] for row in results) / len(results),
        "min_answer_token_f1": min(row["answer_token_f1"] for row in results),
        "exact_answer_match_rate": sum(row["exact_answer_match"] for row in results) / len(results),
        "scenario_mean_token_f1": {key: sum(values) / len(values)
                                   for key, values in sorted(by_scenario.items())},
        "records": results,
        "scope": "synthetic reference-answer token overlap; no teacher review or natural classroom-quality claim",
        "formal_quality_gate_pass": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = score(Path(args.root), args.arm)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite quality audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
