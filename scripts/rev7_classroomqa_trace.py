#!/usr/bin/env python
"""Build a draft classroom KV-reuse trace from a frozen CourseQA dataset."""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import chat_token_ids, read_jsonl


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_trace(dataset: Path, tokenizer, length_target: int, n_courses: int) -> tuple[list[dict], dict]:
    requests = read_jsonl(dataset / "requests.jsonl")
    eligible = [row for row in requests
                if row["construction"].get("variant") == "prefix"
                and row["construction"].get("length_target") == length_target]
    grouped = defaultdict(list)
    for row in eligible:
        grouped[row["source_doc_id"]].append(row)
    documents = sorted(grouped)
    if len(documents) < n_courses or n_courses < 2:
        raise ValueError("classroom trace needs at least two source documents")
    if any(len(grouped[item]) < 4 for item in documents[:n_courses]):
        raise ValueError("each trace source needs at least four prefix questions")
    selected = []
    primary = sorted(grouped[documents[0]], key=lambda row: row["request_id"])
    selected.append((primary[0], "warmup", "teacher_preload_course_prefix"))
    selected.append((primary[1], "measurement", "gpu_shared_lecture_question"))
    for document_id in documents[1:n_courses]:
        other = sorted(grouped[document_id], key=lambda row: row["request_id"])
        selected.append((other[0], "measurement", "unrelated_course_cache_pressure"))
    selected.append((primary[2], "measurement", "course_prefix_after_eviction"))
    selected.append((primary[1], "measurement", "repeated_faq_exact_prompt"))
    selected.append((primary[3], "measurement", "new_question_same_course"))
    rows = []
    for request, phase, scenario in selected:
        ids = chat_token_ids(tokenizer, request["prompt_text"])
        if len(ids) != request["input_length"]:
            raise ValueError(f"token count differs for {request['request_id']}")
        rows.append({
            "request_id": request["request_id"], "phase": phase,
            "expected_path": "prefix_only", "prompt_token_ids": ids,
            "prompt_tokens": len(ids),
            "prompt_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
            "role": scenario, "course_id": request["construction"]["course_id"],
            "source_doc_id": request["source_doc_id"],
            "context_sha256": request["context_hash"],
            "tenant_id": request["tenant_id"], "system_scope_id": request["system_scope_id"],
            "question_text": request["question_text"],
            "gold_answers": request["gold_answers"],
            "numeric_tolerance": request["construction"].get("numeric_tolerance", 0.0),
        })
    metadata = {
        "status": "draft_requires_teacher_and_second_review",
        "version": "classroomqa_draft_v2",
        "length_target": length_target,
        "n_rows": len(rows),
        "n_warmup": sum(row["phase"] == "warmup" for row in rows),
        "n_measurement": sum(row["phase"] == "measurement" for row in rows),
        "n_source_courses": n_courses,
        "scenario_counts": {name: sum(row["role"] == name for row in rows)
                            for name in sorted({row["role"] for row in rows})},
        "natural_student_trace": False,
        "teacher_materials_supplied": False,
        "formal_review_gate_pass": False,
        "scope": "existing synthetic CourseQA templates adapted to a classroom cache-reuse trace",
    }
    return rows, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--length_target", type=int, default=2048)
    parser.add_argument("--n_courses", type=int, default=4)
    args = parser.parse_args()
    dataset = Path(args.dataset)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refuse to overwrite non-empty ClassroomQA output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows, metadata = build_trace(dataset, tokenizer, args.length_target, args.n_courses)
    requests_path = dataset / "requests.jsonl"
    stats_path = dataset / "dataset_stats.json"
    metadata["source"] = {
        "dataset": str(dataset),
        "requests_sha256": hashlib.sha256(requests_path.read_bytes()).hexdigest(),
        "dataset_stats_sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest(),
        "model": args.model,
    }
    _write_jsonl(out / "trace.jsonl", rows)
    metadata["trace_sha256"] = hashlib.sha256((out / "trace.jsonl").read_bytes()).hexdigest()
    (out / "scenario.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
