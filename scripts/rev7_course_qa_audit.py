#!/usr/bin/env python
"""Audit a frozen CourseQA dataset independently of model outputs."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import (HardMergeRequest, chat_token_ids, read_jsonl,
                                          validate_dataset, validate_sources)


def audit_dataset(dataset: Path, out: Path, model: str | None = None) -> dict:
    documents = read_jsonl(dataset / "documents.jsonl")
    questions = read_jsonl(dataset / "questions.jsonl")
    reviews = read_jsonl(dataset / "reviews.jsonl")
    request_rows = read_jsonl(dataset / "requests.jsonl")
    requests = [HardMergeRequest(**row) for row in request_rows]
    pairs = read_jsonl(dataset / "pairs.jsonl")
    cohorts = read_jsonl(dataset / "cohorts.jsonl")
    workload = read_jsonl(dataset / "workload.jsonl")
    protocol_bytes = (dataset / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    formal = protocol["status"] == "formal_dataset_frozen"
    source_stats = validate_sources(documents, questions, reviews, formal=formal)
    validate_dataset(requests, pairs, cohorts)
    config_hash = protocol["config_hash"]
    if json.loads((dataset / "source_split.json").read_text())["config_hash"] != config_hash \
            or any(pair["config_hash"] != config_hash for pair in pairs):
        raise ValueError("dataset config hash mismatch")
    documents_by_id = {document["document_id"]: document for document in documents}
    questions_by_id = {question["question_id"]: question for question in questions}
    evidence_checks = 0
    for request in requests:
        if hashlib.sha256(request.prompt_text.encode()).hexdigest() != request.construction["prompt_sha256"]:
            raise ValueError(f"prompt hash mismatch: {request.request_id}")
        question = questions_by_id[request.construction["question_id"]]
        if question["question"] not in request.prompt_text:
            raise ValueError(f"question missing from prompt: {request.request_id}")
        context_policy = request.construction.get("context_policy", "question_centered")
        if context_policy != protocol.get("context_policy", "question_centered"):
            raise ValueError(f"request context policy mismatch: {request.request_id}")
        evidence_questions = [questions_by_id[question_id] for question_id in
                              request.construction.get("context_question_ids", [question["question_id"]])]
        for evidence_question in evidence_questions:
            spans = evidence_question["evidence_spans"]
            if isinstance(spans, dict):
                spans = [dict(span, document_id=document_id) for document_id, values in spans.items()
                         for span in values]
            for span in spans:
                document_id = span.get("document_id", evidence_question["document_id"])
                text = documents_by_id[document_id]["text"]
                evidence = text[int(span["start"]):int(span["end"])]
                if not evidence or evidence not in request.prompt_text:
                    raise ValueError(f"answer evidence lost from {request.request_id}")
                evidence_checks += 1
    primary = [row for row in workload if row["role"] == "primary"]
    counts = Counter(row["split"] for row in primary)
    if len({(row["split"], row["question_id"]) for row in primary}) != len(primary):
        raise ValueError("primary workload repeats a question within a split")
    if set(counts) != set(source_stats["course_splits"].values()):
        raise ValueError("primary workload misses a course split")
    tokenizer = None
    if model:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model)
        for request in requests:
            ids = chat_token_ids(tokenizer, request.prompt_text)
            if len(ids) != request.input_length \
                    or len(ids) > request.construction["length_target"]:
                raise ValueError(f"token audit mismatch: {request.request_id}")
    result = {"status": "course_qa_dataset_audit_pass", "formal": formal,
              "formal_claim_allowed": formal, "config_hash": config_hash,
              "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
              "n_courses": source_stats["n_courses"], "n_documents": len(documents),
              "n_questions": len(questions), "n_requests": len(requests),
              "n_pairs": len(pairs), "n_cohorts": len(cohorts),
              "n_primary_requests": len(primary), "primary_by_split": dict(sorted(counts.items())),
              "n_evidence_checks": evidence_checks, "tokenizer_model": model,
              "test_tuning_allowed": False}
    if out.exists():
        raise FileExistsError("refuse to overwrite CourseQA audit")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(audit_dataset(Path(args.dataset), Path(args.out), args.model),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
