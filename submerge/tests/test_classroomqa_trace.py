import json
from pathlib import Path

from scripts.rev7_classroom_quality import score
from scripts.rev7_classroomqa_trace import build_trace


class _Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": list(range(len(messages[0]["content"])))}


def test_classroom_trace_covers_preload_hit_eviction_faq_and_fallback(tmp_path: Path):
    rows = []
    for doc in range(2):
        for question in range(4):
            prompt = f"document-{doc}-question-{question}"
            rows.append({
                "request_id": f"d{doc}_q{question}",
                "source_doc_id": f"doc_{doc}",
                "tenant_id": "tenant_public",
                "system_scope_id": "course_scope",
                "context_hash": f"context_{doc}",
                "input_length": len(prompt),
                "prompt_text": prompt,
                "question_text": f"question-{doc}-{question}",
                "gold_answers": [f"answer-{doc}-{question}"],
                "construction": {"variant": "prefix", "length_target": 2048,
                                 "course_id": f"course_{doc}"},
            })
    (tmp_path / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    trace, metadata = build_trace(tmp_path, _Tokenizer(), 2048, 2)
    assert metadata["status"] == "draft_requires_teacher_and_second_review"
    assert metadata["natural_student_trace"] is False
    assert trace[0]["role"] == "teacher_preload_course_prefix"
    assert trace[1]["role"] == "gpu_shared_lecture_question"
    assert any(row["role"] == "course_prefix_after_eviction" for row in trace)
    assert trace[1]["prompt_sha256"] == trace[-2]["prompt_sha256"]
    expected_lengths = {row["request_id"]: row["input_length"] for row in rows}
    assert all(row["prompt_tokens"] == expected_lengths[row["request_id"]] for row in trace)


def test_classroom_quality_scores_all_measured_answers(tmp_path: Path):
    arm = tmp_path / "trace_prefix"
    arm.mkdir()
    rows = []
    for index in range(7):
        answer = "photosynthesis" if index == 0 else "the derivative is 2x"
        rows.append({
            "request_id": f"measurement_00_{index:03d}", "status": "ok",
            "text": answer if index < 6 else "unrelated answer",
            "workload": {"role": "gpu_shared_lecture_question",
                         "question_text": f"question {index}",
                         "gold_answers": [answer]},
        })
    (arm / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = score(tmp_path, "trace_prefix")
    assert result["n_requests"] == 7
    assert result["exact_answer_match_rate"] == 6 / 7
    assert 0 < result["mean_answer_token_f1"] < 1
    assert result["formal_quality_gate_pass"] is False
