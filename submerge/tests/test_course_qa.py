import hashlib
import json
import re

import pytest

from submerge.workloads.course_qa import (COURSE_SPLITS, LENGTH_TARGETS, build_requests_and_pairs, evidence_window,
                                          make_request, read_jsonl, validate_dataset, validate_sources,
                                          write_dataset)


class DummyTokenizer:
    @staticmethod
    def _ids(text):
        return [int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "little")
                for word in re.findall(r"\S+", text)]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        matches = list(re.finditer(r"\S+", text))
        return {"input_ids": self._ids(text),
                "offset_mapping": [match.span() for match in matches]}

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["enable_thinking"] is False
        content = messages[0]["content"]
        return {"input_ids": self._ids(content) + [1001, 1002, 1003, 1004]}


def _sources(n_docs=2, n_questions=2):
    documents, questions, reviews = [], [], []
    for split_index, split in enumerate(COURSE_SPLITS):
        course_id = f"course_{split}"
        for doc_index in range(n_docs):
            document_id = f"{split}_doc_{doc_index}"
            value = 40 + split_index * 10 + doc_index
            text = (f"Chapter one introduces the course. The recorded value is {value}. "
                    "Students must use the supplied material.\n\n"
                    "Chapter two compares the result with a worked example and records its limitations.")
            documents.append({
                "document_id": document_id, "course_id": course_id, "split": split,
                "chapter_id": f"chapter_{doc_index // 2}", "text": text,
                "source_url": f"https://example.org/{document_id}", "license": "CC BY-SA 4.0",
                "source_revision": f"revision-{split_index}-{doc_index}",
            })
            evidence = text.index(f"The recorded value is {value}.")
            for question_index in range(n_questions):
                question_id = f"{split}_q_{doc_index}_{question_index}"
                question = ("What is the recorded value?" if question_index == 0
                            else "Which numeric result does the course material report?")
                questions.append({
                    "question_id": question_id, "document_id": document_id,
                    "question": question, "answers": [str(value)],
                    "question_type": "fact", "difficulty": "basic",
                    "evidence_spans": [{"start": evidence, "end": evidence + len(f"The recorded value is {value}.")}],
                    "source_type": "textbook",
                })
                for reviewer, role in (("teacher_a", "teacher"), ("ta_b", "ta")):
                    reviews.append({"question_id": question_id, "reviewer_id": reviewer,
                                    "reviewer_role": role, "status": "approved", "answerable": True})
    return documents, questions, reviews


def test_evidence_window_preserves_spans_and_rejects_impossible_budget():
    tokenizer = DummyTokenizer()
    words = [f"word{index}" for index in range(100)]
    text = " ".join(words)
    start = text.index("word50")
    spans = [{"start": start, "end": start + len("word50")}]
    for position in ("start", "center", "end"):
        excerpt, meta = evidence_window(text, spans, 20, tokenizer, position=position)
        assert "word50" in excerpt
        assert meta["evidence_token_span"] == [50, 51]
        assert meta["token_span"][1] - meta["token_span"][0] == 20
    far = text.index("word90")
    with pytest.raises(ValueError, match="evidence exceeds"):
        evidence_window(text, spans + [{"start": far, "end": far + 6}], 20, tokenizer)


def test_long_requests_preserve_evidence_and_make_effective_variants():
    tokenizer = DummyTokenizer()
    paragraphs = []
    evidence = ""
    for paragraph in range(6):
        words = [f"p{paragraph}w{index}" for index in range(500)]
        if paragraph == 3:
            words[200:202] = ["answer-marker", "314"]
            evidence = "answer-marker 314"
        paragraphs.append(" ".join(words))
    text = "\n\n".join(paragraphs)
    start = text.index(evidence)
    document = {"document_id": "long", "course_id": "course_development", "split": "development",
                "chapter_id": "chapter", "text": text, "source_url": "https://example.org/long",
                "license": "CC BY 4.0", "source_revision": "v1", "source_group_id": "group_long"}
    question = {"question_id": "long_q", "document_id": "long", "question": "What value follows the marker?",
                "answers": ["314"], "question_type": "fact", "difficulty": "basic",
                "evidence_spans": [{"start": start, "end": start + len(evidence)}], "source_type": "textbook"}
    base = make_request(question, {"long": document}, tokenizer, 2048)
    lead = make_request(question, {"long": document}, tokenizer, 2048, variant="lead")
    shift = make_request(question, {"long": document}, tokenizer, 2048, variant="shift")
    for request in (base, lead, shift):
        assert request.input_length <= 2048
        assert "answer-marker 314" in request.prompt_text
        assert request.construction["answerability"] == "evidence_preserved_by_offsets"
    assert lead.prompt_text != base.prompt_text
    assert shift.prompt_text != base.prompt_text
    assert shift.construction["window"]["post_window_edit"]["operation"] == "paragraph_rotation"


def test_shared_document_window_aligns_context_without_repeating_questions(tmp_path):
    words = [f"word{index}" for index in range(4000)]
    markers = ("alpha-result 314", "omega-result 2718")
    positions = (20, 1800)
    for position, marker in zip(positions, markers):
        words[position:position + 2] = marker.split()
    text = " ".join(words)
    document = {"document_id": "shared", "course_id": "course_development", "split": "development",
                "chapter_id": "chapter", "text": text, "source_url": "https://example.org/shared",
                "license": "CC BY 4.0", "source_revision": "v1"}
    questions = []
    for index, marker in enumerate(markers):
        start = text.index(marker)
        questions.append({"question_id": f"q_{index}", "document_id": "shared",
                          "question": f"Which number follows {marker.split()[0]}?",
                          "answers": [marker.split()[1]], "question_type": "fact", "difficulty": "basic",
                          "evidence_spans": [{"start": start, "end": start + len(marker)}],
                          "source_type": "textbook"})
    write_dataset([document], questions, [], DummyTokenizer(), tmp_path / "question")
    write_dataset([dict(document)], [dict(row) for row in questions], [], DummyTokenizer(),
                  tmp_path / "shared", context_policy="shared_document")
    centered = {row["request_id"]: row for row in read_jsonl(tmp_path / "question/requests.jsonl")}
    shared = {row["request_id"]: row for row in read_jsonl(tmp_path / "shared/requests.jsonl")}
    assert centered["cq_q_0_l2048_prefix"]["context_hash"] != centered["cq_q_1_l2048_prefix"]["context_hash"]
    first, second = shared["cq_q_0_l2048_prefix"], shared["cq_q_1_l2048_prefix"]
    assert first["context_hash"] == second["context_hash"]
    assert first["prompt_text"] != second["prompt_text"]
    assert first["construction"]["context_question_ids"] == ["q_0", "q_1"]
    for request in (first, second):
        assert all(marker in request["prompt_text"] for marker in markers)
    pairs = read_jsonl(tmp_path / "shared/pairs.jsonl")
    pair = next(row for row in pairs if row["pair_type"] == "C1_same_document")
    assert pair["identical_context"] is True and pair["identical_prompt"] is False
    stats = json.loads((tmp_path / "shared/dataset_stats.json").read_text())
    assert stats["context_policy"] == "shared_document" and stats["shared_context_groups"] == len(LENGTH_TARGETS)
    from scripts.rev7_course_qa_audit import audit_dataset
    audit = audit_dataset(tmp_path / "shared", tmp_path / "shared_audit.json")
    assert audit["status"] == "course_qa_dataset_audit_pass"
    assert audit["n_evidence_checks"] == 2 * len(shared)


def test_shared_document_group4_has_one_context_and_distinct_questions(tmp_path):
    documents, questions, reviews = _sources(n_docs=1, n_questions=4)
    for question in questions:
        question["question"] += f" Focus on study item {question['question_id']}."
    write_dataset(documents, questions, reviews, DummyTokenizer(), tmp_path / "shared4",
                  context_policy="shared_document")
    requests = {row["request_id"]: row for row in read_jsonl(tmp_path / "shared4/requests.jsonl")}
    cohorts = [row for row in read_jsonl(tmp_path / "shared4/cohorts.jsonl")
               if row["group_size"] == 4 and row["scenario"] == "same_student_burst"]
    assert len(cohorts) == len(COURSE_SPLITS) * len(LENGTH_TARGETS)
    for cohort in cohorts:
        members = [requests[request_id] for request_id in cohort["request_ids"]]
        assert len({row["context_hash"] for row in members}) == 1
        assert len({row["prompt_text"] for row in members}) == 4


def test_dataset_is_deterministic_isolated_and_hardmerge_compatible(tmp_path):
    documents, questions, reviews = _sources()
    first = write_dataset(documents, questions, reviews, DummyTokenizer(), tmp_path / "a")
    second = write_dataset(*_sources(), DummyTokenizer(), tmp_path / "b")
    assert first == second
    for name in ("documents.jsonl", "questions.jsonl", "reviews.jsonl", "requests.jsonl",
                 "pairs.jsonl", "cohorts.jsonl", "workload.jsonl", "labels.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    requests = [json.loads(line) for line in (tmp_path / "a/requests.jsonl").read_text().splitlines()]
    pairs = [json.loads(line) for line in (tmp_path / "a/pairs.jsonl").read_text().splitlines()]
    cohorts = [json.loads(line) for line in (tmp_path / "a/cohorts.jsonl").read_text().splitlines()]
    assert {row["split"] for row in requests} == set(COURSE_SPLITS)
    assert {row["pair_type"] for row in pairs} >= {
        "C1_same_document", "C2_same_document_lead", "C3_same_document_shift",
        "C6_cross_tenant", "C7_same_chapter"}
    assert all(row["safe"] is None for row in pairs)
    assert all(row["status"] == "pending_reference_outputs"
               for row in map(json.loads, (tmp_path / "a/labels.jsonl").read_text().splitlines()))
    assert all(len(row["request_ids"]) == row["group_size"] for row in cohorts)
    assert first["primary_questions"] == {split: 4 for split in COURSE_SPLITS}
    assert first["length_panel_rows"] == {split: 16 for split in COURSE_SPLITS}
    protocol = json.loads((tmp_path / "a/protocol.json").read_text())
    assert protocol["status"] == "draft_smoke_only"
    assert protocol["test_tuning_allowed"] is False
    with pytest.raises(FileExistsError):
        write_dataset(*_sources(), DummyTokenizer(), tmp_path / "a")


def test_formal_gate_requires_all_courses_documents_and_two_reviewers():
    documents, questions, reviews = _sources(n_docs=4, n_questions=1)
    stats = validate_sources(documents, questions, reviews, formal=True)
    assert stats["formal_review_gate_pass"] is True
    assert stats["n_courses"] == 5
    assert stats["questions_with_two_approvals"] == 20
    with pytest.raises(ValueError, match="two distinct approvals"):
        validate_sources(documents, questions, reviews[:-1], formal=True)
    with pytest.raises(ValueError, match="at least four documents"):
        validate_sources(*_sources(n_docs=3, n_questions=1), formal=True)


def test_course_leakage_and_unresolved_reviews_are_rejected():
    documents, questions, reviews = _sources()
    documents[1]["split"] = "test"
    with pytest.raises(ValueError, match="multiple splits"):
        validate_sources(documents, questions, reviews)
    documents, questions, reviews = _sources()
    reviews[0].update({"status": "changes_requested", "adjudicated": False})
    with pytest.raises(ValueError, match="unresolved"):
        validate_sources(documents, questions, reviews)


def test_conflicting_fact_and_cross_tenant_controls_have_no_safe_labels():
    documents, questions, reviews = _sources(n_docs=2, n_questions=2)
    questions[0]["conflict_with"] = questions[2]["question_id"]
    questions[2]["conflict_with"] = questions[0]["question_id"]
    questions[2]["question"] = questions[0]["question"]
    questions[2]["answers"] = ["different"]
    requests, pairs = build_requests_and_pairs(documents, questions, DummyTokenizer(), length_targets=(2048,))
    validate_dataset(requests, pairs, [])
    conflict = next(pair for pair in pairs if pair["pair_type"] == "C5_conflicting_fact")
    tenant = next(pair for pair in pairs if pair["pair_type"] == "C6_cross_tenant")
    assert conflict["safe"] is None and conflict["identical_prompt"] is False
    assert tenant["evaluation_scope"] == "isolation_only"
    assert tenant["tenant_isolation_required"] is True
    by_id = {request.request_id: request for request in requests}
    assert by_id[conflict["request_id_a"]].gold_answers != by_id[conflict["request_id_b"]].gold_answers


def test_validate_dataset_detects_course_split_mutation():
    documents, questions, _ = _sources()
    requests, pairs = build_requests_and_pairs(documents, questions, DummyTokenizer(), length_targets=(2048,))
    requests[0].split = "test" if requests[0].split != "test" else "development"
    with pytest.raises(AssertionError, match="multiple splits"):
        validate_dataset(requests, pairs, [])


def test_independent_dataset_audit_checks_hashes_evidence_and_primary_coverage(tmp_path):
    from scripts.rev7_course_qa_audit import audit_dataset
    dataset = tmp_path / "dataset"
    write_dataset(*_sources(), DummyTokenizer(), dataset)
    result = audit_dataset(dataset, tmp_path / "audit.json")
    assert result["status"] == "course_qa_dataset_audit_pass"
    assert result["formal_claim_allowed"] is False
    assert result["n_evidence_checks"] > 0
    assert result["n_primary_requests"] == 20
    requests_path = dataset / "requests.jsonl"
    rows = read_jsonl(requests_path)
    rows[0]["prompt_text"] = rows[0]["prompt_text"] + " mutation"
    with requests_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="prompt hash mismatch"):
        audit_dataset(dataset, tmp_path / "audit_mutation.json")
