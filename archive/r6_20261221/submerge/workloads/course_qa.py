"""CourseQA source-isolated QA requests with evidence-preserving context windows."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from .cohort import _normalize_text, _text_hash
from .hardmerge import HardMergeRequest, nonconflicting_edit

COURSE_SPLITS = ("development", "calibration", "validation", "test", "external")
INTERNAL_SPLITS = COURSE_SPLITS[:-1]
QUESTION_TYPES = ("concept", "fact", "cross_chapter", "calculation", "comparison", "open")
DIFFICULTIES = ("basic", "medium", "reasoning", "distractor")
LENGTH_TARGETS = (2048, 4096, 8192, 16384)
CONTEXT_POLICIES = ("question_centered", "shared_document")
DATASET_VERSION = "course_qa_v1"
PROMPT_TEMPLATE = (
    "Read the following course material and answer the question using only that material. "
    "Give only the requested answer.\n\nCourse material:\n{context}\n\nQuestion: {question}\nAnswer:"
)
LEAD_IN = (
    "You are helping a student during a study session. Work only from the supplied excerpt "
    "and do not use outside knowledge."
)


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def chat_token_ids(tokenizer, prompt: str) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=True)
    ids = encoded["input_ids"] if hasattr(encoded, "keys") and "input_ids" in encoded else encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], int):
        return [int(token) for token in ids]
    if not ids or not ids[0]:
        raise ValueError("chat template returned no token IDs")
    return [int(token) for token in ids[0]]


def canonical_instruction_text(text: str) -> str:
    import re
    if not re.match(r"^(?:Read|[A-Za-z]) ", text):
        raise ValueError("prompt lacks a recognized initial instruction marker")
    return re.sub(r"^(?:Read|[A-Za-z])", "Read", text, count=1)


def _prompt(context: str, question: str, variant: str) -> str:
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    return f"{LEAD_IN}\n\n{prompt}" if variant == "lead" else prompt


def _document_spans(question: dict, document_id: str) -> list[dict]:
    spans = question.get("evidence_spans", [])
    if isinstance(spans, dict):
        spans = spans.get(document_id, [])
    return list(spans)


def _combined_context(question: dict, documents: dict[str, dict],
                      context_questions: list[dict] | None = None
                      ) -> tuple[str, list[dict], list[str]]:
    primary = question["document_id"]
    document_ids = list(question.get("context_document_ids") or [primary])
    if primary not in document_ids:
        document_ids.insert(0, primary)
    evidence_questions = context_questions or [question]
    if question not in evidence_questions:
        raise ValueError("shared context must include the request's own question")
    pieces = []
    spans = []
    offset = 0
    for document_id in document_ids:
        document = documents[document_id]
        prefix = f"Document {document_id}:\n"
        piece = prefix + document["text"]
        pieces.append(piece)
        for evidence_question in evidence_questions:
            for span in _document_spans(evidence_question, document_id):
                start = int(span["start"]) + offset + len(prefix)
                end = int(span["end"]) + offset + len(prefix)
                spans.append({"start": start, "end": end, "document_id": document_id})
        offset += len(piece) + 2
    return "\n\n".join(pieces), spans, document_ids


def validate_sources(documents: list[dict], questions: list[dict], reviews: list[dict],
                     *, formal: bool = False) -> dict:
    document_by_id = {}
    course_split = {}
    for document in documents:
        required = {"document_id", "course_id", "split", "chapter_id", "text",
                    "source_url", "license", "source_revision"}
        missing = required - set(document)
        if missing:
            raise ValueError(f"document lacks {sorted(missing)}")
        if document["document_id"] in document_by_id:
            raise ValueError("duplicate document_id")
        if document["split"] not in COURSE_SPLITS or not document["text"].strip():
            raise ValueError("invalid document split or empty text")
        previous = course_split.setdefault(document["course_id"], document["split"])
        if previous != document["split"]:
            raise ValueError("course appears in multiple splits")
        document["source_group_id"] = _text_hash(document["text"])
        document_by_id[document["document_id"]] = document
    if formal and set(course_split.values()) != set(COURSE_SPLITS):
        raise ValueError("formal CourseQA requires development/calibration/validation/test/external")
    if formal and len(course_split) < 5:
        raise ValueError("formal CourseQA requires at least four internal courses and one external course")
    counts = Counter(document["course_id"] for document in documents)
    if formal and any(counts[course] < 4 for course in course_split):
        raise ValueError("each formal course requires at least four documents")

    question_by_id = {}
    for question in questions:
        required = {"question_id", "document_id", "question", "answers", "question_type",
                    "difficulty", "evidence_spans", "source_type"}
        missing = required - set(question)
        if missing:
            raise ValueError(f"question lacks {sorted(missing)}")
        if question["question_id"] in question_by_id:
            raise ValueError("duplicate question_id")
        if question["question_type"] not in QUESTION_TYPES or question["difficulty"] not in DIFFICULTIES:
            raise ValueError("unknown question type or difficulty")
        if not question["question"].strip() or not question["answers"] \
                or any(not str(answer).strip() for answer in question["answers"]):
            raise ValueError("question and answers must be non-empty")
        _, spans, document_ids = _combined_context(question, document_by_id)
        if not spans:
            raise ValueError(f"question {question['question_id']} has no evidence")
        split = document_by_id[question["document_id"]]["split"]
        if any(document_by_id[document_id]["split"] != split for document_id in document_ids):
            raise ValueError("question crosses data splits")
        for document_id in document_ids:
            document = document_by_id[document_id]
            for span in _document_spans(question, document_id):
                start, end = int(span["start"]), int(span["end"])
                if not 0 <= start < end <= len(document["text"]):
                    raise ValueError("evidence span is outside its source document")
        question_by_id[question["question_id"]] = question

    approved = defaultdict(set)
    for review in reviews:
        if review.get("reviewer_role") not in ("teacher", "ta"):
            raise ValueError("reviewer_role must be teacher or ta")
        if review.get("question_id") not in question_by_id:
            raise ValueError("review references an unknown question")
        if review.get("status") == "approved" and review.get("answerable") is True:
            approved[review["question_id"]].add(review.get("reviewer_id"))
    unresolved = {review["question_id"] for review in reviews
                  if review.get("status") == "changes_requested"
                  and not review.get("adjudicated", False)}
    if unresolved:
        raise ValueError(f"unresolved question reviews: {sorted(unresolved)}")
    if formal:
        insufficient = {question_id: sorted(approved[question_id] - {None})
                        for question_id in question_by_id
                        if len(approved[question_id] - {None}) < 2}
        if insufficient:
            raise ValueError(f"formal questions need two distinct approvals: {sorted(insufficient)}")
    return {
        "n_documents": len(documents), "n_questions": len(questions), "n_reviews": len(reviews),
        "n_courses": len(course_split), "course_splits": course_split,
        "questions_with_two_approvals": sum(len(reviewers - {None}) >= 2
                                            for reviewers in approved.values()),
        "question_type_counts": dict(Counter(q["question_type"] for q in questions)),
        "source_type_counts": dict(Counter(q["source_type"] for q in questions)),
        "formal_review_gate_pass": formal,
    }


def _offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if ids and isinstance(ids[0], int) is False:
        ids = ids[0]
        offsets = offsets[0]
    if len(ids) != len(offsets) or not ids:
        raise ValueError("tokenizer must provide aligned non-empty offset mapping")
    return list(ids), [tuple(map(int, item)) for item in offsets]


def evidence_window(text: str, spans: list[dict], target_tokens: int, tokenizer,
                    *, position: str = "center") -> tuple[str, dict]:
    if target_tokens < 1 or position not in ("start", "center", "end"):
        raise ValueError("invalid evidence-window target or position")
    ids, offsets = _offsets(tokenizer, text)
    if len(ids) <= target_tokens:
        return text, {"full_context": True, "source_tokens": len(ids), "position": position}
    covered = set()
    for span in spans:
        start, end = int(span["start"]), int(span["end"])
        if not 0 <= start < end <= len(text):
            raise ValueError("combined evidence span is invalid")
        selected = [index for index, (left, right) in enumerate(offsets)
                    if right > left and left < end and right > start]
        if not selected:
            raise ValueError("evidence span has no tokenizer coverage")
        covered.update(selected)
    first, last = min(covered), max(covered) + 1
    if last - first > target_tokens:
        raise ValueError("answer evidence exceeds the requested context budget")
    if position == "start":
        start = first
    elif position == "end":
        start = last - target_tokens
    else:
        start = first - (target_tokens - (last - first)) // 2
    start = max(0, min(start, len(ids) - target_tokens))
    end = start + target_tokens
    if not first >= start or not last <= end:
        raise AssertionError("selected window lost answer evidence")
    left = offsets[start][0]
    right = offsets[end - 1][1]
    excerpt = text[left:right]
    return excerpt, {
        "full_context": False, "source_tokens": len(ids), "token_span": [start, end],
        "char_span": [left, right], "evidence_token_span": [first, last], "position": position,
    }


def make_request(question: dict, documents: dict[str, dict], tokenizer, length_target: int,
                 *, variant: str = "prefix", request_suffix: str = "",
                 context_questions: list[dict] | None = None,
                 context_window: tuple[str, dict] | None = None) -> HardMergeRequest:
    if length_target not in LENGTH_TARGETS or variant not in ("prefix", "lead", "shift"):
        raise ValueError("unknown CourseQA length or variant")
    if context_window is not None and not context_questions:
        raise ValueError("a fixed context window requires its evidence questions")
    text, spans, document_ids = _combined_context(question, documents, context_questions)
    primary = documents[question["document_id"]]
    position = "end" if variant == "shift" else "center"

    def apply_variant(context: str, metadata: dict) -> tuple[str, dict]:
        if variant != "shift":
            return context, metadata
        rotation_seed = int(hashlib.sha256(question["question_id"].encode()).hexdigest()[:8], 16)
        rotated, edit = nonconflicting_edit(context, rotation_seed)
        if rotated == context:
            raise ValueError("shift variant did not change the context")
        evidence = [text[int(span["start"]):int(span["end"])] for span in spans]
        if any(not item or item not in rotated for item in evidence):
            return context + "\n", {**metadata, "post_window_edit": {
                "operation": "terminal_newline", "reason": "rotation_would_split_answer_evidence"}}
        return rotated, {**metadata, "post_window_edit": edit}

    if context_window is not None:
        selected, metadata = context_window
        context, window_meta = apply_variant(selected, dict(metadata))
        prompt_ids = chat_token_ids(tokenizer, _prompt(context, question["question"], variant))
    else:
        context, window_meta = apply_variant(text, {
            "full_context": True, "source_tokens": len(_offsets(tokenizer, text)[0]), "position": position})
        prompt_ids = chat_token_ids(tokenizer, _prompt(context, question["question"], variant))
    if len(prompt_ids) > length_target and context_window is not None:
        raise ValueError("shared context exceeds the frozen input budget")
    if len(prompt_ids) > length_target:
        empty_tokens = len(chat_token_ids(tokenizer, _prompt("", question["question"], variant)))
        budget = length_target - empty_tokens
        if budget < 1:
            raise ValueError("prompt template leaves no context budget")
        for _ in range(12):
            selected, window_meta = evidence_window(text, spans, budget, tokenizer, position=position)
            context, window_meta = apply_variant(selected, window_meta)
            prompt_ids = chat_token_ids(tokenizer, _prompt(context, question["question"], variant))
            if len(prompt_ids) <= length_target:
                break
            budget -= len(prompt_ids) - length_target
            if budget < 1:
                raise ValueError("unable to preserve evidence within the requested length")
        else:
            raise ValueError("evidence-preserving length construction did not converge")
    if len(prompt_ids) > length_target:
        raise AssertionError("request exceeds its frozen input budget")
    request_id = f"cq_{question['question_id']}_l{length_target}_{variant}{request_suffix}"
    construction = {
        "course_id": primary["course_id"], "question_id": question["question_id"],
        "question_type": question["question_type"], "difficulty": question["difficulty"],
        "numeric_tolerance": float(question.get("numeric_tolerance", 0.0)),
        "source_type": question["source_type"], "length_target": length_target,
        "actual_chat_tokens": len(prompt_ids), "variant": variant,
        "context_policy": "shared_document" if context_questions else "question_centered",
        "context_question_ids": sorted(item["question_id"] for item in (context_questions or [question])),
        "context_sha256": _text_hash(context),
        "source_doc_ids": document_ids,
        "source_group_ids": [documents[item]["source_group_id"] for item in document_ids],
        "chapter_ids": [documents[item]["chapter_id"] for item in document_ids],
        "window": window_meta, "answerability": "evidence_preserved_by_offsets",
        "prompt_sha256": hashlib.sha256(_prompt(context, question["question"], variant).encode()).hexdigest(),
    }
    return HardMergeRequest(
        request_id=request_id, source_doc_id=primary["document_id"],
        source_group_id=primary["source_group_id"], split=primary["split"],
        task="tqa" if primary["split"] == "external" else "course_qa",
        prompt_text=_prompt(context, question["question"], variant),
        question_text=question["question"], context_hash=_text_hash(context),
        gold_answers=[str(answer) for answer in question["answers"]],
        tenant_id="tenant_public", system_scope_id="course_qa_default",
        input_length=len(prompt_ids), construction=construction)


def _pair(pair_id: str, pair_type: str, a: HardMergeRequest, b: HardMergeRequest,
          *, isolation_only: bool = False) -> dict:
    return {
        "pair_id": pair_id, "pair_type": pair_type, "pair_subtype": a.construction["variant"] + ":" + b.construction["variant"],
        "split": a.split,
        "source_doc_ids": sorted(set(a.construction["source_doc_ids"] + b.construction["source_doc_ids"])),
        "source_group_ids": sorted(set(a.construction["source_group_ids"] + b.construction["source_group_ids"])),
        "request_id_a": a.request_id, "request_id_b": b.request_id,
        "tenant_ids": [a.tenant_id, b.tenant_id], "system_scope_ids": [a.system_scope_id, b.system_scope_id],
        "input_lengths": [a.input_length, b.input_length],
        "identical_context": a.context_hash == b.context_hash,
        "identical_prompt": a.prompt_text == b.prompt_text,
        "tenant_isolation_required": a.tenant_id != b.tenant_id,
        "system_isolation_required": a.system_scope_id != b.system_scope_id,
        "evaluation_scope": "isolation_only" if isolation_only else "criterion_and_quality",
        "construction_edits": {"variant_b": b.construction["variant"]},
        "safe": None, "label_status": "pending_reference_outputs",
    }


def build_requests_and_pairs(documents: list[dict], questions: list[dict], tokenizer,
                             *, length_targets: tuple[int, ...] = LENGTH_TARGETS,
                             context_policy: str = "question_centered"
                             ) -> tuple[list[HardMergeRequest], list[dict]]:
    if context_policy not in CONTEXT_POLICIES:
        raise ValueError("unknown CourseQA context policy")
    documents_by_id = {document["document_id"]: document for document in documents}
    for document in documents:
        document.setdefault("source_group_id", _text_hash(document["text"]))
    by_document = defaultdict(list)
    for question in questions:
        by_document[question["document_id"]].append(question)
    requests = {}
    pairs = []
    shared_windows = {}

    def shared_window(document_id: str, length: int) -> tuple[str, dict]:
        key = (document_id, length)
        if key not in shared_windows:
            items = sorted(by_document[document_id], key=lambda row: row["question_id"])
            anchor = max(items, key=lambda row: (
                len(chat_token_ids(tokenizer, _prompt("", row["question"], "lead"))), row["question_id"]))
            anchor_request = make_request(anchor, documents_by_id, tokenizer, length,
                                          variant="lead", context_questions=items)
            metadata = dict(anchor_request.construction["window"])
            source_text, _, _ = _combined_context(anchor, documents_by_id, items)
            if metadata["full_context"]:
                selected = source_text
            else:
                left, right = metadata["char_span"]
                selected = source_text[left:right]
            metadata["canonical_anchor_question_id"] = anchor["question_id"]
            shared_windows[key] = (selected, metadata)
        return shared_windows[key]

    base_by_question_length = {}
    for question in sorted(questions, key=lambda row: row["question_id"]):
        shared = by_document[question["document_id"]] if context_policy == "shared_document" else None
        for length in length_targets:
            fixed = shared_window(question["document_id"], length) if shared else None
            request = make_request(question, documents_by_id, tokenizer, length,
                                   context_questions=shared, context_window=fixed)
            if request.request_id in requests:
                raise ValueError("duplicate generated request ID")
            requests[request.request_id] = request
            base_by_question_length[(question["question_id"], length)] = request

    def add(request: HardMergeRequest) -> HardMergeRequest:
        if request.request_id in requests and requests[request.request_id].to_dict() != request.to_dict():
            raise ValueError("request ID collision with different content")
        requests[request.request_id] = request
        return request

    for split in COURSE_SPLITS:
        for length in length_targets:
            same_doc_pairs = []
            for document_id, items in sorted(by_document.items()):
                if documents_by_id[document_id]["split"] != split:
                    continue
                items = sorted(items, key=lambda row: row["question_id"])
                shared = items if context_policy == "shared_document" else None
                fixed = shared_window(document_id, length) if shared else None
                for index in range(0, len(items) - 1, 2):
                    qa, qb = items[index], items[index + 1]
                    a = base_by_question_length[(qa["question_id"], length)]
                    b = base_by_question_length[(qb["question_id"], length)]
                    stem = f"{split}_l{length}_{document_id}_{index // 2:04d}"
                    pair = _pair(stem + "_c1", "C1_same_document", a, b)
                    pair["config_hash"] = None
                    pairs.append(pair)
                    same_doc_pairs.append((qa, qb, a, b))
                    lead = add(make_request(qb, documents_by_id, tokenizer, length, variant="lead",
                                            context_questions=shared, context_window=fixed))
                    pairs.append(_pair(stem + "_c2", "C2_same_document_lead", a, lead))
                    shifted = add(make_request(qb, documents_by_id, tokenizer, length, variant="shift",
                                               context_questions=shared, context_window=fixed))
                    pairs.append(_pair(stem + "_c3", "C3_same_document_shift", a, shifted))
                    tenant = HardMergeRequest(**{**b.to_dict(), "request_id": b.request_id + "_tenant_b",
                                                 "tenant_id": "tenant_b"})
                    pairs.append(_pair(stem + "_c6", "C6_cross_tenant", b, add(tenant), isolation_only=True))
            documents_in_split = sorted((d for d in documents if d["split"] == split),
                                        key=lambda row: row["document_id"])
            for index in range(0, len(documents_in_split) - 1, 2):
                da, db = documents_in_split[index:index + 2]
                questions_a = sorted(by_document[da["document_id"]], key=lambda row: row["question_id"])
                questions_b = sorted(by_document[db["document_id"]], key=lambda row: row["question_id"])
                if not questions_a or not questions_b:
                    continue
                a = base_by_question_length[(questions_a[0]["question_id"], length)]
                b = base_by_question_length[(questions_b[0]["question_id"], length)]
                kind = "C7_same_chapter" if da["chapter_id"] == db["chapter_id"] else "C8_unrelated_document"
                pairs.append(_pair(f"{split}_l{length}_cross_{index // 2:04d}", kind, a, b))
            for question in questions:
                conflict_id = question.get("conflict_with")
                if not conflict_id or question["document_id"] not in by_document:
                    continue
                if documents_by_id[question["document_id"]]["split"] != split:
                    continue
                other = next((item for item in questions if item["question_id"] == conflict_id), None)
                if other is None or question["question"] != other["question"] \
                        or question["answers"] == other["answers"]:
                    raise ValueError("conflict pairs need aligned questions and different answers")
                if question["question_id"] > conflict_id:
                    continue
                a = base_by_question_length[(question["question_id"], length)]
                b = base_by_question_length[(conflict_id, length)]
                pairs.append(_pair(f"{split}_l{length}_{question['question_id']}_c5",
                                   "C5_conflicting_fact", a, b))
    output = sorted(requests.values(), key=lambda request: request.request_id)
    for pair in pairs:
        pair.pop("config_hash", None)
    return output, pairs


def build_cohorts(requests: list[HardMergeRequest]) -> list[dict]:
    base = [request for request in requests if request.construction["variant"] == "prefix"
            and request.tenant_id == "tenant_public"]
    groups = defaultdict(list)
    for request in base:
        key = (request.split, request.construction["length_target"], request.source_doc_id)
        groups[key].append(request)
    cohorts = []
    paired_request_ids = set()
    for (split, length, document_id), members in sorted(groups.items()):
        members = sorted(members, key=lambda request: request.request_id)
        for start in range(0, len(members) - 1, 2):
            paired_request_ids.update(request.request_id for request in members[start:start + 2])
        for size in (2, 4, 8):
            for start in range(0, len(members) - size + 1, size):
                selected = members[start:start + size]
                cohorts.append({
                    "cohort_id": f"course_{split}_l{length}_m{size}_{document_id}_{start // size:04d}",
                    "split": split, "length_target": length, "group_size": size,
                    "scenario": "same_student_burst", "request_ids": [r.request_id for r in selected],
                    "master_request_id": None, "plan_status": "pending_frozen_policy",
                })
    for request in sorted(base, key=lambda row: row.request_id):
        cohorts.append({
            "cohort_id": f"single_{request.request_id}", "split": request.split,
            "length_target": request.construction["length_target"], "group_size": 1,
            "scenario": "singleton", "request_ids": [request.request_id],
            "master_request_id": request.request_id, "plan_status": "pending_frozen_policy",
        })
        if request.request_id not in paired_request_ids:
            cohorts.append({
                "cohort_id": f"singleton_{request.request_id}", "split": request.split,
                "length_target": request.construction["length_target"], "group_size": 1,
                "scenario": "unpaired_fallback", "request_ids": [request.request_id],
                "master_request_id": request.request_id, "plan_status": "pending_frozen_policy",
            })
    by_split_length = defaultdict(list)
    for request in base:
        by_split_length[(request.split, request.construction["length_target"])].append(request)
    for (split, length), members in sorted(by_split_length.items()):
        first_by_doc = {}
        for request in sorted(members, key=lambda row: row.request_id):
            first_by_doc.setdefault(request.source_doc_id, request)
        members = list(first_by_doc.values())
        for size in (2, 4, 8):
            if len(members) >= size:
                selected = members[:size]
                cohorts.append({
                    "cohort_id": f"course_{split}_l{length}_m{size}_mixed_documents",
                    "split": split, "length_target": length, "group_size": size,
                    "scenario": "unrelated_documents", "request_ids": [r.request_id for r in selected],
                    "master_request_id": None, "plan_status": "pending_frozen_policy",
                })
    return cohorts


def select_workload(requests: list[HardMergeRequest], *, seed: int = 42,
                    panel_size: int = 50) -> list[dict]:
    base = [request for request in requests if request.construction["variant"] == "prefix"
            and request.tenant_id == "tenant_public"]
    by_split_question = defaultdict(dict)
    for request in base:
        by_split_question[(request.split, request.construction["question_id"])][
            request.construction["length_target"]] = request
    workload = []
    for split in COURSE_SPLITS:
        question_ids = sorted(question for name, question in by_split_question if name == split)
        document_ids = sorted({by_split_question[(split, question_id)][LENGTH_TARGETS[0]].source_doc_id
                               for question_id in question_ids})
        length_by_document = {document_id: LENGTH_TARGETS[index % len(LENGTH_TARGETS)]
                              for index, document_id in enumerate(document_ids)}
        for question_id in question_ids:
            length = length_by_document[
                by_split_question[(split, question_id)][LENGTH_TARGETS[0]].source_doc_id]
            request = by_split_question[(split, question_id)][length]
            workload.append({"request_id": request.request_id, "question_id": question_id,
                             "split": split, "length_target": length, "role": "primary"})
        rng = random.Random(seed)
        panel = sorted(question_ids)
        rng.shuffle(panel)
        for question_id in sorted(panel[:panel_size]):
            for length, request in sorted(by_split_question[(split, question_id)].items()):
                workload.append({"request_id": request.request_id, "question_id": question_id,
                                 "split": split, "length_target": length, "role": "length_panel"})
    return workload


def validate_dataset(requests: list[HardMergeRequest], pairs: list[dict], cohorts: list[dict]) -> None:
    by_id = {request.request_id: request for request in requests}
    if len(by_id) != len(requests):
        raise AssertionError("duplicate request_id")
    course_splits = {}
    for request in requests:
        course = request.construction["course_id"]
        if course_splits.setdefault(course, request.split) != request.split:
            raise AssertionError("course appears in multiple splits")
        if request.construction["actual_chat_tokens"] != request.input_length:
            raise AssertionError("chat token count mismatch")
        if request.construction.get("context_policy", "question_centered") not in CONTEXT_POLICIES:
            raise AssertionError("unknown context policy")
    pair_ids = set()
    for pair in pairs:
        if pair["pair_id"] in pair_ids:
            raise AssertionError("duplicate pair_id")
        pair_ids.add(pair["pair_id"])
        a, b = by_id[pair["request_id_a"]], by_id[pair["request_id_b"]]
        if a.split != b.split or a.split != pair["split"]:
            raise AssertionError("pair crosses data splits")
        if pair["safe"] is not None:
            raise AssertionError("construction types must not assign safety labels")
        if pair["pair_type"] == "C6_cross_tenant" and not pair["tenant_isolation_required"]:
            raise AssertionError("cross-tenant control must cross tenants")
        if pair["pair_type"] != "C6_cross_tenant" and pair["identical_prompt"]:
            raise AssertionError("non-isolation pair degenerated to an identical prompt")
        if pair["pair_type"] in ("C1_same_document", "C2_same_document_lead") \
                and a.construction.get("context_policy") == "shared_document" \
                and (a.context_hash != b.context_hash
                     or b.construction.get("context_policy") != "shared_document"):
            raise AssertionError("shared-document pair did not preserve a common context")
    for cohort in cohorts:
        members = [by_id[request_id] for request_id in cohort["request_ids"]]
        if len(members) != cohort["group_size"] or len(set(cohort["request_ids"])) != len(members):
            raise AssertionError("invalid cohort membership")
        if any(request.split != cohort["split"] for request in members):
            raise AssertionError("cohort crosses data splits")
        if cohort["scenario"] == "same_student_burst" \
                and all(request.construction.get("context_policy") == "shared_document"
                        for request in members) \
                and len({request.context_hash for request in members}) != 1:
            raise AssertionError("same-document cohort lost its shared context")


def write_dataset(documents: list[dict], questions: list[dict], reviews: list[dict], tokenizer,
                  out_dir: str | Path, *, seed: int = 42, formal: bool = False,
                  context_policy: str = "question_centered") -> dict:
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite a non-empty CourseQA directory")
    out.mkdir(parents=True, exist_ok=True)
    source_stats = validate_sources(documents, questions, reviews, formal=formal)
    requests, pairs = build_requests_and_pairs(documents, questions, tokenizer,
                                               context_policy=context_policy)
    cohorts = build_cohorts(requests)
    workload = select_workload(requests, seed=seed)
    validate_dataset(requests, pairs, cohorts)
    config = {"version": DATASET_VERSION, "seed": seed, "length_targets": list(LENGTH_TARGETS),
              "context_policy": context_policy,
              "question_types": list(QUESTION_TYPES), "difficulties": list(DIFFICULTIES),
              "split_unit": "course_id", "generation": "greedy", "enable_thinking": False,
              "max_new_tokens": 128, "formal_review_gate": formal,
              "test_tuning_allowed": False}
    config_hash = _sha256_json(config)
    for pair in pairs:
        pair["config_hash"] = config_hash
    _write_jsonl(out / "documents.jsonl", documents)
    _write_jsonl(out / "questions.jsonl", questions)
    _write_jsonl(out / "reviews.jsonl", reviews)
    _write_jsonl(out / "requests.jsonl", [asdict(request) for request in requests])
    _write_jsonl(out / "pairs.jsonl", pairs)
    _write_jsonl(out / "cohorts.jsonl", cohorts)
    _write_jsonl(out / "workload.jsonl", workload)
    labels = [{"pair_id": pair["pair_id"], "split": pair["split"], "safe": None,
               "status": "pending_reference_outputs", "quality_fullkv": None,
               "quality_svd_only": None, "quality_reference_merge": None,
               "quality_budget": 0.02, "total_quality_budget": 0.05, "error": None}
              for pair in pairs if pair["evaluation_scope"] != "isolation_only"]
    _write_jsonl(out / "labels.jsonl", labels)
    source_split = {"config_hash": config_hash, "split_unit": "course_id",
                    "courses": source_stats["course_splits"],
                    "documents": {document["document_id"]: {
                        "course_id": document["course_id"], "split": document["split"],
                        "source_group_id": document["source_group_id"]} for document in documents}}
    (out / "source_split.json").write_text(json.dumps(source_split, ensure_ascii=False, indent=2) + "\n")
    stats = {**source_stats, "config_hash": config_hash, "n_requests": len(requests),
             "n_pairs": len(pairs), "n_cohorts": len(cohorts), "n_workload_rows": len(workload),
             "pairs_by_split_and_type": dict(Counter(f"{p['split']}:{p['pair_type']}" for p in pairs)),
             "requests_by_split_and_length": dict(Counter(
                 f"{r.split}:{r.construction['length_target']}" for r in requests)),
             "context_policy": context_policy,
             "shared_context_groups": len({(request.source_doc_id,
                                            request.construction["length_target"], request.context_hash)
                                           for request in requests
                                           if request.construction.get("context_policy") == "shared_document"
                                           and request.construction["variant"] == "prefix"}),
             "primary_questions": dict(Counter(row["split"] for row in workload
                                                if row["role"] == "primary")),
             "length_panel_rows": dict(Counter(row["split"] for row in workload
                                                if row["role"] == "length_panel"))}
    (out / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    (out / "protocol.json").write_text(json.dumps({
        **config, "config_hash": config_hash, "status": "formal_dataset_frozen" if formal else "draft_smoke_only",
        "prompt_template": PROMPT_TEMPLATE, "lead_in": LEAD_IN,
        "output_agreement_threshold": 0.90, "merge_induced_loss_budget": 0.02,
        "total_loss_vs_fullkv_budget": 0.05, "max_fmr": 0.01,
        "primary_group_size": 2, "group_size_sensitivity": [4, 8],
        "length_panel_size_per_split": 50, "physical_memory_saving_claim_allowed": False,
    }, ensure_ascii=False, indent=2) + "\n")
    (out / "frozen_thresholds.json").write_text(json.dumps({
        "status": "pending_calibration", "config_hash": config_hash,
        "calibration_pairs_only": True, "test_tuning_allowed": False}, indent=2) + "\n")
    return stats
