#!/usr/bin/env python
"""Prepare a text-only, non-diagram TQA pilot from the public AI2 archive."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REGISTRY_URL = "https://registry.opendata.aws/allenai-tqa/"
ARCHIVE_URL = "https://ai2-public-datasets.s3.amazonaws.com/tqa/tqa_train_val_test.zip"


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _evidence_span(text: str, question: str, answer: str) -> tuple[dict, dict] | None:
    target = _words(question + " " + answer)
    candidates = []
    for match in re.finditer(r"(?:[^\n.!?]|[.!?](?!\s))+(?:[.!?]|\Z)", text):
        candidate = match.group(0).strip()
        if len(candidate) < 20:
            continue
        start = match.start() + len(match.group(0)) - len(match.group(0).lstrip())
        end = match.end()
        overlap = len(target & _words(candidate))
        candidates.append((overlap, -start, start, end, candidate))
    if not candidates:
        return None
    overlap, _, start, end, candidate = max(candidates)
    if overlap == 0:
        return None
    return {"start": start, "end": end}, {"method": "lexical_sentence_match_draft",
                                          "overlap_words": overlap, "evidence_text": candidate}


def prepare_tqa(archive: Path, out_dir: Path, *, n_lessons: int = 4,
                questions_per_lesson: int = 4, lesson_offset: int = 0) -> dict:
    if n_lessons < 1 or questions_per_lesson < 1 or lesson_offset < 0:
        raise ValueError("lesson/question counts must be positive and lesson_offset non-negative")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError("refuse to overwrite TQA pilot sources")
    out_dir.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as handle:
        archive_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    with zipfile.ZipFile(archive) as handle:
        member = "tqa_train_val_test/test/tqa_v2_test.json"
        raw = handle.read(member)
        lessons = json.loads(raw)
        readme_member = "tqa_train_val_test/README.md"
        readme_raw = handle.read(readme_member)
        bundled_readme = readme_raw.decode("utf-8")
        readme_sha256 = hashlib.sha256(readme_raw).hexdigest()
    if "Creative Commons Attribution – Non-Commerical 3.0" not in bundled_readme:
        raise ValueError("bundled TQA license text was not recognized")
    document_rows = []
    for lesson in lessons:
        sections = []
        for topic, content in sorted(lesson.get("topics", {}).items(), key=lambda item: str(item[1].get("orderID"))):
            text = content.get("content", {}).get("text", "").strip()
            if text:
                sections.append((topic, text))
        full_text = "\n\n".join(f"Topic: {topic}\n{text}" for topic, text in sections)
        if full_text:
            document_rows.append((lesson, full_text))
    document_rows.sort(key=lambda item: (-len(item[1]), item[0]["globalID"]))
    selected = document_rows[lesson_offset:lesson_offset + n_lessons]
    if lesson_offset and len(selected) != n_lessons:
        raise ValueError("requested lesson_offset range exceeds the eligible lessons")
    documents, questions = [], []
    for lesson, text in selected:
        document_id = lesson["globalID"]
        documents.append({"document_id": document_id, "course_id": "tqa_external",
                          "split": "external", "chapter_id": lesson.get("lessonName", document_id),
                          "text": text, "source_url": REGISTRY_URL, "license": "CC BY-NC 3.0",
                          "license_conflicts": ["AWS registry: CC BY-SA (version unspecified)",
                                                "bundled README: CC BY-NC 3.0; use the stricter non-commercial terms"],
                          "source_revision": archive_sha,
                          "license_source_member": readme_member,
                          "license_source_sha256": readme_sha256,
                          "privacy": "public_textbook_content_no_user_logs"})
        candidates = lesson.get("questions", {}).get("nonDiagramQuestions", {})
        added = 0
        for question_id, question in sorted(candidates.items()):
            choices = question.get("answerChoices", {})
            correct = question.get("correctAnswer", {}).get("processedText", "").lower().strip()
            prompt = question.get("beingAsked", {}).get("processedText", "").strip()
            if not choices or correct not in choices or not prompt:
                continue
            answer_text = choices[correct].get("processedText", "").strip()
            evidence = _evidence_span(text, prompt, answer_text)
            if not answer_text or evidence is None:
                continue
            span, evidence_meta = evidence
            choice_text = "\n".join(f"{key.upper()}. {choices[key].get('processedText', '').strip()}"
                                    for key in sorted(choices))
            questions.append({"question_id": question_id, "document_id": document_id,
                              "question": f"{prompt}\n\nChoices:\n{choice_text}\nAnswer with the option letter only.",
                              "answers": [correct], "question_type": "fact", "difficulty": "medium",
                              "evidence_spans": [span], "source_type": "public_tqa_non_diagram_multiple_choice",
                              "review_status": "not_reviewed", "evidence_construction": evidence_meta,
                              "correct_answer_text": answer_text})
            added += 1
            if added == questions_per_lesson:
                break
    for name, rows in (("documents.jsonl", documents), ("questions.jsonl", questions),
                       ("reviews.jsonl", [])):
        with (out_dir / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {"status": "public_external_draft_smoke_only", "dataset": "AI2 TQA",
                "registry_url": REGISTRY_URL, "archive_url": ARCHIVE_URL,
                "archive_sha256": archive_sha, "test_member": "tqa_train_val_test/test/tqa_v2_test.json",
                "test_member_sha256": hashlib.sha256(raw).hexdigest(),
                "license": "CC BY-NC 3.0 (bundled README)",
                "registry_license": "CC BY-SA (version unspecified)",
                "license_source": REGISTRY_URL,
                "bundled_readme_member": readme_member,
                "bundled_readme_sha256": readme_sha256,
                "license_status": "conflict_disclosed_noncommercial_use_only",
                "publication_requires_license_review": True,
                "selection_rule": "longest lesson text, globalID tie-break, before model inference",
                "lesson_offset": lesson_offset,
                "selected_lesson_ids": [row["document_id"] for row in documents],
                "n_lessons": len(documents), "n_questions": len(questions),
                "diagram_questions_included": False, "human_reviewed": False,
                "evidence_review_required": True}
    (out_dir / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_lessons", type=int, default=4)
    parser.add_argument("--questions_per_lesson", type=int, default=4)
    parser.add_argument("--lesson_offset", type=int, default=0)
    args = parser.parse_args()
    result = prepare_tqa(Path(args.archive), Path(args.out_dir),
                         n_lessons=args.n_lessons, questions_per_lesson=args.questions_per_lesson,
                         lesson_offset=args.lesson_offset)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
