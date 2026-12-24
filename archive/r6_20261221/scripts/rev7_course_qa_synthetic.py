#!/usr/bin/env python
"""Generate unique-text synthetic CourseQA source records for protocol smoke tests."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import COURSE_SPLITS


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def generate(out_dir: Path, words_per_document: int = 14000) -> dict:
    if words_per_document < 100:
        raise ValueError("words_per_document must be at least 100")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError("refuse to overwrite synthetic CourseQA sources")
    out_dir.mkdir(parents=True, exist_ok=True)
    documents, questions = [], []
    for split_index, split in enumerate(COURSE_SPLITS):
        for document_index in range(2):
            document_id = f"synthetic_{split}_doc_{document_index}"
            value = 1000 + split_index * 100 + document_index
            process = f"process-{split_index}-{document_index}"
            evidence = (f"The recorded value is {value}. The value plus five is {value + 5}. "
                        f"The assigned process is {process}.")
            paragraphs = []
            remaining = words_per_document
            evidence_paragraph = min(14, (words_per_document + 499) // 500 // 2)
            paragraph_index = 0
            while remaining > 0:
                count = min(500, remaining)
                words = [f"w{split_index}_{document_index}_{paragraph_index}_{index}"
                         for index in range(count)]
                if paragraph_index == evidence_paragraph:
                    words[len(words) // 2:len(words) // 2] = [evidence]
                paragraphs.append(" ".join(words))
                remaining -= count
                paragraph_index += 1
            text = "\n\n".join(paragraphs)
            start = text.index(evidence)
            documents.append({"document_id": document_id, "course_id": f"synthetic_{split}",
                              "split": split, "chapter_id": f"chapter_{document_index}",
                              "text": text, "source_url": f"local://courseqa/{document_id}",
                              "license": "CC0-1.0", "source_revision": "synthetic-v1",
                              "privacy": "synthetic_unique_text_no_personal_data"})
            definitions = [
                ("fact", "What is the recorded value?", str(value), "fact", "basic"),
                ("calculation", "What is the recorded value plus five?", str(value + 5),
                 "calculation", "basic"),
                ("concept", "Which process is assigned to this lesson?", process, "concept", "basic"),
                ("open", "Explain the recorded result and its assigned process.",
                 f"The recorded value is {value} and the assigned process is {process}.",
                 "open", "medium"),
            ]
            for question_index, (label, prompt, answer, kind, difficulty) in enumerate(definitions):
                questions.append({"question_id": f"{document_id}_q_{question_index}",
                                  "document_id": document_id, "question": prompt,
                                  "answers": [answer], "question_type": kind, "difficulty": difficulty,
                                  "evidence_spans": [{"start": start, "end": start + len(evidence)}],
                                  "source_type": "synthetic_unique_text",
                                  "review_status": "not_reviewed", "numeric_tolerance": 0.0})
            questions[-4]["conflict_with"] = f"synthetic_{split}_doc_{1 - document_index}_q_0"
    _write_jsonl(out_dir / "documents.jsonl", documents)
    _write_jsonl(out_dir / "questions.jsonl", questions)
    _write_jsonl(out_dir / "reviews.jsonl", [])
    files = {}
    for name in ("documents.jsonl", "questions.jsonl", "reviews.jsonl"):
        files[name] = hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
    manifest = {"status": "draft_smoke_only", "source": "deterministic unique synthetic text",
                "license": "CC0-1.0", "human_reviewed": False, "real_course_traffic": False,
                "words_per_document": words_per_document, "n_documents": len(documents),
                "n_questions": len(questions), "files_sha256": files}
    (out_dir / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--words_per_document", type=int, default=14000)
    args = parser.parse_args()
    print(json.dumps(generate(Path(args.out_dir), args.words_per_document), indent=2))


if __name__ == "__main__":
    main()
