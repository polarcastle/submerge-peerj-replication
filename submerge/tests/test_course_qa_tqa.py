import hashlib
import json
import zipfile

import pytest

from scripts.rev7_course_qa_tqa import prepare_tqa
from submerge.workloads.course_qa import read_jsonl


def test_tqa_text_pilot_extracts_non_diagram_questions_and_provenance(tmp_path):
    lesson = {"globalID": "L_0001", "lessonName": "science",
              "topics": {"Introduction": {"orderID": "t_01", "content": {"text":
                  "Scientists use evidence to construct hypotheses. Careful measurements support reliable conclusions."}}},
              "questions": {"nonDiagramQuestions": {"NDQ_1": {
                  "beingAsked": {"processedText": "What do scientists use to construct hypotheses?"},
                  "answerChoices": {"a": {"processedText": "Guesses"}, "b": {"processedText": "Evidence"}},
                  "correctAnswer": {"processedText": "b"}, "questionType": "Multiple Choice"}},
                  "diagramQuestions": {"DQ_1": {"beingAsked": {"processedText": "diagram only"}}}}}
    archive = tmp_path / "tqa.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("tqa_train_val_test/test/tqa_v2_test.json", json.dumps([lesson]))
        handle.writestr("tqa_train_val_test/README.md",
                        "Creative Commons Attribution – Non-Commerical 3.0")
    manifest = prepare_tqa(archive, tmp_path / "out")
    documents = read_jsonl(tmp_path / "out/documents.jsonl")
    questions = read_jsonl(tmp_path / "out/questions.jsonl")
    assert len(documents) == 1 and len(questions) == 1
    assert questions[0]["answers"] == ["b"]
    assert "A. Guesses" in questions[0]["question"]
    assert "B. Evidence" in questions[0]["question"]
    assert questions[0]["evidence_construction"]["method"] == "lexical_sentence_match_draft"
    assert documents[0]["split"] == "external"
    assert manifest["license"] == "CC BY-NC 3.0 (bundled README)"
    assert manifest["license_status"] == "conflict_disclosed_noncommercial_use_only"
    expected_readme_sha = hashlib.sha256(
        "Creative Commons Attribution – Non-Commerical 3.0".encode()).hexdigest()
    assert manifest["bundled_readme_sha256"] == expected_readme_sha
    assert documents[0]["license_source_sha256"] == expected_readme_sha
    assert documents[0]["license_source_member"] == "tqa_train_val_test/README.md"
    assert manifest["human_reviewed"] is False
    assert manifest["diagram_questions_included"] is False
    with pytest.raises(ValueError, match="offset"):
        prepare_tqa(archive, tmp_path / "out_of_range", lesson_offset=1)
