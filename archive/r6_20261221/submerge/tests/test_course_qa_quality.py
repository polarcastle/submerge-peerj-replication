import json

import pytest

from scripts.rev7_course_qa_analyze import create_labels
from submerge.eval.course_qa_quality import score_answer, select_quality_cohorts
from submerge.workloads.course_qa import read_jsonl, write_dataset
from submerge.tests.test_course_qa import DummyTokenizer, _sources


def test_quality_selection_covers_primary_panel_and_pairs(tmp_path):
    dataset = tmp_path / "dataset"
    write_dataset(*_sources(), DummyTokenizer(), dataset)
    requests, primary, _ = select_quality_cohorts(dataset, "development", selection="primary")
    assert len(primary) == 2
    assert len({request_id for cohort in primary for request_id in cohort["evaluation_request_ids"]}) == 4
    assert all(cohort["group_size"] == 2 for cohort in primary)
    _, panel, _ = select_quality_cohorts(dataset, "development", selection="length_panel")
    assert len(panel) == 8
    assert sum(len(cohort["evaluation_request_ids"]) for cohort in panel) == 16
    _, pair_cohorts, _ = select_quality_cohorts(dataset, "development", selection="pairs")
    assert len(pair_cohorts) == 28
    assert all(cohort["group_size"] == 2 for cohort in pair_cohorts)
    _, one, _ = select_quality_cohorts(dataset, "development", selection="primary", max_cohorts=1)
    assert len(one) == 1
    assert requests


def test_answer_scoring_and_numeric_tolerance():
    exact = score_answer("The answer is 42", ["42"], "fact")
    assert exact["qa_f1"] > 0 and exact["exact_match"] == 0.0
    assert score_answer("42", ["42"], "fact")["exact_match"] == 1.0
    assert score_answer("42.0001", ["42"], "calculation", numeric_tolerance=0.001)[
        "numeric_exact_match"] == 1.0
    assert score_answer("42.1", ["42"], "calculation", numeric_tolerance=0.001)[
        "numeric_exact_match"] == 0.0
    with pytest.raises(ValueError):
        score_answer("42", [], "fact")


def _write_reference_arm(root, arm, pair, merged_member):
    directory = root / arm
    directory.mkdir(parents=True)
    rows = []
    for request_id in (pair["request_id_a"], pair["request_id_b"]):
        rows.append({"sample_id": request_id, "cohort_id": pair["pair_id"],
                     "evaluated_for_selection": True, "source_group_ids": pair["source_group_ids"],
                     "output_text": "42", "merge_hit": arm == "merge_reference" and request_id == merged_member})
    (directory / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / "summary.json").write_text(json.dumps({
        "status": "course_qa_quality_arm_complete", "arm": arm, "split": "development",
        "selection": "pairs", "records_sha256": arm + "_hash"}))
    (directory / "protocol.json").write_text(json.dumps({
        "selection_cohort_ids": [pair["pair_id"]], "max_new_tokens": 128}))


def test_reference_labels_use_only_the_merged_member(tmp_path):
    dataset = tmp_path / "dataset"
    write_dataset(*_sources(), DummyTokenizer(), dataset)
    pairs = read_jsonl(dataset / "pairs.jsonl")
    pair = next(row for row in pairs if row["pair_type"] == "C1_same_document")
    root = tmp_path / "outputs"
    for arm in ("fullkv", "svd_only", "merge_reference"):
        _write_reference_arm(root, arm, pair, pair["request_id_b"])
    summary = create_labels(root, dataset, tmp_path / "labels")
    labels = read_jsonl(tmp_path / "labels/labels.jsonl")
    assert summary["status"] == "course_qa_aligned_labels_complete"
    assert len(labels) == 1 and labels[0]["safe"] is True
    assert labels[0]["member_request_id"] == pair["request_id_b"]
    assert labels[0]["quality_svd_only"] == 1.0
    assert labels[0]["quality_reference_merge"] == 1.0
    protocol = json.loads((tmp_path / "labels/label_protocol_frozen.json").read_text())
    assert protocol["test_tuning_allowed"] is False
