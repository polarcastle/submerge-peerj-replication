import hashlib
import json
import re

import pytest

from scripts.rev7_course_qa_multisource import audit_run, freeze_selection, generate_sources
from submerge.analysis.course_qa import build_paired_rows, paired_summary
from submerge.workloads.course_qa import read_jsonl, write_dataset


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
        assert kwargs["enable_thinking"] is False
        return {"input_ids": self._ids(messages[0]["content"]) + [1001, 1002, 1003, 1004]}


def _dataset(tmp_path):
    source = tmp_path / "source"
    generate_sources(source, words_per_document=4000)
    dataset = tmp_path / "dataset"
    documents = read_jsonl(source / "documents.jsonl")
    questions = read_jsonl(source / "questions.jsonl")
    write_dataset(documents, questions, [], DummyTokenizer(), dataset,
                  context_policy="shared_document")
    selection_path = tmp_path / "selection.json"
    selection = freeze_selection(dataset, selection_path)
    return dataset, selection_path, selection


def test_multisource_freezes_exhaustive_disjoint_pairs_and_group4(tmp_path):
    dataset, selection_path, selection = _dataset(tmp_path)
    assert selection["n_source_document_clusters"] == 12
    assert selection["eligible_pair_count"] == 24
    assert selection["included_pair_count"] == 24
    assert selection["excluded_pair_count"] == selection["candidate_pair_count"] - 24
    assert len(selection["selected_group4_ids"]) == 12
    requests = {row["request_id"]: row for row in read_jsonl(dataset / "requests.jsonl")}
    pair_rows = [row for row in read_jsonl(dataset / "pairs.jsonl")
                 if row["pair_id"] in set(selection["selected_pair_ids"])]
    paired = [request_id for row in pair_rows
              for request_id in (row["request_id_a"], row["request_id_b"])]
    assert len(paired) == len(set(paired)) == 48
    assert all(row["identical_context"] and not row["identical_prompt"] for row in pair_rows)
    assert all(requests[request_id]["construction"]["actual_chat_tokens"] <= 2048
               for request_id in paired)
    assert selection["natural_course_material"] is False
    assert selection["population_or_natural_course_inference_allowed"] is False
    with pytest.raises(FileExistsError):
        freeze_selection(dataset, selection_path)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _fake_quality(run_root, dataset, selection, design):
    quality_root = run_root / f"{design}_quality"
    pairs = {row["pair_id"]: row for row in read_jsonl(dataset / "pairs.jsonl")}
    cohorts = {row["cohort_id"]: row for row in read_jsonl(dataset / "cohorts.jsonl")}
    requests = {row["request_id"]: row for row in read_jsonl(dataset / "requests.jsonl")}
    selected = selection["selected_pair_ids"] if design == "pairs" else selection["selected_group4_ids"]
    plan_sha = hashlib.sha256(design.encode()).hexdigest()
    by_arm = {"fullkv": [], "svd_only": [], "submerge": []}
    for cohort_id in selected:
        cohort = cohorts[cohort_id] if design == "group4" else {
            "request_ids": [pairs[cohort_id]["request_id_a"], pairs[cohort_id]["request_id_b"]]}
        for index, request_id in enumerate(cohort["request_ids"]):
            request = requests[request_id]
            for arm in by_arm:
                is_master = index == 0
                by_arm[arm].append({
                    "sample_id": request_id, "question_id": request["construction"]["question_id"],
                    "course_id": request["construction"]["course_id"], "split": "validation",
                    "question_type": request["construction"]["question_type"],
                    "difficulty": request["construction"]["difficulty"], "length_target": 2048,
                    "source_group_ids": request["construction"]["source_group_ids"],
                    "task_score": 1.0, "req_bytes": {"fullkv": 200, "svd_only": 100, "submerge": 90}[arm],
                    "output_token_ids": [1, 2], "output_text": "answer",
                    "prompt_sha256": request["construction"]["prompt_sha256"], "prompt_tokens": 2048,
                    "cohort_id": cohort_id, "human_score": None, "is_master": is_master,
                    "merge_hit": arm == "submerge" and not is_master, "policy_reject": False,
                    "layer_mask": None if is_master else {str(layer): True for layer in range(8)},
                    "prefill_ms": 10.0, "reconstruct_overhead_ms": 0.5, "tpot_ms": 20.0,
                })
    rows = build_paired_rows(by_arm)
    arms = {}
    for arm, records in by_arm.items():
        protocol = {"selection_cohort_ids": selected, "rK": 96, "rV": 128, "eta": 0.15,
                    "max_new_tokens": 128, "test_tuning_allowed": False,
                    "plan_sha256": plan_sha if arm == "submerge" else None}
        _write_json(quality_root / arm / "protocol.json", protocol)
        _write_json(quality_root / arm / "summary.json", {"status": "course_qa_quality_arm_complete"})
        with (quality_root / arm / "records.jsonl").open("w") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        arms[arm] = {"mean_qa_f1": 1.0}
    _write_json(quality_root / "comparison.json", {
        "n_samples": 48, "primary": paired_summary(rows, n_boot=50), "arms": arms, "records": rows})
    _write_json(run_root / f"{design}_plan/plan_manifest.json", {
        "frozen_thresholds_sha256": "5398a6940a77594e189ce1c0131505dfd06a7ce2fa59bbe3ddf4b405472b5e49",
        "cohort_ids": selected, "plans_sha256": plan_sha})


def test_multisource_audit_requires_frozen_selection_and_separates_quality_fields(tmp_path):
    dataset, selection_path, selection = _dataset(tmp_path)
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "dataset").symlink_to(dataset, target_is_directory=True)
    for design in ("pairs", "group4"):
        _fake_quality(run_root, dataset, selection, design)
    _write_json(run_root / "features/summary.json", {
        "n_unique_requests": 48, "rank": 96, "max_tokens": 16384,
        "n_prefill_feature_calls": 48, "total_prefill_feature_ms": 480.0,
        "max_peak_memory_mib": 1000, "feature_cache_bytes": 1234})
    audit_path = tmp_path / "audit.json"
    result = audit_run(run_root, selection_path, audit_path)
    assert result["status"] == "course_qa_multisource_audit_pass"
    assert result["primary_within_generator_gate_pass"] is True
    saved = json.loads(audit_path.read_text())
    assert saved["results"]["pairs"]["cohorts"]["merged_member_layers"] == 192
    assert saved["results"]["group4"]["cohorts"]["merged_member_layers"] == 288
    assert saved["human_answer_reviewed"] is False
    assert len(saved["results"]["pairs"]["per_source_document"]) == 12
    protocol_path = run_root / "pairs_quality/submerge/protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["selection_cohort_ids"] = protocol["selection_cohort_ids"][:-1]
    protocol_path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="frozen exhaustive selection"):
        audit_run(run_root, selection_path, tmp_path / "audit_changed.json")
