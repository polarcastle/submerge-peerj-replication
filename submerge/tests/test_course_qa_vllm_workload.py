import hashlib
import json

import pytest

from scripts.rev7_course_qa_vllm_workload import build_course_workload
from submerge.eval.course_qa_quality import select_quality_cohorts
from submerge.eval.serving_workload import course_qa_serving_requests
from submerge.eval.vllm_request_registry import load_prompt_registry
from submerge.workloads.course_qa import read_jsonl, write_dataset
from submerge.tests.test_course_qa import DummyTokenizer, _sources


def _plan(dataset, directory):
    _, cohorts, _ = select_quality_cohorts(dataset, "development", selection="primary")
    plans = []
    for cohort in cohorts:
        master = cohort["request_ids"][0]
        members = {}
        for request_id in cohort["request_ids"]:
            members[request_id] = {"layer_mask": None if request_id == master else {"0": True}}
        plans.append({"cohort_id": cohort["cohort_id"], "master_request_id": master,
                      "members": members})
    directory.mkdir()
    encoded = json.dumps(plans, sort_keys=True, ensure_ascii=False).encode()
    (directory / "plans.jsonl").write_text("".join(
        json.dumps(plan, ensure_ascii=False, sort_keys=True) + "\n" for plan in plans))
    (directory / "plan_manifest.json").write_text(json.dumps({
        "status": "course_qa_replay_plan_frozen", "split": "development",
        "labels_used": False, "test_tuning_allowed": False,
        "plans_sha256": hashlib.sha256(encoded).hexdigest()}))
    return plans


def test_course_vllm_registry_and_serving_adapter_are_aligned(tmp_path):
    dataset = tmp_path / "dataset"
    write_dataset(*_sources(), DummyTokenizer(), dataset)
    plans = _plan(dataset, tmp_path / "plans")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": {"theta": 10000}}}))
    (model / "tokenizer_config.json").write_text("{}")
    registry_path = tmp_path / "run/registry.json"
    protocol = build_course_workload(str(model), DummyTokenizer(), str(dataset), "development",
                                     str(tmp_path / "plans"), registry_path)
    assert protocol["status"] == "course_qa_serving_protocol_frozen"
    assert protocol["n_requests"] == 4
    assert protocol["expected_states"] == 5
    assert protocol["merge_policy"] == "frozen_rc_psm"
    workload = read_jsonl(tmp_path / "run/workload.jsonl")
    registry = load_prompt_registry(registry_path)
    assert len(registry.registrations) == 4
    for row in workload:
        registration = registry.lookup(row["prompt_token_ids"])
        assert registration is not None
        assert registration.merge_policy == "frozen_rc_psm"
        assert registration.plan_sha256 == protocol["plan_sha256"]
        if registration.envelope.request_id == registration.master_request_id:
            assert registration.layer_mask is None
        else:
            assert registration.layer_mask == ((0, True),)
    serving = course_qa_serving_requests(dataset, DummyTokenizer(), split="development",
                                         n_requests=4, max_input_tokens=16384,
                                         max_total_tokens=22100)
    assert [row["request_id"] for row in serving] == [row["request_id"] for row in workload]
    assert [row["prompt_token_ids"] for row in serving] == [row["prompt_token_ids"] for row in workload]
    with pytest.raises(FileExistsError):
        build_course_workload(str(model), DummyTokenizer(), str(dataset), "development",
                              str(tmp_path / "plans"), registry_path)
    assert plans


def test_course_serving_test_guard_and_input_cap(tmp_path):
    dataset = tmp_path / "dataset"
    write_dataset(*_sources(), DummyTokenizer(), dataset)
    with pytest.raises(ValueError, match="allow_test"):
        course_qa_serving_requests(dataset, DummyTokenizer(), split="test", n_requests=4)
    with pytest.raises(ValueError, match="input cap"):
        course_qa_serving_requests(dataset, DummyTokenizer(), split="development",
                                   n_requests=4, max_input_tokens=2)
