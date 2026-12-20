import json
import sys
from types import SimpleNamespace

import pytest

from submerge.eval.vllm_cold_schedule import cold_cohort_map, install_cold_cohort_schedule


def _workload(path):
    rows = [{"expected_path": "submerge", "cohort_id": "cold-a", "prompt_token_ids": [11, 12]},
            {"expected_path": "submerge", "cohort_id": "cold-a", "prompt_token_ids": [21, 22]},
            {"expected_path": "prefix_only", "cohort_id": "prefix-a", "prompt_token_ids": [99]}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def test_cold_cohort_barrier_waits_for_pair_and_running_requests(tmp_path, monkeypatch):
    rows = _workload(tmp_path / "workload.jsonl")
    armed = tmp_path / "armed.flag"
    armed.touch()
    monkeypatch.setenv("SUBMERGE_COLD_COHORT", "1")
    monkeypatch.setenv("SUBMERGE_SHADOW_ARMED_FILE", str(armed))
    monkeypatch.setenv("SUBMERGE_COLD_WORKLOAD", str(tmp_path / "workload.jsonl"))

    class Scheduler:
        def schedule(self):
            self.calls += 1
            return "scheduled"

    class Output:
        @staticmethod
        def make_empty():
            return "empty"

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler",
                        SimpleNamespace(Scheduler=Scheduler))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.output",
                        SimpleNamespace(SchedulerOutput=Output))
    install_cold_cohort_schedule()
    scheduler = Scheduler()
    scheduler.running = []
    scheduler.calls = 0
    scheduler.waiting = [SimpleNamespace(prompt_token_ids=rows[0]["prompt_token_ids"])]
    assert scheduler.schedule() == "empty"
    scheduler.waiting.append(SimpleNamespace(prompt_token_ids=rows[1]["prompt_token_ids"]))
    assert scheduler.schedule() == "scheduled"
    scheduler.running = [object()]
    scheduler.waiting = scheduler.waiting[:1]
    with pytest.raises(RuntimeError, match="split after admission"):
        scheduler.schedule()
    scheduler.waiting = []
    assert scheduler.schedule() == "scheduled"
    assert scheduler.calls == 2


def test_cold_cohort_map_requires_two_members(tmp_path):
    _workload(tmp_path / "workload.jsonl")
    assert set(cold_cohort_map(tmp_path / "workload.jsonl").values()) == {"cold-a"}
    (tmp_path / "bad.jsonl").write_text(json.dumps(
        {"expected_path": "submerge", "cohort_id": "cold-a", "prompt_token_ids": [1]}) + "\n")
    with pytest.raises(ValueError, match="exactly two"):
        cold_cohort_map(tmp_path / "bad.jsonl")
