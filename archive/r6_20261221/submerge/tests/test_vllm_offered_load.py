import json
import subprocess
import sys

import pytest

from scripts.rev7_vllm_offered_load import _validate_run
from scripts.rev7_vllm_server_bench import _arrival_offsets


def _source(tmp_path):
    root = tmp_path / "calibration"
    directory = root / "http_c02"
    directory.mkdir(parents=True)
    baseline = {
        "status": "production_server_smoke_pass", "model": "fake-model",
        "prompt_mode": "hardmerge", "split": "development", "dataset": "frozen",
        "enable_prefix_caching": False, "command": ["--max-model-len", "640",
                                                       "--no-enable-prefix-caching"],
        "max_tokens": 128, "max_input_tokens": 512, "concurrency": 2,
        "throughput_requests_per_s": 8.0, "workload_sha256": "source-workload",
    }
    (directory / "summary.json").write_text(json.dumps(baseline))
    resource = {"status": "resource_sweep_complete", "min_repetitions": 3,
                "recommended_concurrency": 2}
    path = root / "resource_summary.json"
    path.write_text(json.dumps(resource))
    return path


def _write_valid_run(run, plan):
    directory = run["out_dir"]
    directory.mkdir(parents=True)
    n = plan["n_requests"]
    workload = [{"prompt_sha256": f"p{i}", "prompt_tokens": 5 + i} for i in range(n)]
    records = [{"status": "ok", "phase": "measurement", "repetition": repetition,
                "prompt_tokens": item["prompt_tokens"], "workload": item}
               for repetition in range(plan["repetitions"]) for item in workload]
    for name, rows in (("workload", workload), ("records", records),
                       ("warmup_records", [{"phase": "warmup", "status": "ok"}])):
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
    rounds = []
    for index in range(plan["repetitions"]):
        seed = plan["arrival_seed"] + index
        offsets = _arrival_offsets(n, run["arrival_rate"], seed)
        digest = __import__("hashlib").sha256(
            json.dumps(offsets, separators=(",", ":")).encode()).hexdigest()
        rounds.append({"arrival_seed": seed, "arrival_schedule_sha256": digest, "n_failed": 0})
    summary = {
        "status": "production_server_smoke_pass", "model": plan["model"],
        "n_requests": n, "concurrency": run["concurrency"], "max_tokens": 128,
        "prompt_mode": "hardmerge", "split": "development",
        "repetitions": plan["repetitions"], "warmup_requests": plan["warmup_requests"],
        "arrival_rate_requests_per_s": run["arrival_rate"], "arrival_seed": plan["arrival_seed"],
        "offered_load_fraction": run["fraction"], "client_max_inflight": run["concurrency"],
        "enable_prefix_caching": False, "n_ok": n * plan["repetitions"], "n_failed": 0,
        "workload_sha256": "aligned", "rounds": rounds,
    }
    (directory / "summary.json").write_text(json.dumps(summary))
    return summary


def test_offered_load_plan_is_frozen_before_execution(tmp_path):
    source = _source(tmp_path)
    out = tmp_path / "offered"
    command = [sys.executable, "scripts/rev7_vllm_offered_load.py",
               "--source", str(source), "--out_dir", str(out),
               "--fractions", "0.25,0.5", "--n_requests", "4",
               "--repetitions", "3", "--warmup_requests", "1", "--plan_only"]
    subprocess.run(command, check=True, capture_output=True)
    plan = json.loads((out / "protocol.json").read_text())
    assert [run["fraction"] for run in plan["runs"]] == [0.25, 0.5]
    assert [run["arrival_rate"] for run in plan["runs"]] == [2.0, 4.0]
    assert plan["goodput_evaluated"] is False
    assert not (out / "summary.json").exists()
    assert all("--no-enable_prefix_caching" in run["command"] for run in plan["runs"])
    changed = command.copy()
    changed[changed.index("0.25,0.5")] = "0.75"
    result = subprocess.run(changed, capture_output=True)
    assert result.returncode != 0
    assert json.loads((out / "protocol.json").read_text())["plan_sha256"] == plan["plan_sha256"]


def test_offered_load_run_validates_records_and_arrival_schedule(tmp_path):
    source = _source(tmp_path)
    out = tmp_path / "offered"
    subprocess.run([sys.executable, "scripts/rev7_vllm_offered_load.py",
                    "--source", str(source), "--out_dir", str(out), "--fractions", "0.25",
                    "--n_requests", "4", "--repetitions", "3", "--warmup_requests", "1",
                    "--plan_only"], check=True, capture_output=True)
    plan = json.loads((out / "protocol.json").read_text())
    run = plan["runs"][0]
    run["out_dir"] = tmp_path / "run"
    summary = _write_valid_run(run, plan)
    _validate_run(run["out_dir"], summary, run, plan)
    summary["rounds"][0]["arrival_seed"] += 1
    with pytest.raises(SystemExit, match="arrival schedule mismatch"):
        _validate_run(run["out_dir"], summary, run, plan)
