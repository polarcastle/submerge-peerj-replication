import json
import subprocess
import sys

import pytest

from scripts.rev7_vllm_resource_summary import _validate_fixed_decode_records, _validate_repeated_records


def test_resource_summary_respects_14gib_limit(tmp_path):
    for concurrency, tokens, memory in ((2, 100.0, 10000), (4, 180.0, 13000), (8, 240.0, 15000)):
        directory = tmp_path / f"http_c{concurrency:02d}"
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps({
            "status": "production_server_smoke_pass",
            "throughput_requests_per_s": tokens / 16,
            "throughput_completion_tokens_per_s": tokens,
            "ttft_ms": {}, "tpot_ms": {}, "e2e_ms": {},
            "gpu_memory_used_mib_max": memory,
        }))
    subprocess.run([sys.executable, "scripts/rev7_vllm_resource_summary.py",
                    "--root", str(tmp_path)], check=True, capture_output=True)
    result = json.loads((tmp_path / "resource_summary.json").read_text())
    assert result["recommended_concurrency"] == 4
    assert [row["within_14gib"] for row in result["rows"]] == [True, True, False]


def test_repeated_summary_checks_token_workload_and_round_ranges(tmp_path):
    directory = tmp_path / "http_c02"
    directory.mkdir()
    row = {
        "status": "production_server_smoke_pass", "n_requests": 2,
        "repetitions": 3, "warmup_requests": 1, "n_ok": 6, "n_failed": 0,
        "throughput_requests_per_s": 6.0, "throughput_completion_tokens_per_s": 96.0,
        "ttft_ms": {}, "tpot_ms": {}, "e2e_ms": {}, "gpu_memory_used_mib_max": 10000,
        "workload_sha256": "aligned",
        "rounds": [{"throughput_completion_tokens_per_s": value, "n_failed": 0}
                   for value in (90.0, 100.0, 95.0)],
    }
    (directory / "summary.json").write_text(json.dumps(row))
    workload = [{"prompt_sha256": "a", "prompt_tokens": 5},
                {"prompt_sha256": "b", "prompt_tokens": 7}]
    records = [{"status": "ok", "phase": "measurement", "repetition": repetition,
                "prompt_tokens": item["prompt_tokens"], "workload": item}
               for repetition in range(3) for item in workload]
    for name, data in (("workload", workload), ("records", records),
                       ("warmup_records", [{"phase": "warmup", "status": "ok"}])):
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in data))
    _validate_repeated_records(directory, row)
    subprocess.run([sys.executable, "scripts/rev7_vllm_resource_summary.py",
                    "--root", str(tmp_path), "--levels", "2", "--min_repetitions", "3"],
                   check=True, capture_output=True)
    result = json.loads((tmp_path / "resource_summary.json").read_text())
    assert result["rows"][0]["throughput_repetition_min_tokens_per_s"] == 90.0
    assert result["rows"][0]["throughput_repetition_max_tokens_per_s"] == 100.0
    assert result["goodput_evaluated"] is False
    records[0]["prompt_tokens"] += 1
    (directory / "records.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in records))
    with pytest.raises(SystemExit, match="frozen token workload"):
        _validate_repeated_records(directory, row)


def test_fixed_decode_validation_rejects_early_eos(tmp_path):
    (tmp_path / "records.jsonl").write_text(
        json.dumps({"phase": "measurement", "completion_tokens": 128}) + "\n")
    _validate_fixed_decode_records(tmp_path, 128)
    (tmp_path / "records.jsonl").write_text(
        json.dumps({"phase": "measurement", "completion_tokens": 127}) + "\n")
    with pytest.raises(SystemExit, match="exactly 128"):
        _validate_fixed_decode_records(tmp_path, 128)
