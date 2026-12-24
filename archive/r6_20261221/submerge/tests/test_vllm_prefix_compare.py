import json
import subprocess
import sys


def _row(enabled, throughput, ttft, tpot, memory):
    return {"status": "production_server_smoke_pass", "model": "m", "n_requests": 4,
            "concurrency": 2, "max_tokens": 16, "prompt_mode": "shared",
            "enable_prefix_caching": enabled,
            "command": ["--enable-prefix-caching" if enabled else "--no-enable-prefix-caching"],
            "throughput_requests_per_s": throughput / 16,
            "throughput_completion_tokens_per_s": throughput,
            "ttft_ms": {"p50": ttft}, "tpot_ms": {"p50": tpot},
            "gpu_memory_used_mib_max": memory}


def test_prefix_compare_uses_shared_aligned_baseline(tmp_path):
    disabled = _row(False, 100.0, 200.0, 20.0, 10000)
    enabled = _row(True, 150.0, 100.0, 18.0, 11000)
    (tmp_path / "disabled.json").write_text(json.dumps(disabled))
    (tmp_path / "enabled.json").write_text(json.dumps(enabled))
    out = tmp_path / "comparison.json"
    subprocess.run([sys.executable, "scripts/rev7_vllm_prefix_compare.py",
                    "--disabled", str(tmp_path / "disabled.json"),
                    "--enabled", str(tmp_path / "enabled.json"), "--out", str(out)],
                   check=True, capture_output=True)
    result = json.loads(out.read_text())
    assert result["throughput_tokens_ratio_enabled_over_disabled"] == 1.5
    assert result["ttft_p50_ratio_enabled_over_disabled"] == 0.5
    assert result["gpu_peak_delta_mib_enabled_minus_disabled"] == 1000
    assert result["submerge_gain_claim_allowed"] is False


def test_prefix_compare_rejects_unenforced_disable_flag(tmp_path):
    disabled = _row(False, 100.0, 200.0, 20.0, 10000)
    disabled["command"] = []
    enabled = _row(True, 150.0, 100.0, 18.0, 11000)
    (tmp_path / "disabled.json").write_text(json.dumps(disabled))
    (tmp_path / "enabled.json").write_text(json.dumps(enabled))
    result = subprocess.run([sys.executable, "scripts/rev7_vllm_prefix_compare.py",
                             "--disabled", str(tmp_path / "disabled.json"),
                             "--enabled", str(tmp_path / "enabled.json"),
                             "--out", str(tmp_path / "comparison.json")], capture_output=True)
    assert result.returncode != 0
    assert not (tmp_path / "comparison.json").exists()
