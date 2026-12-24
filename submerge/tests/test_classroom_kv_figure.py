import json

from scripts.rev7_classroom_kv_figure import (figure_values, render, render_repeated,
                                              repeat_figure_values)


def _arm(ttft, capacity, external=1152):
    return {"ttft_ms": {"p50": ttft}, "kv_cache_size_tokens": capacity,
            "target_after_eviction": {"ttft_ms": ttft, "external_hit_tokens": external}}


def _inputs():
    precision = {"arms": {
        "bf16_no_prefix": _arm(110.0, 0),
        "bf16_prefix": _arm(31.0, 19062),
        "bf16_prefix_fp8kv": _arm(36.0, 15080),
        "fp8_prefix_bf16kv": _arm(35.0, 34028),
        "fp8_prefix_fp8kv": _arm(35.0, 33698),
    }}
    eviction = {"arms": {
        "eviction_no_prefix": _arm(108.0, 0),
        "eviction_native_prefix": _arm(109.0, 0),
        "eviction_cpu": _arm(35.0, 0),
        "eviction_disk": _arm(61.0, 0),
    }}
    return precision, eviction


def test_classroom_figure_uses_measured_capacity_and_external_hits():
    values = figure_values(*_inputs())
    assert values["prefix_ttft_ms"] == [110.0, 31.0]
    assert values["capacity_tokens"] == [19062, 15080, 34028, 33698]
    assert values["external_hit_tokens"] == [1152, 1152]


def test_classroom_figure_renders_png_from_audit_records(tmp_path):
    precision, eviction = _inputs()
    left = tmp_path / "precision.json"
    right = tmp_path / "eviction.json"
    left.write_text(json.dumps(precision))
    right.write_text(json.dumps(eviction))
    out = tmp_path / "figure.png"
    result = render(left, right, out)
    assert result["status"] == "classroom_kv_figure_complete"
    assert out.read_bytes().startswith(b"\x89PNG")


def _repeat_summary(names):
    arms = {}
    for index, name in enumerate(names):
        observations = [100.0 - 10 * index + offset * 0.1 for offset in range(20)]
        mean = sum(observations) / len(observations)
        variance = sum((value - mean) ** 2 for value in observations) / (len(observations) - 1)
        arms[name] = {
            "n_independent_processes": 10, "n_request_observations": 20,
            "output_ids_stable_across_rounds": True,
            "ttft_ms": {"n": 20, "mean": mean, "sd": variance ** 0.5,
                        "median": mean, "min": min(observations), "max": max(observations),
                        "values": observations},
            "local_hit_tokens_total": 23040 if name == "bf16_prefix" else 0,
            "external_hit_tokens_total": 11520 if name in ("eviction_cpu", "eviction_disk") else 0,
        }
    return {"status": "classroom_repeat_complete", "n_rounds": 10, "arms": arms}


def test_repeated_figure_uses_all_observations_and_sample_sd(tmp_path):
    native = _repeat_summary(["bf16_no_prefix", "bf16_prefix"])
    eviction = _repeat_summary(["eviction_no_prefix", "eviction_native_prefix",
                                "eviction_cpu", "eviction_disk"])
    precision, _ = _inputs()
    values = repeat_figure_values(native, eviction, precision)
    assert [item["n"] for item in values["ttft"]] == [20] * 6
    paths = []
    for name, payload in [("native", native), ("eviction", eviction), ("precision", precision)]:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload))
        paths.append(path)
    out = tmp_path / "repeated.png"
    result = render_repeated(*paths, out)
    assert result["status"] == "classroom_kv_repeated_figure_complete"
    assert out.read_bytes().startswith(b"\x89PNG")
