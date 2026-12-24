#!/usr/bin/env python
"""比较同负载下 vLLM prefix caching 启用/关闭的生产栈基线。"""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--disabled", required=True)
    parser.add_argument("--enabled", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    disabled = json.loads(Path(args.disabled).read_text())
    enabled = json.loads(Path(args.enabled).read_text())
    for name, row in (("disabled", disabled), ("enabled", enabled)):
        if row.get("status") != "production_server_smoke_pass":
            raise SystemExit(f"incomplete prefix baseline: {name}")
    if disabled.get("enable_prefix_caching") is not False or enabled.get("enable_prefix_caching") is not True:
        raise SystemExit("prefix cache flags do not match the intended arms")
    if "--no-enable-prefix-caching" not in disabled.get("command", []) \
            or "--enable-prefix-caching" not in enabled.get("command", []):
        raise SystemExit("server commands do not explicitly enforce the intended prefix cache arms")
    for field in ("model", "n_requests", "concurrency", "max_tokens", "prompt_mode"):
        if disabled.get(field) != enabled.get(field):
            raise SystemExit(f"prefix baseline mismatch: {field}")
    if disabled["prompt_mode"] != "shared":
        raise SystemExit("prefix comparison requires shared prompt mode")
    result = {
        "status": "prefix_baseline_complete",
        "prefix_flags_verified_in_server_command": True,
        "submerge_gain_claim_allowed": False,
        "throughput_requests_ratio_enabled_over_disabled": enabled["throughput_requests_per_s"] /
            disabled["throughput_requests_per_s"],
        "throughput_tokens_ratio_enabled_over_disabled": enabled["throughput_completion_tokens_per_s"] /
            disabled["throughput_completion_tokens_per_s"],
        "ttft_p50_ratio_enabled_over_disabled": enabled["ttft_ms"]["p50"] /
            disabled["ttft_ms"]["p50"],
        "tpot_p50_ratio_enabled_over_disabled": enabled["tpot_ms"]["p50"] /
            disabled["tpot_ms"]["p50"],
        "gpu_peak_delta_mib_enabled_minus_disabled": enabled["gpu_memory_used_mib_max"] -
            disabled["gpu_memory_used_mib_max"],
        "notes": ["same shared long-prefix workload, model, decode settings and client concurrency",
                  "prefix caching is an independent baseline, not evidence for SubMerge gains"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
