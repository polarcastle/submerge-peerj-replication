#!/usr/bin/env python
"""Audit compressed-PD feasibility at a native-BF16-failed reserved pool size."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_pd_nixl_smoke import cache_config_summary


def audit(native_failure: Path, native_repeat: Path, compressed_repeat: Path) -> dict:
    failure = json.loads((native_failure / "run_state.json").read_text())
    failure_protocol = json.loads((native_failure / "protocol.json").read_text())
    failure_log = (native_failure / "producer" / "server.log").read_text()
    native_protocol = json.loads((native_repeat / "protocol.json").read_text())
    native_summary = json.loads((native_repeat / "summary.json").read_text())
    compressed_summary = json.loads((compressed_repeat / "summary.json").read_text())
    compressed_protocol = json.loads((compressed_repeat / "protocol.json").read_text())
    native_pool = int(native_protocol["kv_cache_memory_bytes"])
    compressed_pool = int(compressed_protocol["kv_cache_memory_bytes"])
    round_state = json.loads((compressed_repeat / "round_00" / "run_state.json").read_text())
    observed = cache_config_summary((compressed_repeat / "round_00" / "consumer" /
                                    "metrics.prom").read_text())
    checks = {
        "native_small_pool_failed_before_inference":
            failure["status"] == "pd_nixl_smoke_failed" and "0.21 GiB KV cache is needed" in failure_log,
        "native_reference_complete": native_summary["status"] == "pd_nixl_repeat_complete"
            and native_summary["outputs_stable_and_match_aggregate"] is True,
        "compressed_complete": compressed_summary["status"] == "pd_nixl_repeat_complete"
            and compressed_summary["outputs_stable_and_match_aggregate"] is True,
        "compressed_output_matches_native": compressed_summary["outputs_stable_and_match_aggregate"],
        "actual_compressed_pool_matches_protocol":
            int(observed["kv_cache_memory_bytes"]) == compressed_pool,
        "smaller_than_native": compressed_pool < native_pool,
    }
    return {"status": "pd_pool_feasibility_audit_pass" if all(checks.values())
            else "pd_pool_feasibility_audit_failed", "checks": checks,
            "native_failed_pool_bytes": int(failure_protocol["kv_cache_memory_bytes"]),
            "native_reference_pool_bytes": native_pool,
            "compressed_pool_bytes": compressed_pool,
            "reserved_pool_reduction_per_engine": (native_pool - compressed_pool) / native_pool,
            "native_ttft_ms": native_summary["ttft_ms"],
            "compressed_ttft_ms": compressed_summary["ttft_ms"],
            "native_tpot_ms": native_summary["tpot_ms"],
            "compressed_tpot_ms": compressed_summary["tpot_ms"],
            "native_nixl_bytes": native_summary["consumer_nixl_bytes_transferred"],
            "compressed_nixl_bytes": compressed_summary["consumer_nixl_bytes_transferred"],
            "scope": "reserved-pool feasibility with identical prompt and output checks",
            "physical_allocator_saving_claimed": False,
            "production_performance_claim_allowed": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native_failure", required=True)
    parser.add_argument("--native_repeat", required=True)
    parser.add_argument("--compressed_repeat", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = audit(Path(args.native_failure), Path(args.native_repeat),
                   Path(args.compressed_repeat))
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite pool audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pd_pool_feasibility_audit_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
