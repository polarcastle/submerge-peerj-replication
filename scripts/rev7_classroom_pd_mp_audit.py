#!/usr/bin/env python
"""Audit sequential producer/consumer reuse through a persistent LMCache MP service."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_classroom_kv_audit import _json, _token_match_records


def audit(producer: Path, consumer: Path, server_log: Path) -> dict:
    producer_state = _json(producer / "run_state.json")
    consumer_state = _json(consumer / "run_state.json")
    p_summary = _json(producer / "p_producer/summary.json")
    d_summary = _json(consumer / "d_consumer/summary.json")
    if p_summary["status"] != "production_server_smoke_pass" \
            or d_summary["status"] != "production_server_smoke_pass":
        raise ValueError("producer or consumer did not complete its serving smoke")
    if producer_state["protocol_sha256"] != consumer_state["protocol_sha256"]:
        raise ValueError("producer and consumer protocols differ")
    warm = consumer_state["arms"]["d_consumer"]["cache_metrics_warmup"]["totals"]
    external_hits = warm.get("vllm:external_prefix_cache_hits|GPU", 0.0)
    local_hits = warm.get("vllm:prefix_cache_hits|GPU", 0.0)
    server = server_log.read_text(errors="replace")
    stored = [int(value) for value in re.findall(r"Stored (\d+) of \d+ requested tokens", server)]
    retrieved = [int(value) for value in re.findall(r"Retrieved (\d+) tokens", server)]
    output = _token_match_records(producer / "p_producer/records.jsonl",
                                  consumer / "d_consumer/records.jsonl")
    persistent = consumer_state["arms"]["d_consumer"].get("persistent_storage")
    checks = {
        "producer_completed": True,
        "consumer_completed": True,
        "same_protocol": True,
        "persistent_gds_file_present": persistent is None or persistent.get("file_count", 0) > 0,
        "consumer_first_request_has_external_hits": external_hits > 0,
        "consumer_first_request_has_no_local_hits": local_hits == 0,
        "stored_tokens_observed": 1280 in stored,
        "same_tokens_retrieved": 1280 in retrieved,
        "producer_consumer_outputs_match": output["exact_token_match_rate"] == 1.0,
    }
    return {
        "status": "sequential_pd_mp_reuse_pass" if all(checks.values())
            else "sequential_pd_mp_reuse_failed",
        "checks": checks,
        "model": "Qwen2.5-3B-Instruct full-attention functional control",
        "producer_root": str(producer), "consumer_root": str(consumer),
        "producer_protocol_sha256": producer_state["protocol_sha256"],
        "consumer_warmup_local_hit_tokens": local_hits,
        "consumer_warmup_external_hit_tokens": external_hits,
        "stored_token_events": stored, "retrieved_token_events": retrieved,
        "persistent_storage": persistent,
        "output_comparison": output,
        "producer_service_baseline_mib": producer_state.get("gpu_service_baseline_mib"),
        "consumer_service_baseline_mib": consumer_state.get("gpu_service_baseline_mib"),
        "server_log_sha256": hashlib.sha256(server_log.read_bytes()).hexdigest(),
        "scope": "one GPU; sequential P/D engines; persistent LMCache MP service with "
            + ("NVMe GDS L1" if persistent else "CPU L1"),
        "online_pd_performance_claim_allowed": False,
        "multi_gpu_claim_allowed": False,
        "qwen35_hybrid_compatibility_claim_allowed": False,
        "cache_server_restart_validated": False,
        "physical_memory_saving_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--producer_root", required=True)
    parser.add_argument("--consumer_root", required=True)
    parser.add_argument("--server_log", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = audit(Path(args.producer_root), Path(args.consumer_root), Path(args.server_log))
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite P/D audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "sequential_pd_mp_reuse_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
