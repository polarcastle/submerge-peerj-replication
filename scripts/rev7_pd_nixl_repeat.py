#!/usr/bin/env python
"""Repeat the Qwen3.5 NIXL PD protocol in independent process pairs."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_classroom_repeat import distribution
from scripts.rev7_vllm_server_bench import _query_gpu_memory_mib


def aggregate(root: Path, rounds: int) -> dict:
    protocol = json.loads((root / "protocol.json").read_text())
    zero_transfer = protocol.get("required_checks", {}).get("zero_nixl_bytes_transferred", False)
    ttft, tpot, e2e, peaks, whole_release = [], [], [], [], []
    transfer_bytes, transfer_times, descriptor_counts = [], [], []
    outputs = set()
    for round_id in range(rounds):
        state = json.loads((root / f"round_{round_id:02d}" / "run_state.json").read_text())
        if state["status"] != "pd_nixl_smoke_pass":
            raise ValueError(f"PD repeat failed: {round_id}")
        record = json.loads((root / f"round_{round_id:02d}" / "decode_record.json").read_text())
        ttft.append(record["ttft_ms"])
        tpot.append(record["tpot_ms"])
        e2e.append(record["e2e_ms"])
        peaks.append(state["gpu_memory_used_mib_max"])
        whole_release.append(state["producer_exit"]["whole_card_reduction_mib"])
        transfer = state["consumer_nixl_transfer"]
        transfer_bytes.append(transfer["bytes_transferred"])
        transfer_times.append(transfer["transfer_time_seconds"])
        descriptor_counts.append(transfer["descriptors"])
        outputs.add(tuple(state["decode_output_token_ids"]))
        transfer_valid = transfer["bytes_transferred"] == 0 \
            and state["consumer_prefix_cache"]["measurement_delta"]["local_hits"] > 0 \
            if zero_transfer else transfer["successful_transfers"] > 0 \
                and transfer["bytes_transferred"] > 0
        if not transfer_valid or not state["aggregate_exact_token_match"] \
                or state["physical_kv_reduction_claimed"] is not False \
                or state["physical_kv_pool_release_observed"] is not True \
                or state["producer_exit"]["released_producer_kv_pool_bytes"] <= 0:
            raise ValueError(f"PD output or release mismatch: {round_id}")
    if len(outputs) != 1:
        raise ValueError("PD outputs differ across repeated processes")
    return {
        "status": "pd_nixl_repeat_complete", "n_independent_process_pairs": rounds,
        "ttft_ms": distribution(ttft), "tpot_ms": distribution(tpot),
        "e2e_ms": distribution(e2e), "whole_card_peak_mib": distribution(peaks),
        "producer_exit_whole_card_reduction_mib": distribution(whole_release),
        "consumer_nixl_bytes_transferred": distribution(transfer_bytes),
        "consumer_nixl_transfer_time_seconds": distribution(transfer_times),
        "consumer_nixl_descriptors": distribution(descriptor_counts),
        "released_producer_kv_pool_bytes_each": sorted({
            json.loads((root / f"round_{index:02d}" / "run_state.json").read_text())
            ["producer_exit"]["released_producer_kv_pool_bytes"]
            for index in range(rounds)
        }),
        "outputs_stable_and_match_aggregate": True,
        "exact_prefix_transfer_avoidance_observed": zero_transfer,
        "physical_kv_pool_release_observed_all_rounds": True,
        "physical_kv_reduction_claimed": False,
        "online_pd_performance_claim_allowed": False,
    }


def run(protocol: Path, out: Path, rounds: int, base_port: int) -> dict:
    protocol_data = json.loads(protocol.read_text())
    if rounds < 2:
        raise ValueError("PD repetition needs at least two rounds")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite PD repeat: {out}")
    out.mkdir(parents=True)
    protocol_bytes = protocol.read_bytes()
    (out / "protocol.json").write_bytes(protocol_bytes)
    state = {"status": "pd_nixl_repeat_running", "rounds": rounds,
             "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(), "completed": []}
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        for round_id in range(rounds):
            round_out = out / f"round_{round_id:02d}"
            command = [sys.executable, str(ROOT / "scripts/rev7_pd_nixl_smoke.py"),
                       "--protocol", str(protocol), "--out_dir", str(round_out)]
            # The frozen protocol's ports are reused only after both engines have exited.
            started = time.perf_counter()
            with (out / f"round_{round_id:02d}.repeat_driver.log").open("w") as log:
                completed = subprocess.run(command, cwd=ROOT, env=env,
                                           stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode != 0:
                raise RuntimeError(f"PD repeat failed: {round_id}")
            idle = _query_gpu_memory_mib()
            if idle is None or idle > 64:
                raise RuntimeError(f"GPU not idle after PD repeat: {idle} MiB")
            state["completed"].append({"round": round_id,
                                       "elapsed_ms": (time.perf_counter() - started) * 1000,
                                       "gpu_idle_mib": idle})
            (out / "run_state.json").write_text(json.dumps(state, indent=2) + "\n")
        result = aggregate(out, rounds)
        result["protocol_sha256"] = state["protocol_sha256"]
        (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result
    except Exception as exc:
        state.update({"status": "pd_nixl_repeat_failed", "error_type": type(exc).__name__,
                      "error": str(exc)})
        (out / "run_state.json").write_text(json.dumps(state, indent=2) + "\n")
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--base_port", type=int, default=0, help="unused; frozen ports are serially reused")
    parser.add_argument("--aggregate_only", action="store_true")
    args = parser.parse_args()
    if args.aggregate_only:
        print(json.dumps(aggregate(Path(args.out_dir), args.rounds), indent=2))
        return
    result = run(Path(args.protocol), Path(args.out_dir), args.rounds, args.base_port)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
