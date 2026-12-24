#!/usr/bin/env python
"""Repeat packed-cohort PD in independent process pairs and aggregate raw rounds."""
import argparse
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
    native_pair = protocol.get("representation") == "native_full_kv_pair"
    expected_status = "native_pair_pd_smoke_pass" if native_pair else "packed_cohort_pd_smoke_pass"
    ttft, tpot, e2e, peaks, nixl, control, total = [], [], [], [], [], [], []
    outputs = {0: set(), 1: set()}
    logical_totals, packed_tensors = [], []
    for index in range(rounds):
        round_dir = root / f"round_{index:02d}"
        state = json.loads((round_dir / "run_state.json").read_text())
        if state["status"] != expected_status or not all(state["native_output_match"]):
            raise ValueError(f"packed cohort repeat failed: {index}")
        for member in (0, 1):
            record = json.loads((round_dir / f"decode_record_{member}.json").read_text())
            ttft.append(record["ttft_ms"])
            tpot.append(record["tpot_ms"])
            e2e.append(record["e2e_ms"])
            outputs[member].add(tuple(record["output_token_ids"]))
        peaks.append(state["gpu_memory_used_mib_max"])
        nixl.append(state["consumer_nixl_transfer"]["bytes_transferred"])
        control.append(state["compressed_control_channel"]["payload_bytes"])
        total.append(state["total_pd_payload_bytes"])
        logical_totals.append(0 if native_pair else
                              state["packed_cohort_state"]["logical_total_bytes"])
        packed_tensors.append(0 if native_pair else
                              state["packed_cohort_state"]["packed_tensor_bytes"])
    if any(len(values) != 1 for values in outputs.values()):
        raise ValueError("packed cohort outputs differ across independent rounds")
    return {"status": "native_pair_pd_repeat_complete" if native_pair
            else "packed_cohort_pd_repeat_complete",
        "n_independent_process_pairs": rounds,
        "ttft_ms": distribution(ttft), "tpot_ms": distribution(tpot),
        "e2e_ms": distribution(e2e), "whole_card_peak_mib": distribution(peaks),
        "consumer_nixl_bytes": distribution(nixl), "control_bytes": distribution(control),
        "total_payload_bytes": distribution(total),
        "logical_total_bytes": distribution(logical_totals),
        "packed_tensor_bytes": distribution(packed_tensors),
        "outputs_stable_and_match_native": True,
        "physical_kv_reduction_claimed": False,
        "production_performance_claim_allowed": False}


def run(protocol: Path, out: Path, rounds: int) -> dict:
    if rounds < 2:
        raise ValueError("packed cohort repetition needs at least two rounds")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite packed cohort repeat: {out}")
    out.mkdir(parents=True)
    protocol_data = json.loads(protocol.read_text())
    (out / "protocol.json").write_bytes(protocol.read_bytes())
    state = {"status": "native_pair_pd_repeat_running"
                if protocol_data.get("representation") == "native_full_kv_pair"
                else "packed_cohort_pd_repeat_running", "completed": []}
    for index in range(rounds):
        started = time.perf_counter()
        command = [sys.executable, str(ROOT / "scripts/rev7_pd_packed_cohort_smoke.py"),
                   "--protocol", str(protocol), "--out_dir", str(out / f"round_{index:02d}")]
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with (out / f"round_{index:02d}.driver.log").open("w") as log:
            completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            raise RuntimeError(f"packed cohort round failed: {index}")
        idle = _query_gpu_memory_mib()
        if idle is None or idle > 64:
            raise RuntimeError(f"GPU not idle after packed cohort round: {idle}")
        state["completed"].append({"round": index, "gpu_idle_mib": idle,
                                   "elapsed_ms": (time.perf_counter() - started) * 1000})
        (out / "run_state.json").write_text(json.dumps(state, indent=2) + "\n")
    result = aggregate(out, rounds)
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--aggregate_only", action="store_true")
    args = parser.parse_args()
    if args.aggregate_only:
        print(json.dumps(aggregate(Path(args.out_dir), args.rounds), indent=2))
        return
    run(Path(args.protocol), Path(args.out_dir), args.rounds)


if __name__ == "__main__":
    main()
