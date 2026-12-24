#!/usr/bin/env python
"""Run independent-process classroom cache repetitions and aggregate distributions."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_vllm_server_bench import _query_gpu_memory_mib


def distribution(values: list[float]) -> dict:
    if not values:
        raise ValueError("empty distribution")
    ordered = sorted(values)
    return {
        "n": len(values), "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values), "min": ordered[0], "max": ordered[-1],
        "values": list(values),
    }


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def aggregate(root: Path, rounds: int, arms: list[str], scope: str) -> dict:
    result = {"status": "classroom_repeat_aggregating", "n_rounds": rounds,
              "arms": {}, "scope": scope}
    outputs_by_arm = {}
    for arm in arms:
        ttft, tpot, e2e, peaks, local, external = [], [], [], [], [], []
        outputs = {}
        for round_id in range(rounds):
            arm_root = root / f"round_{round_id:02d}" / arm
            state = json.loads((arm_root / "run_state.json").read_text())
            summary = json.loads((arm_root / arm / "summary.json").read_text())
            if state["status"] != "classroom_kv_smoke_executed" \
                    or summary["status"] != "production_server_smoke_pass":
                raise ValueError(f"incomplete repeat: {round_id}/{arm}")
            rows = _rows(arm_root / arm / "records.jsonl")
            if scope == "native_vllm_external_eviction_smoke":
                rows = [row for row in rows if row.get("workload", {}).get("role")
                        == "target_after_unrelated_lessons"]
            if not rows:
                raise ValueError(f"no selected records: {round_id}/{arm}")
            for row in rows:
                if row["status"] != "ok":
                    raise ValueError(f"request failed: {round_id}/{arm}")
                ttft.append(row["ttft_ms"])
                tpot.append(row["tpot_ms"])
                e2e.append(row["e2e_ms"])
                outputs.setdefault(row["request_id"], set()).add(tuple(row["output_token_ids"]))
            peaks.append(summary["gpu_memory_used_mib_max"])
            delta = state["arms"][arm]["cache_metrics_measurement_delta"]
            local.append(delta.get("vllm:prefix_cache_hits|GPU", 0.0))
            external.append(sum(value for key, value in delta.items()
                                if key.startswith("vllm:external_prefix_cache_hits|")))
        if any(len(values) != 1 for values in outputs.values()):
            raise ValueError(f"output changed across repeated processes for {arm}")
        outputs_by_arm[arm] = {key: next(iter(values)) for key, values in outputs.items()}
        result["arms"][arm] = {
            "n_independent_processes": rounds,
            "n_request_observations": len(ttft),
            "ttft_ms": distribution(ttft), "tpot_ms": distribution(tpot),
            "e2e_ms": distribution(e2e), "gpu_peak_mib": distribution(peaks),
            "local_hit_tokens_total": sum(local), "external_hit_tokens_total": sum(external),
            "local_hit_tokens_per_process": distribution(local),
            "external_hit_tokens_per_process": distribution(external),
            "output_ids_stable_across_rounds": True,
        }
    reference = outputs_by_arm[arms[0]]
    if any(outputs_by_arm[arm] != reference for arm in arms[1:]):
        raise ValueError("output token IDs differ between cache arms")
    result["cross_arm_exact_token_match"] = True
    result["status"] = "classroom_repeat_complete"
    result["physical_memory_saving_claimed"] = False
    result["production_performance_claim_allowed"] = False
    return result


def run(protocol: Path, out: Path, rounds: int, arms: list[str], base_port: int) -> dict:
    protocol_data = json.loads(protocol.read_text())
    if rounds < 2 or not arms:
        raise ValueError("repeat protocol needs at least two rounds and one arm")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite repeat output: {out}")
    out.mkdir(parents=True)
    protocol_bytes = protocol.read_bytes()
    (out / "protocol.json").write_bytes(protocol_bytes)
    state = {"status": "classroom_repeat_running", "rounds": rounds, "arms": arms,
             "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
             "completed": []}
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        for round_id in range(rounds):
            for arm_index, arm in enumerate(arms):
                round_out = out / f"round_{round_id:02d}"
                round_out.mkdir(exist_ok=True)
                arm_out = round_out / arm
                command = [sys.executable, str(ROOT / "scripts/rev7_classroom_kv_smoke.py"),
                           "--protocol", str(protocol), "--out_dir", str(arm_out),
                           "--arms", arm, "--base_port", str(base_port + round_id * 50 + arm_index)]
                started = time.perf_counter()
                with (round_out / f"{arm}.repeat_driver.log").open("w") as log:
                    completed = subprocess.run(command, cwd=ROOT, env=env,
                                               stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode != 0:
                    raise RuntimeError(f"repeat failed: round={round_id}, arm={arm}")
                idle = _query_gpu_memory_mib()
                if idle is None or idle > 64:
                    raise RuntimeError(f"GPU not idle after repeat: {idle} MiB")
                state["completed"].append({"round": round_id, "arm": arm,
                                           "elapsed_ms": (time.perf_counter() - started) * 1000,
                                           "gpu_idle_mib": idle})
                (out / "run_state.json").write_text(json.dumps(state, indent=2) + "\n")
        result = aggregate(out, rounds, arms, protocol_data["scope"])
        result["protocol_sha256"] = state["protocol_sha256"]
        (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result
    except Exception as exc:
        state.update({"status": "classroom_repeat_failed", "error_type": type(exc).__name__,
                      "error": str(exc)})
        (out / "run_state.json").write_text(json.dumps(state, indent=2) + "\n")
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--base_port", type=int, default=19000)
    parser.add_argument("--aggregate_only", action="store_true")
    args = parser.parse_args()
    arms = args.arms.split(",")
    if args.aggregate_only:
        result = aggregate(Path(args.out_dir), args.rounds, arms,
                           json.loads(Path(args.protocol).read_text())["scope"])
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    result = run(Path(args.protocol), Path(args.out_dir), args.rounds, arms, args.base_port)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
