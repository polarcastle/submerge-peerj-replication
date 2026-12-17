#!/usr/bin/env python
"""rev7 E14：四臂 VDC 控制面生命周期与正确性门槛。"""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.serving.lifecycle import ARMS, LifecycleConfig, run_standard_lifecycle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--out_dir", default="results_rev7/e14_lifecycle_control")
    parser.add_argument("--period_s", type=float, default=2.0)
    parser.add_argument("--basis_bytes", type=int, default=1024)
    parser.add_argument("--master_bytes", type=int, default=2048)
    parser.add_argument("--member_bytes", type=int, default=4096)
    parser.add_argument("--planner_dwell_s", type=float, default=10.0)
    parser.add_argument("--rebuild_cost_s", type=float, default=0.005)
    parser.add_argument("--drain_cost_s", type=float, default=0.005)
    args = parser.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    if not arms or set(arms) - set(ARMS) or len(set(arms)) != len(arms):
        raise SystemExit(f"--arms must be unique values from {ARMS}")
    config = LifecycleConfig(period_s=args.period_s, basis_bytes=args.basis_bytes,
                             master_bytes=args.master_bytes, member_bytes=args.member_bytes,
                             planner_dwell_s=args.planner_dwell_s,
                             rebuild_cost_s=args.rebuild_cost_s, drain_cost_s=args.drain_cost_s)
    manifest = {"workload_version": "e14_control_v1", "arms": arms, "config": asdict(config)}
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("run_sha256") != manifest_hash:
            raise SystemExit("E14 configuration differs; use a new out_dir")
    else:
        manifest_path.write_text(json.dumps({"run_sha256": manifest_hash, **manifest}, indent=2) + "\n")
    summaries = {}
    for arm in arms:
        exp = run_standard_lifecycle(arm, config)
        summaries[arm] = exp.summary()
        with (out / f"{arm}_events.jsonl").open("w", encoding="utf-8") as f:
            for event in exp.events:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
    hard_fields = ("dangling_references", "active_basis_inplace_overwrites",
                   "cross_tenant_pointers", "pending_switches")
    failures = {arm: {field: row["audit"][field] for field in hard_fields
                      if row["audit"][field] != 0}
                for arm, row in summaries.items() if any(row["audit"][field] != 0 for field in hard_fields)}
    baseline = summaries.get("S0_static")
    comparisons = {}
    if baseline and baseline["resident_bytes_s"] > 0:
        for arm, row in summaries.items():
            comparisons[arm] = {
                "resident_bytes_s_ratio_vs_static": row["resident_bytes_s"] / baseline["resident_bytes_s"],
                "resident_bytes_s_saving_vs_static": 1.0 - row["resident_bytes_s"] / baseline["resident_bytes_s"],
                "version_creations_delta_vs_static": row["version_creations"] - baseline["version_creations"],
            }
    summary = {
        "status": "control_plane_complete_hard_gate_pass" if not failures else "control_plane_hard_gate_failed",
        "production_serving_claim_allowed": False,
        "run_sha256": manifest_hash,
        "hard_gate_failures": failures,
        "arms": summaries, "comparisons_vs_static": comparisons,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "hard_gate_failures": failures,
                      "comparisons_vs_static": comparisons}, ensure_ascii=False, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
