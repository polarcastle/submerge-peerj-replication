#!/usr/bin/env python
"""Recompute actual NIXL data-plane payload distributions from PD rounds."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_classroom_repeat import distribution
from scripts.rev7_pd_nixl_smoke import nixl_transfer_summary


def audit_repeat(root: Path) -> dict:
    rounds = sorted(root.glob("round_[0-9][0-9]"))
    if not rounds:
        raise ValueError(f"no PD rounds under {root}")
    rows = []
    for round_dir in rounds:
        state = json.loads((round_dir / "run_state.json").read_text())
        record = json.loads((round_dir / "decode_record.json").read_text())
        if state["status"] != "pd_nixl_smoke_pass" or record["status"] != "ok":
            raise ValueError(f"incomplete PD round: {round_dir}")
        transfer = state.get("consumer_nixl_transfer")
        if transfer is None:
            transfer = nixl_transfer_summary((round_dir / "consumer" / "metrics.prom").read_text())
        if transfer["successful_transfers"] <= 0 or transfer["bytes_transferred"] <= 0:
            raise ValueError(f"missing positive consumer transfer: {round_dir}")
        rows.append({"round": round_dir.name, "output_token_ids": record["output_token_ids"],
                     **transfer})
    outputs = {tuple(row["output_token_ids"]) for row in rows}
    return {
        "status": "pd_transfer_audit_pass" if len(outputs) == 1 else "pd_transfer_audit_failed",
        "n_rounds": len(rows),
        "bytes_transferred": distribution([row["bytes_transferred"] for row in rows]),
        "transfer_time_seconds": distribution([row["transfer_time_seconds"] for row in rows]),
        "descriptors": distribution([row["descriptors"] for row in rows]),
        "successful_transfers": distribution([row["successful_transfers"] for row in rows]),
        "outputs_stable": len(outputs) == 1,
        "scope": "actual consumer-side NIXL telemetry; excludes HTTP control payloads",
        "physical_kv_reduction_claimed": False,
        "rounds": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat_dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = audit_repeat(Path(args.repeat_dir))
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite transfer audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pd_transfer_audit_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
