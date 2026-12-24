#!/usr/bin/env python
"""Audit replicated independent control and frozen-mask validation outputs."""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--native_records", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    native = [json.loads(line) for line in Path(args.native_records).read_text().splitlines()
              if line.strip()]
    independent = [root / "packed_independent_pair_validation_smoke_v1"] + [
        root / f"validation_replication_independent_{index}" for index in (1, 2)]
    frozen = [root / "frozen_rc_psm_validation_smoke_v2"] + [
        root / f"validation_replication_frozen_{index}" for index in (1, 2)]
    independent_states = [json.loads((path / "run_state.json").read_text())
                          for path in independent]
    frozen_states = [json.loads((path / "run_state.json").read_text()) for path in frozen]
    reference = [next(row for row in native if row["request_id"] == f"measurement_00_{index:03d}")
                 ["output_token_ids"] for index in (2, 3)]
    independent_matches = [state["native_output_match"] for state in independent_states]
    frozen_matches = [state["native_output_match"] for state in frozen_states]
    frozen_outputs = [state["decode_output_token_ids"] for state in frozen_states]
    independent_outputs = [state["decode_output_token_ids"] for state in independent_states]
    agreements = []
    for outputs in frozen_outputs:
        agreements.append([sum(a == b for a, b in zip(actual, expected)) / len(expected)
                           for actual, expected in zip(outputs, reference)])
    checks = {
        "three_independent_runs": len(independent_states) == 3,
        "three_frozen_runs": len(frozen_states) == 3,
        "independent_all_match_native": all(all(row) for row in independent_matches),
        "independent_outputs_stable": len({json.dumps(row) for row in independent_outputs}) == 1,
        "frozen_all_fail_second_member": all(row == [True, False] for row in frozen_matches),
        "frozen_outputs_stable": len({json.dumps(row) for row in frozen_outputs}) == 1,
        "merge_induced_drift_replicated": all(row[1] == 0.625 for row in agreements),
    }
    result = {"status": "pd_validation_negative_replicated" if all(checks.values())
              else "pd_validation_audit_failed", "checks": checks,
              "n_independent_runs": 3, "n_frozen_runs": 3,
              "independent_native_output_match": independent_matches,
              "frozen_native_output_match": frozen_matches,
              "frozen_token_agreement_by_member": agreements,
              "independent_total_payload_bytes": [state["total_pd_payload_bytes"]
                                                   for state in independent_states],
              "frozen_total_payload_bytes": [state["total_pd_payload_bytes"]
                                              for state in frozen_states],
              "frozen_quality_gate_pass": False,
              "interpretation": "Merge-induced drift is replicated on the second held-out member; independent SVD matches native output in all three runs",
              "production_performance_claim_allowed": False}
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite validation audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pd_validation_negative_replicated":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
