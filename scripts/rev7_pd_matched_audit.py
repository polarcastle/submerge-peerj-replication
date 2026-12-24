#!/usr/bin/env python
"""Compare matched native FP8 references with the repeated NIXL PD path."""
import argparse
import json
from pathlib import Path


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(native: dict, pd: dict, native_records: dict[str, list[dict]],
          pd_decode: dict) -> dict:
    arms = ["fp8_no_prefix_pd_matched", "fp8_prefix_pd_matched"]
    complete = native.get("status") == "classroom_repeat_complete" \
        and native.get("n_rounds") == 10 and native.get("cross_arm_exact_token_match") is True \
        and pd.get("status") == "pd_nixl_repeat_complete" \
        and pd.get("n_independent_process_pairs") == 10
    output_checks = {}
    for arm in arms:
        row = next((row for row in native_records[arm]
                    if row["request_id"] == "measurement_00_000"), None)
        output_checks[arm] = row is not None and row["status"] == "ok" \
            and row["output_token_ids"] == pd_decode["output_token_ids"]
    native_prefix = native["arms"]["fp8_prefix_pd_matched"]
    native_cold = native["arms"]["fp8_no_prefix_pd_matched"]
    pd_ttft = pd["ttft_ms"]["mean"]
    result = {
        "status": "pd_matched_native_audit_pass"
            if complete and all(output_checks.values()) else "pd_matched_native_audit_failed",
        "n_native_processes_per_arm": 10,
        "n_pd_process_pairs": 10,
        "native_ttft_ms": {arm: native["arms"][arm]["ttft_ms"] for arm in arms},
        "pd_ttft_ms": pd["ttft_ms"],
        "pd_over_native_prefix_ttft_ratio": pd_ttft / native_prefix["ttft_ms"]["mean"],
        "pd_over_native_cold_ttft_ratio": pd_ttft / native_cold["ttft_ms"]["mean"],
        "native_prefix_over_cold_ttft_ratio":
            native_prefix["ttft_ms"]["mean"] / native_cold["ttft_ms"]["mean"],
        "native_tpot_ms": {arm: native["arms"][arm]["tpot_ms"] for arm in arms},
        "pd_tpot_ms": pd["tpot_ms"],
        "native_e2e_ms": {arm: native["arms"][arm]["e2e_ms"] for arm in arms},
        "pd_e2e_ms": pd["e2e_ms"],
        "native_gpu_peak_mib": {arm: native["arms"][arm]["gpu_peak_mib"] for arm in arms},
        "pd_whole_card_peak_mib": pd["whole_card_peak_mib"],
        "first_request_output_matches_pd": output_checks,
        "scope": "same FP8 model/KV dtype/context/KV-pool/allocator configuration on one GPU; descriptive latency comparison only",
        "production_performance_claim_allowed": False,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native_summary", required=True)
    parser.add_argument("--pd_summary", required=True)
    parser.add_argument("--native_no_prefix_records", required=True)
    parser.add_argument("--native_prefix_records", required=True)
    parser.add_argument("--pd_decode_record", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = audit(
        json.loads(Path(args.native_summary).read_text()),
        json.loads(Path(args.pd_summary).read_text()),
        {"fp8_no_prefix_pd_matched": records(Path(args.native_no_prefix_records)),
         "fp8_prefix_pd_matched": records(Path(args.native_prefix_records))},
        json.loads(Path(args.pd_decode_record).read_text()),
    )
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite matched audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pd_matched_native_audit_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
