#!/usr/bin/env python
"""比较 E15 FullKV 与 SVD-only 原型并发结果。"""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fullkv", required=True)
    parser.add_argument("--svd", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    full = json.loads(Path(args.fullkv).read_text())
    svd = json.loads(Path(args.svd).read_text())
    for name, row in (("fullkv", full), ("svd", svd)):
        if row.get("status") != "prototype_concurrency_complete":
            raise SystemExit(f"incomplete E15 arm: {name}")
    if full["result"]["decode_skipped"] or svd["result"]["decode_skipped"]:
        raise SystemExit("E15 comparison requires real decode in both arms")

    def ratio(field):
        a, b = full["result"][field], svd["result"][field]
        return b / a if a not in (None, 0) else None

    comparison = {
        "status": "prototype_comparison_complete",
        "production_serving_claim_allowed": False,
        "peak_mem_ratio_svd_over_fullkv": ratio("peak_mem_mib"),
        "logical_bytes_ratio_svd_over_fullkv": ratio("logical_bytes"),
        "batch_step_tpot_ratio_svd_over_fullkv": ratio("tpot_ms"),
        "throughput_ratio_svd_over_fullkv": svd["throughput_completed_sequences_per_s"] /
                                               full["throughput_completed_sequences_per_s"],
        "resident_sequences_delta_svd_minus_fullkv": svd["result"]["resident_sequences"] -
                                                      full["result"]["resident_sequences"],
        "cache_assembly_ms_delta_svd_minus_fullkv": svd["cache_assembly_ms_mean"] -
                                                     full["cache_assembly_ms_mean"],
        "fullkv": args.fullkv, "svd": args.svd,
        "notes": ["ratios are same-machine PyTorch prototype measurements, not production gains",
                  "quality and SLO goodput are outside this comparison"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(comparison, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
