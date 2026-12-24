#!/usr/bin/env python
"""Audit incremental packed-cohort sharing against the same-transport control."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_pd_aligned_analysis import analyze_native_pair, analyze_packed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort_summary", required=True)
    parser.add_argument("--independent_summary", required=True)
    parser.add_argument("--native_summary", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cohort = json.loads(Path(args.cohort_summary).read_text())
    independent = json.loads(Path(args.independent_summary).read_text())
    if args.native_summary:
        native = json.loads(Path(args.native_summary).read_text())
        result = analyze_native_pair(native, cohort, independent)
        result["same_transport_detail"] = analyze_packed(cohort, independent)
    else:
        result = analyze_packed(cohort, independent)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite cohort analysis: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] not in ("packed_same_transport_analysis_pass",
                                "native_pair_cohort_analysis_pass"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
