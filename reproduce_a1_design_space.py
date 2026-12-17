#!/usr/bin/env python3
"""Recompute the 12-point A1 rank-allocation design-space table."""
import csv
import json
from collections import defaultdict
from pathlib import Path

CSV = Path(__file__).resolve().parent / "evidence" / "a1" / "a1_rank.csv"
JSONL = Path(__file__).resolve().parent / "evidence" / "a1" / "a1_rank.jsonl"


def main() -> int:
    groups = defaultdict(dict)
    with CSV.open() as f:
        for row in csv.DictReader(f):
            groups[(int(row["rK_bar"]), row["ratio"])][row["alloc"]] = float(row["ppl"])
    assert len(groups) == 12
    diffs = []
    print("rK_bar  K:V    uniform    greedy     random   greedy-uniform  random-uniform")
    for (rk, ratio), v in sorted(groups.items()):
        assert set(v) == {"uniform", "greedy", "random"}
        assert v["uniform"] <= min(v["greedy"], v["random"])
        d = v["greedy"] - v["uniform"]
        diffs.append(d)
        print(f"{rk:7d}  {ratio:5s} {v['uniform']:9.4f} {v['greedy']:9.4f} {v['random']:9.4f} {d:15.4f} {v['random']-v['uniform']:15.4f}")
    assert 0.27 <= min(diffs) <= 0.28 and 4.79 <= max(diffs) <= 4.81
    records = sum(1 for _ in JSONL.open())
    assert records == 2628, records
    print(f"\n12 nominal-budget points; uniform lowest PPL in all 12; greedy-uniform PPL range {min(diffs):.3f}-{max(diffs):.3f}")
    print(f"sample-level records: {records}; seed and protocol in evidence/a1/e4_a1.log")
    print("A1 design-space reproduction: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
