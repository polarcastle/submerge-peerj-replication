#!/usr/bin/env python
"""绘制 E12 dual_partial 与 rev6 按 HardMerge 类型的选择性结果。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results_rev7/e12_partial_development/analysis_non_oracle/metrics_by_type.csv")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()
    path = Path(args.metrics)
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    types = sorted({r["pair_type"] for r in rows})
    arms = ["dual_partial", "rev6_global"]
    savings = {arm: [next(r for r in rows if r["pair_type"] == t and r["arm"] == arm)["group_byte_saving"]
                   for t in types] for arm in arms}
    savings = {arm: [100 * float(x) for x in values] for arm, values in savings.items()}
    safe = {arm: [int(next(r for r in rows if r["pair_type"] == t and r["arm"] == arm)["n_safe"])
                  for t in types] for arm in arms}
    out = Path(args.out_dir) if args.out_dir else path.parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(types))
    width = 0.36
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for i, (arm, color) in enumerate((("dual_partial", "#B85450"), ("rev6_global", "#2C6E91"))):
        ax0.bar(x + (i - 0.5) * width, savings[arm], width=width, label=arm, color=color)
        ax1.bar(x + (i - 0.5) * width, safe[arm], width=width, label=arm, color=color)
    for ax, values in ((ax0, savings), (ax1, safe)):
        ax.set_xticks(x, types)
        ax.grid(axis="y", alpha=0.25)
    ax0.set_ylabel("group-equivalent byte saving (%)")
    ax0.set_title("(a) Storage benefit is concentrated in H1/H2/H4/H7")
    ax1.set_ylabel("safe pairs")
    ax1.set_title("(b) Safety outcomes match rev6 across all types")
    ax0.legend(frameon=False, fontsize=8)
    fig.suptitle("E12 dual_partial vs rev6_global by HardMerge pair type", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output = out / "e12_by_type_selectivity.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    manifest = {"status": "type_selectivity_not_universal_pareto",
                "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "output": str(output)}
    (out / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
