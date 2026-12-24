#!/usr/bin/env python
"""绘制 E13 跨拆分 Spearman 相关性及聚类区间森林图。"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"similarity": "(a) Principal-angle similarity",
          "projection_residual": "(b) Projection residual",
          "spectral_gap": "(c) Normalized spectral gap"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross_split", default="results_rev7/e13_risk_analysis/cross_split.json")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()
    path = Path(args.cross_split)
    data = json.loads(path.read_text())
    if data["status"] != "cross_split_descriptive_association":
        raise SystemExit("invalid cross-split analysis status")
    splits = ["development", "calibration", "test"]
    out = Path(args.out_dir) if args.out_dir else path.parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), sharex=True)
    for ax, (feature, title) in zip(axes, LABELS.items()):
        observed, low, high = [], [], []
        for split in splits:
            row = data["splits"][split]["correlations"][feature]
            observed.append(row["observed"])
            low.append(row["ci95"][0])
            high.append(row["ci95"][1])
        x = list(range(len(splits)))
        ax.errorbar(x, observed, yerr=[[o - l for o, l in zip(observed, low)],
                                      [h - o for h, o in zip(high, observed)]],
                    fmt="o", color="#2C6E91", capsize=5, markersize=6)
        ax.axhline(0.0, color="#888888", linewidth=0.8, linestyle="--")
        ax.set_xticks(x, splits)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Spearman correlation with merge-induced loss")
    fig.suptitle("E13 cross-split associations with 95% cluster-bootstrap intervals", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output = out / "e13_cross_split_correlation.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    manifest = {"status": "cross_split_descriptive_association_not_theorem_bound",
                "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "output": str(output)}
    (out / "cross_split_figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
