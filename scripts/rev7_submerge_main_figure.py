#!/usr/bin/env python
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def build(root: Path, output: Path) -> None:
    evidence = root / "evidence/course_qa_optimization"
    audit = json.loads((evidence / "multisource_audit.json").read_text())["results"]
    designs = ["D4 pairs", "D5 groups of 4"]
    arms = ["FullKV", "Independent SVD", "SubMerge"]
    keys = ["fullkv", "svd_only", "submerge"]
    values = {
        design: [audit[name]["comparison"]["arms"][key]["logical_bytes"] / 1e9 for key in keys]
        for design, name in zip(designs, ["pairs", "group4"])
    }
    projection_files = ["compare_original.json", "compare_pair1.json", "compare_pair2.json"]
    projection = [json.loads((root / "evidence/e22" / name).read_text()) for name in projection_files]
    copy_error = sum(row["reuse_err_mean"] for row in projection) / len(projection)
    recompute_error = sum(row["dhd_mean"]["0.5"] for row in projection) / len(projection)
    projection_error = sum(row["project_err_mean"] for row in projection) / len(projection)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    colors = ["#4C78A8", "#F2A541", "#7D3C98"]
    x = range(len(designs))
    width = 0.24
    for index, (arm, key, color) in enumerate(zip(arms, keys, colors)):
        bars = axes[0].bar([v + (index - 1) * width for v in x],
                           [values[design][index] for design in designs],
                           width=width, label=arm, color=color)
        axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    axes[0].set_xticks(list(x), designs)
    axes[0].set_ylabel("Aggregate logical KV bytes (GB)")
    axes[0].set_title("A  Single-request SVD + multi-request sharing")
    axes[0].set_ylim(0, 4.25)
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].grid(axis="y", alpha=0.2)

    bars = axes[1].bar(["Direct state\ncopying", "50% selective\nrecompute", "Shared-basis\nprojection"],
                       [copy_error, recompute_error, projection_error],
                       color=["#C44E52", "#4C78A8", "#7D3C98"], width=0.62)
    axes[1].bar_label(bars, labels=[f"{copy_error:.3f}", f"{recompute_error:.3f}",
                                    f"{projection_error:.3f}"], padding=3)
    axes[1].set_ylabel("Mean attention-output L2 error")
    axes[1].set_title("B  Three request pairs, 36 layer/head cases")
    axes[1].set_ylim(0, 2.55)
    axes[1].text(0.5, 0.90, "Projection below copying in 36/36 cases", transform=axes[1].transAxes,
                 ha="center", color="#7D3C98", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.2)
    figure.tight_layout(w_pad=3.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(Path(args.root), Path(args.out))


if __name__ == "__main__":
    main()
