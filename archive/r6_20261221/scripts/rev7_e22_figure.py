#!/usr/bin/env python
"""Render Fig. 2 from the three preserved E22 request-pair records."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = [
    ROOT / "evidence/e22/compare_original.json",
    ROOT / "evidence/e22/compare_pair1.json",
    ROOT / "evidence/e22/compare_pair2.json",
]


def load_e22(paths: list[Path]) -> dict:
    documents = [json.loads(path.read_text()) for path in paths]
    if len(documents) != 3:
        raise ValueError("Fig. 2 requires exactly three request-pair records")
    rows = []
    for path, document in zip(paths, documents):
        if document["n_cases"] != len(document["rows"]) or len(document["rows"]) != 12:
            raise ValueError(f"unexpected E22 case count: {path}")
        rows.extend(document["rows"])
    layers = [3, 7, 11]
    reuse = [statistics.mean(row["reuse_err"] for row in rows if row["layer"] == layer)
             for layer in layers]
    project = [statistics.mean(row["project_err"] for row in rows if row["layer"] == layer)
               for layer in layers]
    percentages = [5, 10, 20, 50]
    dhd = [statistics.mean(document["dhd_mean"][f"{percent / 100:g}"] for document in documents)
           for percent in percentages]
    project_better = sum(row["project_err"] < row["reuse_err"] for row in rows)
    if project_better != 36:
        raise ValueError("the preserved 36/36 projection ordering changed")
    return {
        "layers": layers,
        "reuse": reuse,
        "project": project,
        "percentages": percentages,
        "dhd": dhd,
        "n_cases": len(rows),
        "project_better_cases": project_better,
        "reuse_overall": statistics.mean(row["reuse_err"] for row in rows),
        "project_overall": statistics.mean(row["project_err"] for row in rows),
        "source_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
    }


def intersection_area(first, second) -> float:
    width = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
    height = max(0.0, min(first.y1, second.y1) - max(first.y0, second.y0))
    return float(width * height)


def audit_fig2_layout(fig, axes) -> dict:
    fig.canvas.draw()
    left, right = axes
    legend = left.get_legend()
    if legend is None:
        raise ValueError("left legend is missing")
    legend_box = legend.get_window_extent()
    title_box = left.title.get_window_extent()
    bars = list(left.patches)
    legend_bar_areas = [intersection_area(legend_box, bar.get_window_extent()) for bar in bars]
    title_bar_areas = [intersection_area(title_box, bar.get_window_extent()) for bar in bars]
    title_legend_area = intersection_area(title_box, legend_box)
    right_title_legend_area = intersection_area(
        right.title.get_window_extent(), right.get_legend().get_window_extent())
    return {
        "left_legend_bar_max_intersection_px2": max(legend_bar_areas, default=0.0),
        "left_title_bar_max_intersection_px2": max(title_bar_areas, default=0.0),
        "left_title_legend_intersection_px2": title_legend_area,
        "right_title_legend_intersection_px2": right_title_legend_area,
        "n_checked_left_bars": len(bars),
        "layout_pass": bool(max(legend_bar_areas + title_bar_areas, default=0.0) == 0.0
            and title_legend_area == 0.0 and right_title_legend_area == 0.0),
        "method": "Matplotlib renderer bounding-box intersection checks after canvas draw",
    }


def render_e22(paths: list[Path], out: Path) -> dict:
    data = load_e22(paths)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    positions = list(range(3))
    width = 0.34
    left.bar([x - width / 2 for x in positions], data["reuse"], width,
             color="#B6574D", label="direct KV copying")
    left.bar([x + width / 2 for x in positions], data["project"], width,
             color="#28749B", label="subspace projection (SubMerge)")
    left.set_xticks(positions, [f"layer {layer}" for layer in data["layers"]])
    left.set_ylabel("attention output error (L2)")
    left.set_ylim(0, max(data["reuse"]) * 1.36)
    left.set_title("(a) Per-layer error, three request pairs", pad=16)
    left.legend(loc="upper left", frameon=True, facecolor="white", framealpha=1.0,
                edgecolor="#BBBBBB", fontsize=10)
    left.grid(axis="y", alpha=0.25)
    left.set_axisbelow(True)

    x = [0] + data["percentages"]
    y = [data["reuse_overall"]] + data["dhd"]
    right.plot(x, y, color="#B6574D", marker="o", markersize=7, linewidth=2,
               label="copying + selective recomputation")
    right.axhline(data["project_overall"], color="#28749B", linestyle="--", linewidth=2,
                  label=f"SubMerge projection (no recompute) = {data['project_overall']:.3f}")
    right.fill_between([0, 50], 0, data["project_overall"], color="#E8EEF2", alpha=0.6)
    right.set_xlabel("tokens recomputed (%)")
    right.set_ylabel("attention output error (L2)")
    right.set_xlim(-2, 52)
    right.set_ylim(-0.08, data["reuse_overall"] * 1.12)
    right.set_title("(b) Recomputation does not close the gap", pad=16)
    right.legend(loc="upper right", frameon=True, facecolor="white", framealpha=1.0,
                 edgecolor="#BBBBBB", fontsize=9)
    right.grid(alpha=0.25)
    right.set_axisbelow(True)

    fig.tight_layout(pad=1.3)
    layout = audit_fig2_layout(fig, (left, right))
    if not layout["layout_pass"]:
        raise ValueError(f"Fig. 2 layout audit failed: {layout}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return {"status": "e22_figure_layout_pass", "out": str(out), "data": data,
            "layout": layout}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs=3, type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit_out", type=Path, default=None)
    args = parser.parse_args()
    result = render_e22(args.inputs, args.out)
    if args.audit_out:
        args.audit_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "out": result["out"],
                      "layout": result["layout"]}, indent=2))


if __name__ == "__main__":
    main()
