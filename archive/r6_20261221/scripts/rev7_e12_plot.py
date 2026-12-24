#!/usr/bin/env python
"""由真实 E12 分析结果绘制层证据/掩码与质量—存储 Pareto 图。"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _layer_evidence(predictions: list[dict]) -> tuple[list[int], dict[str, list[float]]]:
    grouped = defaultdict(list)
    for rec in predictions:
        if rec.get("status") != "features_ok":
            continue
        for layer, evidence in rec["evidence_by_layer"].items():
            grouped[int(layer)].append(evidence)
    layers = sorted(grouped)
    output = {}
    for metric in ("similarity", "projection_residual", "spectral_gap"):
        output[metric] = []
        for layer in layers:
            values = [e[metric] for e in grouped[layer] if e.get(metric) is not None]
            output[metric].append(float(np.mean(values)) if values else float("nan"))
    return layers, output


def _snapshot_text(ax, status: str) -> None:
    if status != "complete_six_arm":
        ax.text(0.5, 0.5, "INCOMPLETE SNAPSHOT", transform=ax.transAxes,
                ha="center", va="center", color="#B03030", fontsize=15,
                alpha=0.55, rotation=25, weight="bold")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--layer_stats", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--allow_snapshot", action="store_true")
    args = parser.parse_args()
    analysis_path = Path(args.analysis)
    analysis = json.loads(analysis_path.read_text())
    status = analysis["status"]
    if status != "complete_six_arm" and not args.allow_snapshot:
        raise SystemExit("E12 figures require complete_six_arm or explicit --allow_snapshot")
    layers, evidence = _layer_evidence(_read_jsonl(Path(args.predictions)))
    if not layers:
        raise SystemExit("no layer evidence in predictions")
    rates = defaultdict(dict)
    with Path(args.layer_stats).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rates[row["arm"]][int(row["layer"])] = float(row["merge_rate"])
    arms = sorted(rates)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4))
    panels = (("similarity", "(a) Principal-angle similarity", "viridis", 0.0, 1.0),
              ("projection_residual", "(b) Projection residual", "magma", 0.0, None),
              ("spectral_gap", "(c) Normalized spectral gap", "cividis", 0.0, 1.0))
    for ax, (metric, title, cmap, vmin, vmax) in zip(axes.flat[:3], panels):
        values = np.asarray([evidence[metric]])
        finite = values[np.isfinite(values)]
        image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=vmin,
                          vmax=vmax if vmax is not None else float(np.max(finite)))
        ax.set_title(title, fontsize=10)
        ax.set_yticks([0], ["mean"])
        ax.set_xticks(np.arange(len(layers)), [str(x) for x in layers])
        ax.set_xlabel("full-attention layer")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        _snapshot_text(ax, status)
    ax = axes.flat[3]
    matrix = np.asarray([[rates[arm].get(layer, 0.0) for layer in layers] for arm in arms])
    image = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title("(d) Layer merge rate by arm", fontsize=10)
    ax.set_yticks(np.arange(len(arms)), arms, fontsize=8)
    ax.set_xticks(np.arange(len(layers)), [str(x) for x in layers])
    ax.set_xlabel("full-attention layer")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _snapshot_text(ax, status)
    fig.suptitle(f"E12 layer evidence and merge masks — {status}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    mask_path = out / "e12_layer_evidence_masks.png"
    fig.savefig(mask_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = analysis["arm_metrics"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    pareto = set(analysis.get("aggregate_pareto_arms", []))
    points = []
    label_offsets = {"rev6_global": (5, 6), "dual_full": (5, -13),
                     "dual_partial": (5, 6), "layer_residual": (5, -13),
                     "layer_angle": (5, 6), "oracle_partial": (5, 6)}
    for arm, row in metrics.items():
        if not row["n"] or not row["group_independent_bytes"]:
            continue
        x = 100 * row["group_byte_saving"]
        y = row["mean_quality_vs_fullkv"]
        points.append((arm, x, y))
        ax.scatter(x, y, s=55, marker="*" if arm in pareto else "o",
                   color="#B85450" if arm == "dual_partial" else "#2C6E91",
                   edgecolor="black", linewidth=0.5, zorder=3)
        ax.annotate(arm, (x, y), xytext=label_offsets.get(arm, (5, 6)),
                    textcoords="offset points", fontsize=8)
    if len(points) > 1:
        ordered = sorted((x, y) for arm, x, y in points if arm in pareto)
        if len(ordered) > 1:
            ax.plot([x for x, _ in ordered], [y for _, y in ordered],
                    color="#666666", linestyle="--", linewidth=1.0)
    ax.axvline(0.0, color="#999999", linewidth=0.8)
    ax.set_xlabel("group-equivalent byte saving vs independent SVD (%)")
    ax.set_ylabel("mean token-F1 vs FullKV")
    ax.set_title(f"Quality–storage operating points — {status}", fontsize=11)
    ax.grid(alpha=0.25)
    _snapshot_text(ax, status)
    fig.tight_layout()
    pareto_path = out / "e12_quality_storage_pareto.png"
    fig.savefig(pareto_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    manifest = {
        "status": status, "analysis": str(analysis_path),
        "analysis_sha256": hashlib.sha256(analysis_path.read_bytes()).hexdigest(),
        "layer_stats_sha256": hashlib.sha256(Path(args.layer_stats).read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest(),
        "outputs": [str(mask_path), str(pareto_path)],
        "snapshot_not_for_paper": status != "complete_six_arm",
    }
    (out / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
