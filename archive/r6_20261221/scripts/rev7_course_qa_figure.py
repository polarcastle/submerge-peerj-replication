#!/usr/bin/env python
"""Render the current shared-material logical-byte evidence without historical curves."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_multisource(audit_path: Path, out: Path, terminology: str = "review2") -> None:
    audit = json.loads(audit_path.read_text())
    designs = ("pairs", "group4")
    comparisons = [audit["results"][design]["comparison"] for design in designs]
    independent = [comparison["arms"]["svd_only"]["logical_bytes"] / 2**20
                   for comparison in comparisons]
    merged = [comparison["arms"]["submerge"]["logical_bytes"] / 2**20
              for comparison in comparisons]
    savings = [comparison["primary"]["logical_saving_vs_svd"] for comparison in comparisons]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3),
                                      gridspec_kw={"width_ratios": [1.1, 1.0]})
    positions = [0.0, 1.0]
    width = 0.34
    left.bar([x - width / 2 for x in positions], independent, width,
             color="#7F8C8D", label="Independent SVD")
    left.bar([x + width / 2 for x in positions], merged, width,
             color="#2C7FB8", label="SubMerge")
    top = max(independent + merged)
    for index, (before, after, saving) in enumerate(zip(independent, merged, savings)):
        left.text(index - width / 2, before + top * 0.012, f"{before:.1f}", ha="center", fontsize=9)
        left.text(index + width / 2, after + top * 0.012, f"{after:.1f}", ha="center", fontsize=9)
        left.text(index, max(before, after) + top * 0.070,
                  f"−{saving['observed'] * 100:.3f}%", ha="center", fontsize=11,
                  fontweight="bold", color="#1B4F72")
    labels = (["D4: 24 pairs\n48 questions, 12 sources",
               "D5: 12 groups of four\nsame 48 questions"] if terminology == "review2" else
              ["D4: 24 C1 pairs\n48 requests; 12 templates",
               "D5: groups of four\nsame 48 requests; 12 templates"])
    left.set_xticks(positions, labels)
    left.tick_params(axis="x", pad=7)
    left.set_ylabel("Logical bytes (MiB)")
    left.set_ylim(0, top * 1.16)
    left.set_title("Pre-specified 12-source synthetic follow-up" if terminology == "review2"
                   else "C1 prefix/prefix; identical contexts; 2,048-token target")
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=9)
    left.grid(axis="y", alpha=0.2)
    markers = {"pairs": "o", "group4": "s"}
    colors = {"pairs": "#1B4F72", "group4": "#C46A1B"}
    for index, design in enumerate(designs):
        rows = audit["results"][design]["per_source_document"]
        jitter = [((item % 3) - 1) * 0.035 for item in range(len(rows))]
        right.scatter([index + value for value in jitter],
                      [row["logical_saving_vs_svd"] * 100 for row in rows],
                      s=25, alpha=0.48, color=colors[design], marker=markers[design],
                      label="_nolegend_")
        saving = savings[index]
        low, high = [value * 100 for value in saving["ci95"]]
        observed = saving["observed"] * 100
        right.errorbar([index], [observed], yerr=[[observed - low], [high - observed]],
                       fmt=markers[design], markersize=9, capsize=5, linewidth=1.8,
                       color=colors[design], markeredgecolor="black", markeredgewidth=0.6,
                       label=(f"{design}: aggregate, 95% CI" if terminology == "review2"
                              else f"{design}: aggregate, 95% PBI"))
    right.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    right.set_xticks(positions, ["D4 pairs", "D5 groups of four"])
    right.set_xlim(-0.45, 1.45)
    right.set_ylabel("Saving vs independent SVD (%)")
    right.set_title("Document-level variation (12 source clusters)" if terminology == "review2"
                    else "One generator: 12 deterministic template clusters")
    right.grid(axis="y", alpha=0.2)
    right.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print(json.dumps({"status": "course_qa_multisource_figure_complete", "out": str(out),
                      "savings_percent": [row["observed"] * 100 for row in savings],
                      "ci95_percent": [[value * 100 for value in row["ci95"]] for row in savings],
                      "source_clusters": 12, "terminology": terminology}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit", default=None,
                        help="optional multi-source audit JSON for the revised D4/D5 figure")
    parser.add_argument("--terminology", choices=("review2", "review3"), default="review2")
    args = parser.parse_args()
    if args.audit:
        render_multisource(Path(args.audit), Path(args.out), args.terminology)
        return
    root = Path(__file__).resolve().parents[1]
    development = json.loads((root / "evidence/course_qa_optimization/development_quality_comparison.json").read_text())
    serving = json.loads((root / "evidence/course_qa_optimization/vllm_comparison.json").read_text())
    independent = [development["arms"]["svd_only"]["logical_bytes"] / 2**20,
                   serving["storage_comparison"]["independent_bytes"] / 2**20]
    merged = [development["arms"]["submerge"]["logical_bytes"] / 2**20,
              serving["storage_comparison"]["cohort_bytes"] / 2**20]
    savings = [development["primary"]["logical_saving_vs_svd"]["observed"] * 100,
               serving["storage_comparison"]["logical_savings_fraction"] * 100]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1, 1.45]})
    positions = [0.0, 1.0]
    width = 0.34
    left.bar([x - width / 2 for x in positions], independent, width,
             color="#7F8C8D", label="Independent SVD")
    left.bar([x + width / 2 for x in positions], merged, width,
             color="#2C7FB8", label="SubMerge")
    for index, (before, after, saving) in enumerate(zip(independent, merged, savings)):
        left.text(index - width / 2, before + 8, f"{before:.2f}", ha="center", fontsize=9)
        left.text(index + width / 2, after + 8, f"{after:.2f}", ha="center", fontsize=9)
        left.text(index, max(before, after) + 42, f"−{saving:.3f}%", ha="center",
                  fontsize=11, fontweight="bold", color="#1B4F72")
    left.set_xticks(positions, ["D1: 8 development\nquestions", "D2: vLLM pair\n+ warmup"])
    left.set_ylabel("Logical bytes (MiB)")
    left.set_ylim(0, 445)
    left.set_title("Corrected seven-component ledger")
    left.legend(frameon=False, loc="upper right")
    left.grid(axis="y", alpha=0.2)

    layers, ratios, colors = [], [], []
    for row in serving["storage_comparison"]["per_layer"]:
        if row["roles"] == ["cohort_member"]:
            layers.append(str(row["layer_idx"]))
            ratios.append(row["cohort_over_independent"])
            colors.append("#2C7FB8")
        elif row["n_versions"] == 1:
            layers.append(str(row["layer_idx"]))
            ratios.append(row["cohort_over_independent"])
            colors.append("#B8C4CE")
    order = sorted(range(len(layers)), key=lambda index: int(layers[index]))
    layers = [layers[index] for index in order]
    ratios = [ratios[index] for index in order]
    colors = [colors[index] for index in order]
    right.bar(layers, ratios, color=colors)
    for index, (ratio, color) in enumerate(zip(ratios, colors)):
        label = "merged" if color == "#2C7FB8" else "independent"
        right.text(index, ratio - 0.035, label, ha="center", va="top", fontsize=8,
                   rotation=90, color="white" if color == "#2C7FB8" else "#273746")
    right.set_ylim(0, 1.18)
    right.set_xlabel("Full-attention layer")
    right.set_ylabel("Cohort / independent logical bytes")
    right.set_title("D2: six merged layers, two independent layers")
    right.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print(json.dumps({"status": "course_qa_figure_complete", "out": str(out),
                      "savings_percent": savings, "layers": layers, "ratios": ratios}, indent=2))


if __name__ == "__main__":
    main()
