#!/usr/bin/env python
"""Plot the completed FullKV offered-load baseline without implying SubMerge gains."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results_rev7/e15_vllm_offered_load/summary.json")
    parser.add_argument("--out_dir", default="results_rev7/e15_vllm_offered_load/figures")
    args = parser.parse_args()
    source = Path(args.summary)
    data = json.loads(source.read_text())
    if data.get("status") != "offered_load_fullkv_baseline_complete" or len(data.get("rows", [])) != 4:
        raise SystemExit("offered-load summary is not the complete four-level baseline")
    rows = sorted(data["rows"], key=lambda row: row["fraction"])
    x = [100 * row["fraction"] for row in rows]
    req = [row["throughput_requests_per_s"] for row in rows]
    tokens = [row["throughput_completion_tokens_per_s"] for row in rows]
    ttft = [row["ttft_ms"]["p95"] for row in rows]
    queue = [row["queue_delay_ms"]["p95"] for row in rows]
    memory = [row["gpu_memory_used_mib_max"] for row in rows]
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.7))
    panels = [
        (axes[0, 0], req, "Offered requests/s", "Completed requests/s", False),
        (axes[0, 1], tokens, "Completion tokens/s", "Tokens/s", False),
        (axes[1, 0], ttft, "TTFT p95 (ms)", "Milliseconds", False),
        (axes[1, 1], queue, "Client queue-delay p95 (ms)", "Milliseconds (log scale)", True),
    ]
    for index, (axis, values, title, ylabel, log) in enumerate(panels):
        axis.plot(x, values, marker="o", linewidth=1.5, markersize=4, color="#246b8a")
        axis.set_title(f"({chr(97 + index)}) {title}")
        axis.set_xlabel("Offered load relative to calibrated burst capacity (%)")
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        if log:
            axis.set_yscale("log")
        for x_value, y_value in zip(x, values):
            label = f"{y_value:.2f}" if y_value < 10 else f"{y_value:.1f}"
            axis.annotate(label, (x_value, y_value), textcoords="offset points",
                          xytext=(0, 5), ha="center", fontsize=8)
    fig.suptitle("FullKV offered-load baseline — 3 repetitions, 128 requests each")
    fig.text(0.5, 0.005,
             "Qwen3.5-4B, RTX 5080, max_tokens=128 with EOS allowed; not a SubMerge or SLO-goodput result",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    image = out / "e15_offered_load.png"
    fig.savefig(image, dpi=300, bbox_inches="tight")
    plt.close(fig)
    manifest = {
        "status": "complete_fullkv_offered_load_figure",
        "source_summary": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output": str(image),
        "gpu_peak_mib_range": [min(memory), max(memory)],
        "goodput_evaluated": False,
        "submerge_gain_claim_allowed": False,
        "scope": "FullKV baseline, max_tokens=128 with EOS allowed; no production SubMerge hook",
    }
    (out / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
