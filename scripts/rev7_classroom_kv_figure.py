#!/usr/bin/env python
"""Render measured native-prefix, tiered-recovery and FP8 smoke evidence."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figure_values(precision: dict, eviction: dict) -> dict:
    p = precision["arms"]
    e = eviction["arms"]
    values = {
        "prefix_ttft_ms": [p["bf16_no_prefix"]["ttft_ms"]["p50"],
                           p["bf16_prefix"]["ttft_ms"]["p50"]],
        "eviction_ttft_ms": [e["eviction_no_prefix"]["target_after_eviction"]["ttft_ms"],
                             e["eviction_native_prefix"]["target_after_eviction"]["ttft_ms"],
                             e["eviction_cpu"]["target_after_eviction"]["ttft_ms"],
                             e["eviction_disk"]["target_after_eviction"]["ttft_ms"]],
        "capacity_tokens": [p["bf16_prefix"]["kv_cache_size_tokens"],
                            p["bf16_prefix_fp8kv"]["kv_cache_size_tokens"],
                            p["fp8_prefix_bf16kv"]["kv_cache_size_tokens"],
                            p["fp8_prefix_fp8kv"]["kv_cache_size_tokens"]],
        "external_hit_tokens": [e["eviction_cpu"]["target_after_eviction"]["external_hit_tokens"],
                                e["eviction_disk"]["target_after_eviction"]["external_hit_tokens"]],
    }
    if values["external_hit_tokens"] != [1152, 1152]:
        raise ValueError("external hit evidence changed; regenerate the caption before plotting")
    return values


def render(precision_path: Path, eviction_path: Path, out: Path) -> dict:
    precision = json.loads(precision_path.read_text())
    eviction = json.loads(eviction_path.read_text())
    values = figure_values(precision, eviction)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    left = axes[0]
    positions = [0.0, 1.0, 2.3, 3.3, 4.3, 5.3]
    heights = values["prefix_ttft_ms"] + values["eviction_ttft_ms"]
    labels = ["No cache", "GPU hit", "No cache", "Evicted", "CPU hit", "SSD hit"]
    colors = ["#7F8C8D", "#2C7FB8", "#7F8C8D", "#B8C4CE", "#1E8449", "#C46A1B"]
    left.bar(positions, heights, color=colors, width=0.78)
    for position, height in zip(positions, heights):
        left.text(position, height + 2.2, f"{height:.1f}", ha="center", fontsize=9)
    left.axvline(1.65, color="#666666", linewidth=0.8, linestyle="--")
    left.text(0.5, 126, "Resident shared prefix", ha="center", fontsize=10)
    left.text(4.0, 126, "Return after unrelated lessons", ha="center", fontsize=10)
    left.set_xticks(positions, labels, rotation=25, ha="right")
    left.set_ylabel("TTFT p50 (ms)")
    left.set_ylim(0, 140)
    left.grid(axis="y", alpha=0.2)
    right = axes[1]
    capacity_labels = ["BF16 W\nBF16 KV", "BF16 W\nFP8 KV", "FP8 W\nBF16 KV", "FP8 W\nFP8 KV"]
    capacity_colors = ["#2C7FB8", "#85C1E9", "#1E8449", "#82E0AA"]
    x = np.arange(4)
    right.bar(x, values["capacity_tokens"], color=capacity_colors, width=0.72)
    for position, value in zip(x, values["capacity_tokens"]):
        right.text(position, value + 650, f"{value:,}", ha="center", fontsize=9)
    right.set_xticks(x, capacity_labels)
    right.set_ylabel("Reported KV capacity (tokens)")
    right.set_ylim(0, 39000)
    right.grid(axis="y", alpha=0.2)
    fig.suptitle("Measured native-vLLM capability smoke (single round)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    return {"status": "classroom_kv_figure_complete", "out": str(out), **values}


def repeat_figure_values(native: dict, eviction: dict, precision: dict) -> dict:
    if native["status"] != "classroom_repeat_complete" \
            or eviction["status"] != "classroom_repeat_complete" \
            or native["n_rounds"] < 10 or eviction["n_rounds"] < 10:
        raise ValueError("repeated figure requires at least ten complete independent rounds")
    names = ["bf16_no_prefix", "bf16_prefix"]
    eviction_names = ["eviction_no_prefix", "eviction_native_prefix",
                      "eviction_cpu", "eviction_disk"]
    arms = [native["arms"][name] for name in names] + \
        [eviction["arms"][name] for name in eviction_names]
    if any(not arm["output_ids_stable_across_rounds"] for arm in arms):
        raise ValueError("unstable outputs cannot be summarized as a correctness-preserving result")
    distributions = [arm["ttft_ms"] for arm in arms]
    if any(len(item.get("values", [])) != item["n"] for item in distributions):
        raise ValueError("repeat summaries must preserve every TTFT observation")
    if native["arms"]["bf16_prefix"]["local_hit_tokens_total"] != 23040:
        raise ValueError("native prefix hit total changed")
    if eviction["arms"]["eviction_cpu"]["external_hit_tokens_total"] != 11520 \
            or eviction["arms"]["eviction_disk"]["external_hit_tokens_total"] != 11520:
        raise ValueError("external hit totals changed")
    return {
        "ttft": distributions,
        "capacity_tokens": [precision["arms"][name]["kv_cache_size_tokens"]
                            for name in ["bf16_prefix", "bf16_prefix_fp8kv",
                                         "fp8_prefix_bf16kv", "fp8_prefix_fp8kv"]],
        "n_processes": [arm["n_independent_processes"] for arm in arms],
    }


def render_repeated(native_path: Path, eviction_path: Path, precision_path: Path,
                    out: Path) -> dict:
    native = json.loads(native_path.read_text())
    eviction = json.loads(eviction_path.read_text())
    precision = json.loads(precision_path.read_text())
    values = repeat_figure_values(native, eviction, precision)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7),
                             gridspec_kw={"width_ratios": [1.45, 1.0]})
    left = axes[0]
    positions = np.array([0.0, 1.0, 2.3, 3.3, 4.3, 5.3])
    distributions = values["ttft"]
    means = np.array([item["mean"] for item in distributions])
    errors = np.array([item["sd"] for item in distributions])
    labels = ["No cache", "GPU hit", "No cache", "Evicted\n(0 hits)", "CPU hit", "SSD hit"]
    colors = ["#7F8C8D", "#2C7FB8", "#7F8C8D", "#B8C4CE", "#1E8449", "#C46A1B"]
    left.bar(positions, means, yerr=errors, capsize=4, color=colors, width=0.78,
             error_kw={"linewidth": 1.0})
    for index, (position, item) in enumerate(zip(positions, distributions)):
        observations = np.asarray(item["values"])
        offsets = np.linspace(-0.25, 0.25, len(observations))
        left.scatter(position + offsets, observations, s=10, color="#222222", alpha=0.45,
                     linewidths=0, zorder=3)
        left.text(position, means[index] + errors[index] + 3.0, f"{means[index]:.1f}",
                  ha="center", fontsize=9)
    left.axvline(1.65, color="#666666", linewidth=0.8, linestyle="--")
    upper = float(max(means + errors)) * 1.24
    left.text(0.5, upper * 0.94, "Resident shared prefix", ha="center", fontsize=10)
    left.text(3.95, upper * 0.94, "Return after unrelated lessons", ha="center", fontsize=10)
    left.set_xticks(positions, labels, rotation=20, ha="right")
    left.set_ylabel("TTFT (ms); mean ± sample SD")
    left.set_ylim(0, upper)
    left.grid(axis="y", alpha=0.2)
    right = axes[1]
    capacity_labels = ["BF16 W\nBF16 KV", "BF16 W\nFP8 KV", "FP8 W\nBF16 KV", "FP8 W\nFP8 KV"]
    capacity_colors = ["#2C7FB8", "#85C1E9", "#1E8449", "#82E0AA"]
    x = np.arange(4)
    right.bar(x, values["capacity_tokens"], color=capacity_colors, width=0.72)
    for position, value in zip(x, values["capacity_tokens"]):
        right.text(position, value + 650, f"{value:,}", ha="center", fontsize=9)
    right.set_xticks(x, capacity_labels)
    right.set_ylabel("Reported KV capacity (tokens)")
    right.set_ylim(0, 39000)
    right.grid(axis="y", alpha=0.2)
    fig.suptitle("Independent-process repetitions and measured hybrid KV capacity", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    return {"status": "classroom_kv_repeated_figure_complete", "out": str(out), **values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision_audit", required=True)
    parser.add_argument("--eviction_audit")
    parser.add_argument("--native_repeat")
    parser.add_argument("--eviction_repeat")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.native_repeat or args.eviction_repeat:
        if not args.native_repeat or not args.eviction_repeat:
            raise SystemExit("both repeat summaries are required")
        result = render_repeated(Path(args.native_repeat), Path(args.eviction_repeat),
                                 Path(args.precision_audit), Path(args.out))
    else:
        if not args.eviction_audit:
            raise SystemExit("single-round rendering requires --eviction_audit")
        result = render(Path(args.precision_audit), Path(args.eviction_audit), Path(args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
