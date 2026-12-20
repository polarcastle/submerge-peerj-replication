#!/usr/bin/env python
"""由 E20 候选得分绘制论文用的 s̄ 分布与 τ 标定曲线图。

输入：`rev7_prefix_oracle.py` 产出的 samples.jsonl（含 merge_candidates）。
输出：300 dpi PNG，双栏——左为同/跨内容得分分布，右为接受率随 τ 的标定曲线。

用法：
    python3 scripts/rev7_plot_tau_calibration.py \
      --samples results_rev7/e20_calib12/samples.jsonl \
      --out paper/figures/fig7_tau_calibration.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rev7_tau_calibration import collect, curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--taus", default="0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.93,0.95,0.97,0.99,0.997")
    ap.add_argument("--paper_tau", type=float, default=0.997)
    args = ap.parse_args()

    pairs = collect(Path(args.samples))
    if not pairs:
        raise SystemExit("no merge_candidates in samples")
    same = sorted(p["s_bar"] for p in pairs if p["same_doc"])
    cross = sorted(p["s_bar"] for p in pairs if not p["same_doc"])
    taus = [float(x) for x in args.taus.split(",")]
    res = curve(pairs, taus)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # 左：经验分布（累积形式，避免小样本直方图的 bins 人为性）
    for vals, label, colour in ((cross, f"cross-document (n={len(cross)})", "#B85450"),
                                (same, f"same-document (n={len(same)})", "#2C6E91")):
        xs = [0.0] + vals + [1.0]
        ys = [i / len(vals) for i in range(len(vals) + 1)] + [1.0]
        ax0.step(xs, ys, where="post", label=label, color=colour, linewidth=1.8)
    ax0.set_xlabel(r"principal-angle similarity $\bar{s}$")
    ax0.set_ylabel("empirical CDF")
    ax0.set_xlim(0.55, 1.02)
    ax0.set_ylim(0, 1.02)
    ax0.axvspan(cross[-1], same[0], color="#DDDDDD", alpha=0.6)
    ax0.annotate(f"gap = {same[0] - cross[-1]:.3f}",
                 xy=((cross[-1] + same[0]) / 2, 0.5), ha="center", fontsize=9, color="#444444")
    ax0.legend(loc="upper left", fontsize=8, frameon=False)
    ax0.set_title("(a) Score separation on real text", fontsize=10)
    ax0.grid(alpha=0.25)

    # 右：标定曲线
    ts = [r["tau"] for r in res["curve"]]
    ax1.plot(ts, [r["same_doc_accept_rate"] for r in res["curve"]],
             marker="o", color="#2C6E91", label="same-doc acceptance")
    ax1.plot(ts, [r["cross_doc_accept_rate"] for r in res["curve"]],
             marker="s", color="#B85450", label="cross-doc acceptance (false merges)")
    ax1.axvspan(0.70, 0.90, color="#D9EAD3", alpha=0.8)
    ax1.annotate("safe window:\nsame 100% / cross 0%", xy=(0.80, 0.16), ha="center",
                 fontsize=9, color="#38761D")
    ax1.axvline(args.paper_tau, color="#666666", linestyle="--", linewidth=1.2)
    ax1.annotate(f"$\\tau$={args.paper_tau}", xy=(args.paper_tau, 0.62),
                 xytext=(0.86, 0.68), fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="#666666"))
    ax1.set_xlabel(r"merge threshold $\tau$")
    ax1.set_ylabel("acceptance rate")
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlim(min(ts), max(ts) + 0.005)
    ax1.legend(loc="upper right", fontsize=8, frameon=False,
               bbox_to_anchor=(1.0, 0.92))
    ax1.set_title("(b) Threshold calibration curve", fontsize=10)
    ax1.grid(alpha=0.25)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"saved {out}  (same n={len(same)}, cross n={len(cross)})")


if __name__ == "__main__":
    main()
