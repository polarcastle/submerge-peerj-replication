#!/usr/bin/env python
"""E1 谱分析（实验说明书 Sec. 5 E1）：图 2 实测版。

用法: python scripts/e1_spectrum.py --n_samples 64 --seq_len 4096 --out results/e1_spectrum/
产出: spectrum.json（5 组谱 × 8 层 × 4 头）、fig2_sv_decay_measured.png、rank_eps90.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from submerge.constants import FULL_ATTN_LAYERS, HEAD_DIM, MODEL_PATH, NUM_KV_HEADS
from submerge.compress.calibrate_value import calibrate
from submerge.analysis.spectrum import export_spectra
from t3_calibrate import load_wikitext_chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--out", default="results/e1_spectrum")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()

    chunks = load_wikitext_chunks(tok, args.n_samples, args.seq_len, "train")
    acc = calibrate(model, tok, chunks, n_samples=args.n_samples, seq_len=args.seq_len,
                    full_attn_layers=FULL_ATTN_LAYERS, num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    progress=lambda i: print(f"[e1] {i}/{args.n_samples}"))
    print(f"[e1] accumulated tokens: {acc.n_tokens}")

    spec = export_spectra(acc)
    spec["n_samples"] = args.n_samples
    spec["seq_len"] = args.seq_len
    json.dump(spec, open(out / "spectrum.json", "w"))
    print(f"[e1] spectrum -> {out/'spectrum.json'}")

    # 各层 ε=0.9 最小秩表（头平均）
    rank_tbl = {}
    for l in FULL_ATTN_LAYERS:
        ranks = spec["k_pre_full"][str(l)]["rank_eps90"]
        rank_tbl[str(l)] = {"ranks_per_head": ranks,
                            "mean": sum(ranks) / len(ranks)}
    json.dump(rank_tbl, open(out / "rank_eps90.json", "w"), indent=2)

    # ---- 图 2 实测版：浅层（3）与深层（31），log-y ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    curve_defs = [
        ("k_pre_full", "pre-RoPE Key (full 256d)", "tab:blue", "-"),
        ("k_post_full", "post-RoPE Key (full 256d)", "tab:red", "-"),
        ("k_pre_nope", "pre-RoPE Key NoPE block (192d)", "tab:blue", "--"),
        ("k_pre_rope", "pre-RoPE Key RoPE block (64d)", "tab:purple", ":"),
        ("value", "Value (full 256d)", "tab:green", "-"),
    ]
    for ax, layer, title in ((axes[0], FULL_ATTN_LAYERS[0], f"layer {FULL_ATTN_LAYERS[0]} (shallow)"),
                             (axes[1], FULL_ATTN_LAYERS[-1], f"layer {FULL_ATTN_LAYERS[-1]} (deep)")):
        for kind, label, color, ls in curve_defs:
            spectra = spec[kind][str(layer)]["spectra"]  # [H][d']
            mean_spec = torch.tensor(spectra).mean(0)
            ax.semilogy(range(1, len(mean_spec) + 1), mean_spec, ls, color=color,
                        label=label, linewidth=1.4)
        ax.axhline(0.9 / 256, color="gray", linewidth=0.5, alpha=0.4)
        ax.set_xlabel("singular value index")
        ax.set_title(f"Qwen3.5-4B {title} (measured)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("normalized energy $\\sigma_i^2 / \\sum_j \\sigma_j^2$ (log)")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Fig.2 measured: KV singular-value spectra (WikiText-2, "
                 f"{args.n_samples}×{args.seq_len} tokens)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig2_sv_decay_measured.png", dpi=160)
    print(f"[e1] figure -> {out/'fig2_sv_decay_measured.png'}")


if __name__ == "__main__":
    main()
