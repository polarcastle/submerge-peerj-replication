#!/usr/bin/env python
"""E5 敏感性（实验说明书 Sec. 5 E5）。

子命令：
  calib  校准集规模 N_c∈{64,128,256,512}：重跑 T3 → 留出集投影能量 + 配置 B PPL
  alpha  α 退化曲线：汇总 e3_merge 各 α 档结果，画 实测 c_eff vs α 与解析曲线叠加图

用法:
  python scripts/e5_sensitivity.py calib --out results/e5_sensitivity/e5_calib.csv
  python scripts/e5_sensitivity.py alpha --out results/e5_sensitivity/e5_alpha.csv
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 数据已全部缓存，避免镜像 HEAD 重试风暴

import torch

from submerge.constants import (CONFIGS, FULL_ATTN_LAYERS, HEAD_DIM, MODEL_PATH,
                                NUM_KV_HEADS)
from submerge.eval.harness import Harness, load_model


def run_calib(h: Harness, tok, out_csv: str):
    from submerge.compress.calibrate_value import calibrate
    from t3_calibrate import load_wikitext_chunks

    model = h.model
    train_chunks = load_wikitext_chunks(tok, 512 + 64, 1024, "train")
    calib_chunks = train_chunks[:512]
    heldout = load_wikitext_chunks(tok, 64, 1024, "test")   # 留出集

    # 配置 B 的逐层秩表（T3 主校准产物）
    rt_B = {int(l): r for l, r in
            json.load(open("results/env/rank_table.json"))["tables"]["B"].items()}

    import pandas as pd
    rows = []
    for n_c in (64, 128, 256, 512):
        print(f"[e5] calib N_c={n_c}")
        h.current_mode = None  # capture_kv 退出时恢复的是原生 forward，使 Harness 的
                               # patch 状态跟踪失效；强制下轮重新 patch
        acc = calibrate(model, tok, calib_chunks, n_samples=n_c, seq_len=1024,
                        full_attn_layers=FULL_ATTN_LAYERS, num_kv_heads=NUM_KV_HEADS,
                        head_dim=HEAD_DIM)
        eig_v = acc.eigendecomp("v")
        basis = {l: eig_v[l][1].float().cuda() for l in FULL_ATTN_LAYERS}
        # 留出集投影能量：||V W^V||²/||V||²（按配置 B 逐层 rV 截断）
        from submerge.compress.calibrate_value import capture_kv
        energy_sum, energy_cnt = 0.0, 0
        with capture_kv(model, FULL_ATTN_LAYERS) as caps:
            for ids in heldout[:16]:
                ids = ids.view(1, -1).cuda()
                with torch.inference_mode():
                    model(ids, use_cache=False)
                for l in FULL_ATTN_LAYERS:
                    V = caps[l]["v"].float()                    # [H, T, d]
                    W = basis[l][:, :, : rt_B[l]["rV"]]         # [H, d, rV]
                    proj = torch.bmm(V, W)
                    energy_sum += (proj.pow(2).sum() / V.pow(2).sum()).item()
                    energy_cnt += 1
        proj_energy = energy_sum / energy_cnt
        h.current_mode = None  # 同上：capture_kv 恢复原生 forward
        # 配置 B PPL（该校准基）
        name = f"e5calib{n_c}"
        h.factory.register_custom(name, rt_B, use_calib_value=False)
        # register_custom 的 use_calib_value 从 results/env 读主校准基；此处需要本档基
        vb = {l: basis[l][:, :, : rt_B[l]["rV"]].contiguous() for l in FULL_ATTN_LAYERS}
        h.factory._custom[name] = (rt_B, vb)
        from submerge.eval.datasets import load_wikitext_chunks as ppl_chunks
        chunks = ppl_chunks(tok, seq_len=4096, stride=4096)
        for i, ids in enumerate(chunks):
            sid = f"e5calib_{n_c}_{i:04d}"
            if h.is_done(sid, name):
                continue
            h.run_ppl_chunk(sid, ids.cuda(), name)
        recs = [json.loads(l) for l in open(h.out_jsonl)]
        sub = [r for r in recs if r["config"] == name]
        ppl = math.exp(sum(r["score"] for r in sub) / sum(r["n_tokens"] for r in sub))
        rows.append({"n_calib": n_c, "proj_energy_heldout": proj_energy, "ppl_B": ppl})
        print(f"[e5] N_c={n_c}: proj_energy={proj_energy:.4f} ppl_B={ppl:.3f}")
        del acc, basis
        torch.cuda.empty_cache()
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    print(res.to_string())


def run_alpha(out_csv: str):
    """汇总 e3 各 α 档：实测 c_eff vs α，叠加式 (11) 解析曲线。"""
    import glob

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # 全局共享 Value 校准基字节数（全负载只计一次）：sum_l 4 头 × 256 × rV_l × 2B
    rt_B = {int(l): r for l, r in
            json.load(open("results/env/rank_table.json"))["tables"]["B"].items()}
    vb_bytes = sum(4 * 256 * r["rV"] * 2 for r in rt_B.values())

    rows = []
    for f in sorted(glob.glob("results/e3_merge/e3_alpha*.jsonl")):
        if "tau" in f:  # 跳过消融变体
            continue
        recs = [json.loads(l) for l in open(f)]
        if not recs:
            continue
        alpha = recs[0]["alpha"]
        merge = [r for r in recs if r["arm"] == "merge"]
        comp = [r for r in recs if r["arm"] == "compress"]
        if not merge or not comp:
            continue
        # 口径修正：compress 臂 req_bytes 由 input_len 与逐层秩表精确重算
        # （潜表示 Z_K+Z_V + Key 基；与 SVDCompressor.num_bytes 同公式），
        # 共享 Value 基全负载只计一次；merge 臂 req_bytes 为实测记账，同样加回一次
        def analytic_bytes(T):
            return sum(4 * 2 * (T * (r["rK"] + r["rV"]) + 256 * r["rK"])
                       for r in rt_B.values())
        comp_bytes = sum(analytic_bytes(r["input_len"]) for r in comp) + vb_bytes
        merge_bytes = sum(r["req_bytes"] for r in merge) + vb_bytes
        c_eff = merge_bytes / sum(r["input_len"] for r in merge)
        c_comp = comp_bytes / sum(r["input_len"] for r in comp)
        hit = sum(1 for r in merge if r["merge_hit"]) / len(merge)
        s_merge = np.mean([r["score_f1_vs_full"] for r in merge
                           if r["score_f1_vs_full"] is not None])
        s_comp = np.mean([r["score_f1_vs_full"] for r in comp
                          if r["score_f1_vs_full"] is not None])
        rows.append({"alpha": alpha, "c_eff_bytes": c_eff, "c_compress_only": c_comp,
                     "hit_rate": hit, "score_merge": s_merge, "score_compress": s_comp})
    df = pd.DataFrame(rows).sort_values("alpha")
    df.to_csv(out_csv, index=False)
    print(df.to_string())

    # 解析曲线：c_eff = c0 ρ [α g(m,η) + 1-α]，ρ=0.4375，m=4，η=0.15
    c0, rho, m, eta = 32768, 0.4375, 4, 0.15
    g = (1 + (m - 1) * eta) / m
    xs = np.linspace(0, 0.7, 50)
    ys = c0 * rho * (xs * g + 1 - xs) / 1024
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "--", color="gray", label="analytic Eq.(11), m=4, η=0.15")
    if len(df):
        ax.plot(df["alpha"], df["c_eff_bytes"] / 1024, "o-", color="tab:blue",
                label="measured (merge arm)")
        ax.plot(df["alpha"], df["c_compress_only"] / 1024, "s-", color="tab:green",
                label="measured (compress only)")
    ax.axhline(14, color="tab:green", alpha=0.3, ls=":")
    ax.axhline(32, color="tab:red", alpha=0.3, ls=":")
    ax.set_xlabel("α (similar-request ratio)")
    ax.set_ylabel("equivalent KiB/token (whole load)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/e5_sensitivity/fig_alpha_curve.png", dpi=160)
    print("[e5] fig -> results/e5_sensitivity/fig_alpha_curve.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["calib", "alpha"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.which == "alpha":
        run_alpha(args.out)
        return
    model, tok = load_model(MODEL_PATH)
    h = Harness(model, tok, str(Path(args.out).with_suffix(".jsonl")),
                experiment=f"e5_{args.which}")
    run_calib(h, tok, args.out)


if __name__ == "__main__":
    main()
