#!/usr/bin/env python
"""E4 消融 A1–A5（实验说明书 Sec. 5 E4，对应论文表 5）。

子命令：
  a1  秩配置扫描：rK̄∈{32,64,96,128} × K:V 比 {1:1,1:1.5,1:2} × 分配 {均匀,式5,随机}，
      WikiText-2 PPL（配置 B 工作点外加 LongBench 子集对照用既有 E2 结果）
  a2  合并判据对照：仅嵌入 / 仅主夹角 / 两级 / token 余弦（D2O 式），同一 τ 校准流程
  a3  τ×η 网格：α=0.31 子流（前 80 请求）上的"阈值—质量—等效存储"权衡面
  a4  残差构成：sink only / 高偏差 only / 两者（合并子流 + RULER NIAH 子集）
  a5  判定开销：嵌入粗筛 + 主夹角判定耗时占 prefill 比例（微基准）

用法: python scripts/e4_ablation.py a1 --out results/e4_ablation/a1_rank.csv 等。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 数据已全部缓存，避免镜像 HEAD 重试风暴

import numpy as np
import torch

from submerge.constants import (CONFIGS, FULL_ATTN_LAYERS, HEAD_DIM, MODEL_PATH,
                                NUM_KV_HEADS, SEED)
from submerge.eval.harness import Harness, load_model


# ---------------------------------------------------------------- A1 ----

def run_a1(h: Harness, tok, out_csv: str):
    """秩扫描：PPL 口径（对秩最敏感且最便宜）。"""
    from submerge.compress.svd_compressor import greedy_rank_allocation
    # 载入校准谱（T3 产物）用于式 (5) 分配
    spectra = torch.load("results/env/key_spectra.pt", map_location="cpu")
    value_basis_raw = torch.load("results/env/value_basis.pt", map_location="cpu")

    def tail_energy_from_evals(kind_evals, r_cap):
        te = {}
        for l in FULL_ATTN_LAYERS:
            ev = kind_evals[l].float()          # [H, d] 降序
            total = ev.sum(-1, keepdim=True)
            te[l] = torch.stack([(ev[:, r:].sum(-1) / total.squeeze(-1)).mean()
                                 for r in range(r_cap + 1)])
        return te

    te_k = tail_energy_from_evals(spectra["k_pre"], HEAD_DIM)
    te_v = tail_energy_from_evals({l: value_basis_raw[l]["evals"] for l in FULL_ATTN_LAYERS},
                                  HEAD_DIM)
    L = len(FULL_ATTN_LAYERS)
    weights = {l: float(L - i) for i, l in enumerate(FULL_ATTN_LAYERS)}
    rng = np.random.default_rng(SEED)

    rows = []
    from submerge.eval.datasets import load_wikitext_chunks
    chunks = load_wikitext_chunks(tok, seq_len=4096, stride=4096)
    for rK_bar in (32, 64, 96, 128):
        for ratio_name, ratio in (("1:1", 1.0), ("1:1.5", 1.5), ("1:2", 2.0)):
            # K:V 预算比 ρ 总量与配置对齐：rK + rV = rK̄ × (1+ratio)
            rV_bar = int(round(rK_bar * ratio))
            for alloc in ("uniform", "greedy", "random"):
                name = f"a1_rK{rK_bar}_{ratio_name.replace(':','_')}_{alloc}"
                if alloc == "uniform":
                    rt = {l: {"rK": rK_bar, "rV": rV_bar} for l in FULL_ATTN_LAYERS}
                elif alloc == "greedy":
                    rk = greedy_rank_allocation(te_k, L * rK_bar, 8, weights)
                    rv = greedy_rank_allocation(te_v, L * rV_bar, 8, weights)
                    rt = {l: {"rK": rk[l], "rV": rv[l]} for l in FULL_ATTN_LAYERS}
                else:  # random：同预算随机分配
                    def rand_alloc(budget):
                        cuts = np.sort(rng.choice(range(1, budget), L - 1, replace=False))
                        parts = np.diff([0, *cuts, budget])
                        parts = np.maximum(parts, 8)
                        return {l: int(p) for l, p in zip(FULL_ATTN_LAYERS, parts)}
                    rk, rv = rand_alloc(L * rK_bar - 8 * L), rand_alloc(L * rV_bar - 8 * L)
                    rt = {l: {"rK": rk[l] + 8, "rV": rv[l] + 8} for l in FULL_ATTN_LAYERS}
                h.factory.register_custom(name, rt, use_calib_value=True)
                nll_sum, n_tok = 0.0, 0
                for i, ids in enumerate(chunks):
                    sid = f"a1_{i:04d}"
                    if h.is_done(sid, name):
                        continue
                    rec = h.run_ppl_chunk(sid, ids.cuda(), name)
                    nll_sum += rec["score"]
                    n_tok += rec["n_tokens"]
                # 汇总时统一从 JSONL 重算（含续跑情形）
                rows.append({"config": name, "rK_bar": rK_bar, "ratio": ratio_name,
                             "alloc": alloc})
                print(f"[a1] {name} done")
    # 从 JSONL 汇总
    import math
    import pandas as pd
    recs = [json.loads(l) for l in open(h.out_jsonl)]
    df = pd.DataFrame(recs)
    out = []
    for row in rows:
        sub = df[df["config"] == row["config"]]
        ppl = math.exp(sub["score"].sum() / sub["n_tokens"].sum())
        out.append({**row, "ppl": ppl})
    res = pd.DataFrame(out)
    res.to_csv(out_csv, index=False)
    print(res.to_string())


# ---------------------------------------------------------------- A5 ----

def run_a5(h: Harness, tok, out_csv: str):
    """判定开销微基准：嵌入 + 主夹角判定 vs prefill 时间。"""
    from sentence_transformers import SentenceTransformer
    from submerge.merge.merger import pair_principal_angle_score, CompressedReq
    bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
    docs = [json.loads(l)["text"] for l in open("data/workload_docs.jsonl")]
    from build_workload import REQUEST_TEMPLATE
    # 两个真实请求的压缩态
    prompts = [REQUEST_TEMPLATE.format(doc=docs[0], q="What is the main topic?"),
               REQUEST_TEMPLATE.format(doc=docs[0], q="Summarize the key findings.")]
    reqs = []
    prefill_ms = []
    for p in prompts:
        from e3_merge import to_ids
        ids = to_ids(tok, p).cuda()
        cache = h.factory.create("B")
        h.set_mode("B")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model_forward(h, ids, cache)
        torch.cuda.synchronize()
        prefill_ms.append((time.perf_counter() - t0) * 1000)
        comps = {i: out.past_key_values.layers[i].compressor for i in FULL_ATTN_LAYERS}
        reqs.append(CompressedReq("x", p, comps))
    # 嵌入延迟
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for q in ("What is the main topic?",) * 10:
        bge.encode([q], normalize_embeddings=True, show_progress_bar=False)
    torch.cuda.synchronize()
    emb_ms = (time.perf_counter() - t0) / 10 * 1000
    # 主夹角判定延迟
    t0 = time.perf_counter()
    for _ in range(10):
        pair_principal_angle_score(reqs[0], reqs[1], FULL_ATTN_LAYERS)
    torch.cuda.synchronize()
    pa_ms = (time.perf_counter() - t0) / 10 * 1000
    prefill = float(np.mean(prefill_ms))
    overhead = (emb_ms + pa_ms) / prefill * 100
    import pandas as pd
    res = pd.DataFrame([{"embed_ms": emb_ms, "principal_angle_ms": pa_ms,
                         "prefill_ms": prefill, "overhead_pct": overhead}])
    res.to_csv(out_csv, index=False)
    print(res.to_string())


def model_forward(h, ids, cache):
    out = h.model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["a1", "a5"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(MODEL_PATH)
    jsonl = str(Path(args.out).with_suffix(".jsonl"))
    h = Harness(model, tok, jsonl, experiment=f"e4_{args.which}")
    {"a1": run_a1, "a5": run_a5}[args.which](h, tok, args.out)


if __name__ == "__main__":
    main()
