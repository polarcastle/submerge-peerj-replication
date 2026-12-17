#!/usr/bin/env python
"""E4-A2 合并判据对照（实验说明书 E4 表 5 A2）。

同一批带标注请求对（同组=相似 / 跨文档=不相似）上对照四种判据：
  1. embed     仅嵌入余弦（BGE）
  2. pa        仅主夹角 s̄（式 6 逐层加权）
  3. two_stage 两级（嵌入 ≥0.8 且 s̄ ≥ τ，本文）
  4. token_cos token 余弦（D2O 式：对齐段 pre-RoPE Key 向量逐 token 余弦均值）
各判据独立按误并率 ≤1% 标定阈值，报误并率与漏判率。
产出: results/e4_ablation/a2_criterion.csv
"""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from submerge.constants import FULL_ATTN_LAYERS, MODEL_PATH, SEED
from submerge.eval.harness import load_model
from submerge.merge.merger import (calibrate_tau, pair_principal_angle_score,
                                   CompressedReq)
from e3_merge import REQUEST_TEMPLATE, to_ids


def token_cosine_score(ka: torch.Tensor, kb: torch.Tensor) -> float:
    """对齐段逐 token 余弦均值（ka/kb: [H, T, d]，取 min(T) 前缀，逐层平均由调用方做）。"""
    T = min(ka.shape[1], kb.shape[1])
    a, b = ka[:, :T].float(), kb[:, :T].float()
    cos = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)
    return cos.mean().item()


def main():
    out_csv = Path("results/e4_ablation/a2_criterion.csv")
    docs = [json.loads(l)["text"] for l in open("data/workload_docs.jsonl")]
    groups = json.load(open("data/workload_groups.json"))
    singles = json.load(open("data/workload_singles.json"))

    model, tok = load_model(MODEL_PATH)
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
    from submerge.eval.harness import CacheFactory
    factory = CacheFactory(model.config)

    # 与 e3 τ 校准相同的构造：前 12 组 × 3 成员 + 前 24 单样本
    items = []  # (key, doc_id, question)
    for g in groups[:12]:
        for q in g["questions"][:3]:
            items.append((f"{g['doc_id']}::{q}", g["doc_id"], q))
    for s in singles[:24]:
        items.append((f"{s['doc_id']}::{s['question']}", s["doc_id"], s["question"]))

    bases, krecs, embs = {}, {}, {}
    from submerge.eval.harness import unpatch_model
    unpatch_model(model)
    from submerge.cache.submerge_cache import patch_model
    patch_model(model, mode="svd")
    for key, doc_id, q in items:
        ids = to_ids(tok, REQUEST_TEMPLATE.format(doc=docs[doc_id], q=q)).cuda()
        cache = factory.create("B")
        with torch.inference_mode():
            out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        pk = out.past_key_values
        bases[key] = {l: pk.layers[l].compressor.key_basis.cpu() for l in FULL_ATTN_LAYERS}
        with torch.inference_mode():
            krecs[key] = {l: pk.layers[l].compressor.reconstruct()[0].cpu()
                          for l in FULL_ATTN_LAYERS}
        embs[key] = np.asarray(bge.encode([q], normalize_embeddings=True,
                                          show_progress_bar=False))[0]
        del out, pk
        torch.cuda.empty_cache()
    print(f"[a2] prefilled {len(items)} requests")

    # 标注对
    rng = random.Random(SEED)
    pairs = []  # (key_a, key_b, label)
    for g in groups[:12]:
        mem = [f"{g['doc_id']}::{q}" for q in g["questions"][:3]]
        for i in range(len(mem)):
            for j in range(i + 1, len(mem)):
                pairs.append((mem[i], mem[j], 1))
    keys = list(bases)
    n_neg = len(pairs)
    while sum(1 for p in pairs if p[2] == 0) < n_neg:
        a, b = rng.sample(keys, 2)
        if a.split("::")[0] != b.split("::")[0]:
            pairs.append((a, b, 0))

    req_map = {k: CompressedReq(k, k, {l: type("C", (), {"key_basis": bases[k][l].cuda()})()
                                       for l in FULL_ATTN_LAYERS}) for k in keys}
    rows = {"embed": [], "pa": [], "token_cos": []}
    for a, b, label in pairs:
        rows["embed"].append((float(embs[a] @ embs[b]), label))
        s, _ = pair_principal_angle_score(req_map[a], req_map[b], FULL_ATTN_LAYERS)
        rows["pa"].append((s, label))
        tc = np.mean([token_cosine_score(krecs[a][l], krecs[b][l])
                      for l in FULL_ATTN_LAYERS])
        rows["token_cos"].append((float(tc), label))

    import pandas as pd
    out_rows = []
    for crit, sl in rows.items():
        scores = [s for s, _ in sl]
        labels = [l for _, l in sl]
        r = calibrate_tau(scores, labels, max_false_merge_rate=0.01)
        out_rows.append({"criterion": crit, "tau": r["tau"],
                         "false_merge_rate": r["false_merge_rate"],
                         "miss_rate": r["miss_rate"]})
    # 两级：嵌入 0.8 粗筛后的主夹角
    two = [(s_pa, l) for (s_pa, l), (s_e, _) in zip(rows["pa"], rows["embed"]) if s_e >= 0.8]
    if two:
        r = calibrate_tau([s for s, _ in two], [l for _, l in two], 0.01)
        n_pos = sum(1 for _, l in rows["pa"] if l == 1)
        recall_coarse = sum(1 for s_e, l in zip([s for s, _ in rows["embed"]],
                                                [l for _, l in rows["embed"]])
                            if l == 1 and s_e >= 0.8) / max(n_pos, 1)
        out_rows.append({"criterion": "two_stage", "tau": r["tau"],
                         "false_merge_rate": r["false_merge_rate"],
                         "miss_rate": r["miss_rate"],
                         "coarse_recall": recall_coarse})
    df = pd.DataFrame(out_rows)
    df.to_csv(out_csv, index=False)
    print(df.to_string())
    print("[a2] DONE ->", out_csv)


if __name__ == "__main__":
    main()
