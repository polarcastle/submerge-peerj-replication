#!/usr/bin/env python
"""T3 校准（实验说明书 Sec. 3 T3）：Value 全局基 + Key 谱 + 逐层秩表。

产出:
  results/env/value_basis.pt   {layer: {"basis": [H,d,d] 降序特征向量, "evals": [H,d]}}
  results/env/key_spectra.pt   {kind: {layer: (evals[H,d], None)}}  pre/post-RoPE Key 谱
  results/env/rank_table.json  三档配置的逐层秩表（式 4+5）
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from submerge.constants import (CONFIGS, FULL_ATTN_LAYERS, HEAD_DIM, MODEL_PATH,
                                NUM_KV_HEADS)
from submerge.compress.calibrate_value import calibrate
from submerge.analysis.spectrum import build_rank_tables


def load_wikitext_texts(split: str = "train") -> list[str]:
    """整段语料拼接后返回（调用方按 token 切 chunk）。

    WikiText-2 的 text 字段是按行的（大量短行/标题行），不能直接当"序列"用。
    """
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return ["\n\n".join(t for t in ds["text"] if t.strip())]


def load_wikitext_chunks(tok, n_samples: int, seq_len: int, split: str = "train") -> list[torch.Tensor]:
    """拼接语料整体编码，切 n_samples 条 seq_len token 的连续片段。"""
    [corpus] = load_wikitext_texts(split)
    ids = tok(corpus, return_tensors="pt").input_ids[0]
    chunks = [ids[i * seq_len:(i + 1) * seq_len]
              for i in range(min(n_samples, ids.numel() // seq_len))]
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=256)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--out_basis", default="results/env/value_basis.pt")
    ap.add_argument("--out_spectra", default="results/env/key_spectra.pt")
    ap.add_argument("--out_rank_table", default="results/env/rank_table.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()

    texts = load_wikitext_chunks(tok, args.n_samples, args.seq_len, "train")
    print(f"[t3] wikitext chunks: {len(texts)} × {args.seq_len} tokens")

    acc = calibrate(model, tok, texts, n_samples=args.n_samples, seq_len=args.seq_len,
                    full_attn_layers=FULL_ATTN_LAYERS, num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    progress=lambda i: print(f"[t3] {i}/{args.n_samples}"))
    print(f"[t3] accumulated tokens: {acc.n_tokens}")

    # ---- Value 全局基 ----
    eig_v = acc.eigendecomp("v")   # {layer: (evals[H,d], evecs[H,d,d])}
    basis_out = {}
    for l, (evals, evecs) in eig_v.items():
        # 列正交性断言（eigh 保证，复核兜底）
        eye_err = (evecs.transpose(-1, -2) @ evecs - torch.eye(HEAD_DIM, device=evecs.device)).norm().item()
        assert eye_err < 1e-3, f"layer {l} W^V 列正交性破坏: {eye_err}"
        basis_out[l] = {"basis": evecs.float().cpu(), "evals": evals.float().cpu()}
    torch.save(basis_out, args.out_basis)
    print(f"[t3] value basis -> {args.out_basis}")

    # ---- Key 谱（pre/post RoPE） ----
    spectra = {kind: {l: acc.eigendecomp(kind)[l][0].cpu() for l in FULL_ATTN_LAYERS}
               for kind in ("k_pre", "k_post")}
    spectra["n_tokens"] = acc.n_tokens
    torch.save(spectra, args.out_spectra)
    print(f"[t3] key spectra -> {args.out_spectra}")

    # ---- 逐层秩表 ----
    tables = build_rank_tables(acc, CONFIGS)
    serializable = {name: {str(l): r for l, r in tbl.items()} for name, tbl in tables.items()}
    meta = {"eps": 0.9, "budget_rule": "B_r = 8 × r̄，层内 4 KV 头共享秩",
            "n_samples": args.n_samples, "seq_len": args.seq_len,
            "n_tokens": acc.n_tokens, "tables": serializable}
    json.dump(meta, open(args.out_rank_table, "w"), indent=2, ensure_ascii=False)
    print(f"[t3] rank tables -> {args.out_rank_table}")
    for name in ("A", "B", "C"):
        print(f"  配置 {name}: " + ", ".join(
            f"L{l}:rK={serializable[name][str(l)]['rK']},rV={serializable[name][str(l)]['rV']}"
            for l in FULL_ATTN_LAYERS))


if __name__ == "__main__":
    main()
