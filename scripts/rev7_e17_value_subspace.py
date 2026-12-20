#!/usr/bin/env python
"""E17 可行性预检：Value 侧子空间是否也像 Key 那样可共享。

论文的收益上限主要来自"成员 Value 潜表示不可合并"。本脚本直接测量
同文档对与跨文档对的 **Value** 右奇异基主夹角相似度，与 Key 对比：

  - 若 V 的 s̄ 明显低于 K → 证实"Value 不宜合并"的设计判断；
  - 若 V 的 s̄ 接近 K → 说明 Value 侧共享（E17/E18）有提升空间。

用法：
    python3 scripts/rev7_e17_value_subspace.py --model models_local/qwen35-4b \
      --layers 3,7,11 --out results_rev7/e17_value/subspace.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rev7_e13_real_bound import capture


def basis(x, rank):
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    return vh[:rank].T.contiguous()


def sim(va, vb):
    m = va.T @ vb
    return (m * m).sum().item() / va.shape[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-4b")
    ap.add_argument("--docs", default="data/longbench/extracted/gov_report.jsonl")
    ap.add_argument("--layers", default="3,7,11")
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--out", default="results_rev7/e17_value/subspace.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = [int(x) for x in args.layers.split(",")]

    docs = [json.loads(l) for l in Path(args.docs).open(encoding="utf8") if l.strip()]
    a = f"Document:\n{docs[0]['context'][:4000]}\n\nQuestion: Main point?\nAnswer:"
    b = f"Document:\n{docs[0]['context'][:4000]}\n\nQuestion: Based on the text, main point?\nAnswer:"
    c = f"Document:\n{docs[1]['context'][:4000]}\n\nQuestion: Main point?\nAnswer:"

    caps = {}
    for name, text in (("a", a), ("b", b), ("c", c)):
        caps[name] = capture(model, tok, text, layers[0], args.max_tokens, layers=layers)
        print("captured", name, flush=True)

    rows = []
    for pair, x, y in (("same_doc", "a", "b"), ("cross_doc", "a", "c")):
        for layer in layers:
            for head in range(caps[x][layer]["k"].shape[1]):
                ka, kb = caps[x][layer]["k"][:, head], caps[y][layer]["k"][:, head]
                va, vb = caps[x][layer]["v"][:, head], caps[y][layer]["v"][:, head]
                r = min(args.rank, ka.shape[0])
                ks = sim(basis(ka, r), basis(kb, r))
                vs = sim(basis(va, r), basis(vb, r))
                rows.append({"pair": pair, "layer": layer, "head": head,
                             "key_s": ks, "value_s": vs})
                print(f"{pair} L{layer} H{head}: Key={ks:.4f} Value={vs:.4f}", flush=True)

    summary = {"model": args.model, "rank": args.rank, "rows": rows}
    for pair in ("same_doc", "cross_doc"):
        sel = [r for r in rows if r["pair"] == pair]
        summary[pair] = {
            "key_mean": sum(r["key_s"] for r in sel) / len(sel),
            "value_mean": sum(r["value_s"] for r in sel) / len(sel),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
