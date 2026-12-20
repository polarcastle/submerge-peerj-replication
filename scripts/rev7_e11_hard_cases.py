#!/usr/bin/env python
"""E11 困难样本：检验 s̄ 与 ρ 在中间地带是否解耦（RC-PSM 双门限的价值所在）。

简单同/跨文档对上 corr(s̄,ρ)≈−0.995，双门限无额外信息（见 e11_real_criterion）。
本脚本构造**中间地带**样本：
  partial   两请求共享前半段、后半段来自不同文档（部分内容重叠）
  shuffle   同文档段落重排（内容集合相同、顺序不同）
  cross     跨文档（对照，应拒绝）
  same      同文档不同提问（对照，应接受）

若这些样本上 s̄ 与 ρ 给出**不同**的可合并判断，双门限才有实际意义；
若仍高度相关，则 RC-PSM 的判据优势不成立，应只强调其字节规划作用。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from rev7_e11_real_criterion import features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-4b")
    ap.add_argument("--docs", default="data/longbench/extracted/gov_report.jsonl")
    ap.add_argument("--layers", default="3,7,11")
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--out", default="results_rev7/e11_hard_cases/cases.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rev7_e13_real_bound import capture
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = [int(x) for x in args.layers.split(",")]

    docs = [json.loads(l) for l in Path(args.docs).open(encoding="utf8") if l.strip()]
    d0, d1, d2 = (docs[i]["context"] for i in range(3))
    shared = d0[:2500]
    # 按固定字符块切分，避免依赖文档是否含空行；
    # 此前用 split("\n\n") 时 gov_report 只有 1 段，shuffle 无效导致自比较假象。
    block = 400
    paras = [d1[i:i + block] for i in range(0, 4000, block)]
    shuffled = paras[:]
    random.Random(7).shuffle(shuffled)
    assert len(paras) > 2, "need multiple blocks for a real shuffle"
    assert paras != shuffled, "shuffle must actually reorder blocks"

    cases = [
        ("same", f"Document:\n{d1[:4000]}\n\nQuestion: Main point?\nAnswer:",
         f"Document:\n{d1[:4000]}\n\nQuestion: Based on the text, main point?\nAnswer:", True),
        ("partial", f"Document:\n{shared + d1[2500:5000]}\n\nQuestion: Main point?\nAnswer:",
         f"Document:\n{shared + d2[2500:5000]}\n\nQuestion: Main point?\nAnswer:", False),
        ("shuffle", f"Document:\n{d1[:4000]}\n\nQuestion: Main point?\nAnswer:",
         "Document:\n" + "".join(shuffled) + "\n\nQuestion: Main point?\nAnswer:", False),
        ("cross", f"Document:\n{d1[:4000]}\n\nQuestion: Main point?\nAnswer:",
         f"Document:\n{d2[:4000]}\n\nQuestion: Main point?\nAnswer:", False),
    ]

    rows = []
    for name, ta, tb, safe in cases:
        ca = capture(model, tok, ta, layers[0], args.max_tokens, layers=layers)
        cb = capture(model, tok, tb, layers[0], args.max_tokens, layers=layers)
        s, r = features(ca, cb, layers, args.rank)
        rows.append({"case": name, "safe_label": safe, "s_bar": s, "rho": r})
        print(f"{name:9s} safe={safe} s̄={s:.4f} ρ={r:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": args.model, "layers": layers, "rank": args.rank,
        "note": "partial=共享前半段；shuffle=同文档重排；safe_label 表示是否应合并（同内容）。",
        "cases": rows,
    }, indent=2), encoding="utf8")
    print("saved", out)


if __name__ == "__main__":
    main()
