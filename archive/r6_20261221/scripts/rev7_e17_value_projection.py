#!/usr/bin/env python
"""E17：Value 侧投影共享的实际误差（子空间相似 ≠ 可安全合并）。

对同一对请求，分别只投影 Key、只投影 Value、两者同时投影，
比较注意力输出相对原始请求的误差：

  key_only    K → K Qs_k Qs_kᵀ，V 保持原样
  value_only  V → V Qs_v Qs_vᵀ，K 保持原样
  both        两者都投影

若 value_only 误差与 key_only 同量级，说明 Value 侧共享可行（E17 有前景）；
若显著更大，则证实当前"Value 不合并"是合理设计。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rev7_e13_real_bound import capture


def attn(k, v, q):
    probs = torch.softmax((k @ q) / (k.shape[1] ** 0.5), dim=0)
    return probs @ v


def basis(x, rank):
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    return vh[:rank].T.contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-4b")
    ap.add_argument("--docs", default="data/longbench/extracted/gov_report.jsonl")
    ap.add_argument("--layers", default="3,7,11")
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--ranks", default=None, help="逗号分隔：一次 capture 扫描多个秩")
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--out", default="results_rev7/e17_value/projection_error.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = [int(x) for x in args.layers.split(",")]

    docs = [json.loads(l) for l in Path(args.docs).open(encoding="utf8") if l.strip()]
    ta = f"Document:\n{docs[0]['context'][:4000]}\n\nQuestion: Main point?\nAnswer:"
    tb = f"Document:\n{docs[0]['context'][:4000]}\n\nQuestion: Based on the text, main point?\nAnswer:"
    ca = capture(model, tok, ta, layers[0], args.max_tokens, layers=layers)
    cb = capture(model, tok, tb, layers[0], args.max_tokens, layers=layers)

    rank_list = [int(x) for x in args.ranks.split(",")] if args.ranks else [args.rank]
    rows = []
    for rank_now in rank_list:
      for layer in layers:
        for head in range(ca[layer]["k"].shape[1]):
            ka, va = ca[layer]["k"][:, head], ca[layer]["v"][:, head]
            kb, vb = cb[layer]["k"][:, head], cb[layer]["v"][:, head]
            q = ca[layer]["q"][-1, head]
            ref = attn(ka, va, q)
            qs_k = basis(kb, min(rank_now, kb.shape[0]))
            qs_v = basis(vb, min(rank_now, vb.shape[0]))
            errs = {
                "key_only": torch.linalg.norm(attn(ka @ qs_k @ qs_k.T, va, q) - ref).item(),
                "value_only": torch.linalg.norm(attn(ka, va @ qs_v @ qs_v.T, q) - ref).item(),
                "both": torch.linalg.norm(attn(ka @ qs_k @ qs_k.T, va @ qs_v @ qs_v.T, q) - ref).item(),
            }
            rows.append({"rank": rank_now, "layer": layer, "head": head, **errs})
            print(f"r{rank_now} L{layer} H{head}: key={errs['key_only']:.4f} "
                  f"value={errs['value_only']:.4f} both={errs['both']:.4f}", flush=True)

    summary = {
        "model": args.model, "ranks": rank_list, "n_cases": len(rows),
        **{f"{k}_mean": sum(r[k] for r in rows) / len(rows) for k in ("key_only", "value_only", "both")},
        "by_rank": {str(rk): {k: sum(r[k] for r in rows if r["rank"] == rk) /
                               max(1, sum(1 for r in rows if r["rank"] == rk))
                              for k in ("key_only", "value_only", "both")} for rk in rank_list},
        "rows": rows,
        "note": "共享基取自另一请求；误差为注意力输出 L2。value_only 小 ⇒ Value 侧共享可行。",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
