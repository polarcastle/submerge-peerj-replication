#!/usr/bin/env python
"""E13：用真实模型张量检验定理 2 的注意力误差界（不再依赖标量代理）。

对选定层/头，捕获 pre-RoPE 的 K/V 与 query，用另一请求的右奇异基作为共享基 Q_s，
比较"投影重构"与原始注意力的 logit/输出误差，检验是否落在定理给出的上界内：
    |logit_err| ≤ ‖q‖₂ · ‖K(I-Q_sQ_sᵀ)‖₂
    ‖o-õ‖₂     ≤ 2‖q‖₂ σ⊥ / √d_h · ‖V‖₂

用法：
    python3 scripts/rev7_e13_real_bound.py \
      --model models_local/qwen35-2b --layer 3 --head 0 --rank 96 \
      --text_a "..." --text_b "..." --out results_rev7/e13_real/bounds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rev7_bound_check import layer_bound


def capture(model, tokenizer, text, layer_idx, max_tokens=512, layers=None):
    """返回指定层 pre-RoPE 的 K/V（按头拆分）与最后一个 query 向量。

    layers 为 None 时只取 layer_idx；否则一次 prefill 捕获多层。
    """
    wanted = list(layers) if layers is not None else [layer_idx]
    holder = {}
    handles = []

    def make_hook(idx):
        def pre_hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            holder[idx] = hidden.detach()
        return pre_hook

    for idx in wanted:
        attn_i = model.model.layers[idx].self_attn
        handles.append(attn_i.register_forward_pre_hook(make_hook(idx), with_kwargs=True))
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ids = ids[:, -max_tokens:]
    with torch.inference_mode():
        model(ids, use_cache=False)
    for h in handles:
        h.remove()

    out = {}
    for idx in wanted:
        attn = model.model.layers[idx].self_attn
        # 退出 inference_mode 后再 clone，得到可用于投影计算的普通张量
        hidden = holder[idx].clone()                # [1,T,hidden]
        T = hidden.shape[1]
        d = attn.head_dim
        h_kv = attn.config.num_key_value_heads
        h_q = attn.config.num_attention_heads
        k = attn.k_proj(hidden).view(T, h_kv, d).float()
        v = attn.v_proj(hidden).view(T, h_kv, d).float()
        q = attn.q_proj(hidden)
        q = q.view(T, -1)[..., : h_q * d].view(T, h_q, -1)[..., :d].float()
        out[idx] = {"k": k, "v": v, "q": q, "tokens": int(T)}
    return out if layers is not None else out[layer_idx]


def right_singular_basis(k_head, rank):
    """k_head: [T,d] → 前 rank 个右奇异向量 [d,rank]。"""
    _, _, vh = torch.linalg.svd(k_head, full_matrices=False)
    return vh[:rank].T.contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-2b")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--head", type=int, default=0)
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--text_a", default=None)
    ap.add_argument("--text_b", default=None)
    ap.add_argument("--docs", default=None, help="JSONL：doc_id/text，取前两篇")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--all_layers", default=None,
                    help="逗号分隔层号：一次 prefill 捕获多层并汇总覆盖率")
    ap.add_argument("--out", default="results_rev7/e13_real/bounds.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    if args.docs:
        docs = [json.loads(l) for l in Path(args.docs).open(encoding="utf8") if l.strip()]
        text_a, text_b = docs[0]["text"], docs[1]["text"]
    else:
        text_a = args.text_a or "The harbour survey recorded vessels and weather conditions. " * 40
        text_b = args.text_b or text_a

    layers = [int(x) for x in args.all_layers.split(",")] if args.all_layers else None
    a = capture(model, tok, text_a, args.layer, args.max_tokens, layers=layers)
    b = capture(model, tok, text_b, args.layer, args.max_tokens, layers=layers)
    if layers is not None:
        rows = []
        for idx in layers:
            for head in range(a[idx]["k"].shape[1]):
                ka_h, va_h = a[idx]["k"][:, head], a[idx]["v"][:, head]
                kb_h = b[idx]["k"][:, head]
                qa_h = a[idx]["q"][-1, head]
                qs_h = right_singular_basis(kb_h, min(args.rank, kb_h.shape[0], kb_h.shape[1]))
                r = layer_bound(ka_h.tolist(), qs_h.tolist(), qa_h.tolist(), va_h.tolist())
                r.update({"layer": idx, "head": head, "rank": qs_h.shape[1]})
                rows.append(r)
                print(f"layer {idx} head {head}: sigma={r['sigma_perp']:.4f} "
                      f"logit_ratio={r['logit_ratio']:.4f} covered={r['logit_covered'] and r['out_covered']}",
                      flush=True)
        summary = {
            "model": args.model, "rank": args.rank, "n_cases": len(rows),
            "logit_coverage": sum(r["logit_covered"] for r in rows) / len(rows),
            "out_coverage": sum(r["out_covered"] for r in rows) / len(rows),
            "logit_ratio_median": sorted(r["logit_ratio"] for r in rows)[len(rows) // 2],
            "out_ratio_median": sorted(r["out_ratio"] for r in rows)[len(rows) // 2],
            "rows": rows,
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
        return
    ka, va = a["k"][:, args.head], a["v"][:, args.head]
    kb = b["k"][:, args.head]
    qa = a["q"][-1, args.head]

    qs = right_singular_basis(kb, min(args.rank, kb.shape[0], kb.shape[1]))
    result = layer_bound(ka.tolist(), qs.tolist(), qa.tolist(), va.tolist())
    result.update({
        "model": args.model, "layer": args.layer, "head": args.head,
        "rank": qs.shape[1], "tokens_a": a["tokens"], "tokens_b": b["tokens"],
        "d_head": ka.shape[1],
        "note": "共享基取自另一请求 B 的右奇异向量；K/V/q 均为真实 pre-RoPE 张量。",
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
