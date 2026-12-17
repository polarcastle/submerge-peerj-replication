#!/usr/bin/env python
"""E22 模型侧前置测量：共享文本在不同前文下的 K/V 漂移（对齐复用的固有误差）。

即使两个请求包含完全相同的文本段，该段每个 token 的 hidden state 仍由**其前文**决定。
因此"把参考请求的 K/V 直接搬过来"（KVShare/SemShareKV 式对齐复用）在非前缀场景会引入误差。
本脚本直接测量该误差：

  - 同前缀对（同文档、仅提问不同）：共享段的 K/V 应几乎一致 → 前缀复用近似无损
  - 非前缀对（同文档、引导段不同）：共享段位置平移、前文不同 → K/V 漂移即复用误差

输出每层每头的相对 Frobenius 误差，为"为什么需要子空间投影/选择性重算"提供定量依据。

用法：
    python3 scripts/rev7_e22_kv_drift.py \
      --requests /tmp/e20_12req.jsonl --model models_local/qwen35-2b \
      --layers 3,7,11,15,19,23 --out results_rev7/e22_kv_drift/drift.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from rev7_e13_real_bound import capture


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def longest_common_block(a, b):
    """返回两序列最长公共连续块 (len, a_start, b_start)——用于对齐共享文档段。"""
    best = (0, 0, 0)
    index = {}
    for j in range(len(b)):
        index.setdefault(b[j], []).append(j)
    for i in range(len(a)):
        for j in index.get(a[i], []):
            if i and j and a[i - 1] == b[j - 1]:
                continue  # 只从块起点开始扩展
            run = 0
            while i + run < len(a) and j + run < len(b) and a[i + run] == b[j + run]:
                run += 1
            if run > best[0]:
                best = (run, i, j)
    return best


def rel_fro(x, y):
    num = torch.linalg.norm(x - y).item()
    den = torch.linalg.norm(y).item() + 1e-12
    return num / den


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--model", default="models_local/qwen35-2b")
    ap.add_argument("--layers", default="3,7,11,15,19,23")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--out", default="results_rev7/e22_kv_drift/drift.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = [int(x) for x in args.layers.split(",")]

    reqs = [json.loads(l) for l in Path(args.requests).open(encoding="utf8") if l.strip()]
    by_id = {r["request_id"]: r for r in reqs}
    # 选一对同前缀（prefix↔prefix2）与一对非前缀（prefix↔lead）
    base = next(r for r in reqs if r["request_id"].endswith("__prefix"))
    doc = base["request_id"].split("__")[0]
    same_prefix = by_id[f"{doc}__prefix2"]
    non_prefix = by_id[f"{doc}__lead"]

    results = {}
    for label, other in (("same_prefix", same_prefix), ("non_prefix", non_prefix)):
        # 必须与 capture 的截断方式一致：先取最后 max_tokens 个 token 再对齐，
        # 否则完整序列的偏移会错误地索引截断后的张量。
        ta = tok(base["prompt"], add_special_tokens=False)["input_ids"][-args.max_tokens:]
        tb = tok(other["prompt"], add_special_tokens=False)["input_ids"][-args.max_tokens:]
        block_len, ia, ib = longest_common_block(ta, tb)
        shared = min(args.max_tokens, block_len)
        cap_a = capture(model, tok, base["prompt"], layers[0], args.max_tokens, layers=layers)
        cap_b = capture(model, tok, other["prompt"], layers[0], args.max_tokens, layers=layers)
        rows = []
        for layer in layers:
            ka, kb = cap_a[layer]["k"], cap_b[layer]["k"]
            va, vb = cap_a[layer]["v"], cap_b[layer]["v"]
            end_a = min(ia + shared, ka.shape[0])
            end_b = min(ib + shared, kb.shape[0])
            span = min(end_a - ia, end_b - ib)
            if span <= 0:
                continue
            ka_seg = ka[ia:ia + span]
            kb_seg = kb[ib:ib + span]
            va_seg = va[ia:ia + span]
            vb_seg = vb[ib:ib + span]
            rows.append({
                "layer": layer,
                "shared_tokens": int(span),
                "k_rel_fro": rel_fro(ka_seg, kb_seg),
                "v_rel_fro": rel_fro(va_seg, vb_seg),
                "k_abs_mean": (ka_seg - kb_seg).abs().mean().item(),
            })
        results[label] = {
            "pair": [base["request_id"], other["request_id"]],
            "aligned_shared_block_tokens": int(block_len),
            "offset_in_a": int(ia), "offset_in_b": int(ib),
            "rows": rows,
            "mean_k_rel_fro": sum(r["k_rel_fro"] for r in rows) / len(rows) if rows else None,
            "mean_v_rel_fro": sum(r["v_rel_fro"] for r in rows) / len(rows) if rows else None,
        }
        print(f"{label}: shared={block_len} tokens, mean K rel err="
              f"{results[label]['mean_k_rel_fro']:.4f}, V={results[label]['mean_v_rel_fro']:.4f}",
              flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": args.model, "layers": layers,
        "note": "共享文本段的 pre-RoPE K/V 相对误差；非前缀场景下该误差即直接搬运 KV 的固有误差。",
        "results": results,
    }, indent=2), encoding="utf8")
    print("saved", out)


if __name__ == "__main__":
    main()
