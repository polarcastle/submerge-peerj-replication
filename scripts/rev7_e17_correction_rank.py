#!/usr/bin/env python
"""E17 假设校验：Value 修正系数 δC_V 的有效秩（净字节估算是否乐观）。

共享基合并时，成员只存 δC = C_member − C_master 的低秩近似 + 稀疏残差。
此前净收益估算沿用 Key 侧的 r_c=14、η=0.15。本脚本直接测量 Value 修正的谱：

  - 计算共享基 Q_s（来自主请求 Value 右奇异基）
  - δC = V_a Q_s − V_b Q_s
  - 统计达到 90%/95% 谱能量所需的秩

若所需秩远大于 14，说明 Value 修正更稠密，净收益估算需下调。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rev7_e13_real_bound import capture


def rank_for_energy(s, frac):
    total = (s ** 2).sum().item()
    acc, cum = 0.0, 0
    for v in s ** 2:
        acc += v.item()
        cum += 1
        if acc / total >= frac:
            break
    return cum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-4b")
    ap.add_argument("--docs", default="data/longbench/extracted/gov_report.jsonl")
    ap.add_argument("--layers", default="3,7,11")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--out", default="results_rev7/e17_value/correction_rank.json")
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

    rows = []
    for layer in layers:
        for head in range(ca[layer]["v"].shape[1]):
            for side in ("v", "k"):
                xa = ca[layer][side][:, head]
                xb = cb[layer][side][:, head]
                _, _, vh = torch.linalg.svd(xb, full_matrices=False)
                qs = vh[: min(args.rank, vh.shape[0])].T.contiguous()
                dc = (xa @ qs) - (xb @ qs)
                s = torch.linalg.svdvals(dc)
                rows.append({
                    "layer": layer, "head": head, "side": side,
                    "r90": rank_for_energy(s, 0.90),
                    "r95": rank_for_energy(s, 0.95),
                    "top1_energy": (s[0] ** 2 / (s ** 2).sum()).item(),
                })
            print(f"L{layer} H{head}: V r90={rows[-2]['r90']} r95={rows[-2]['r95']} | "
                  f"K r90={rows[-1]['r90']} r95={rows[-1]['r95']}", flush=True)

    summary = {"model": args.model, "shared_basis_rank": args.rank, "rows": rows}
    for side in ("v", "k"):
        sel = [r for r in rows if r["side"] == side]
        summary[f"{side}_r90_mean"] = sum(r["r90"] for r in sel) / len(sel)
        summary[f"{side}_r95_mean"] = sum(r["r95"] for r in sel) / len(sel)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
