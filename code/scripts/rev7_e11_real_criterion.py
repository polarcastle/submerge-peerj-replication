#!/usr/bin/env python
"""E11 真实数据判据对比：rev6 两阶段 vs RC-PSM 双门限（真实 K 张量）。

对真实文档对提取两类特征：
  s̄   主夹角相似度（式 6，逐层逐头平均后层加权），rev6 精判依据
  ρ   成员 K 在对方右奇异基上的投影残差比 ‖K(I-VVᵀ)‖_F/‖K‖_F，RC-PSM 第二门限

safe = 同文档（提问改写/加引导段）；unsafe = 跨文档。
输出两判据在各自阈值下的 SafeRecall / FMR 与 PR 扫描，用于判断
"RC-PSM 是否比 rev6 两阶段更能兼顾召回与误并"——这是 rev7 目前缺证据的核心主张。

用法：
    python3 scripts/rev7_e11_real_criterion.py \
      --model models_local/qwen35-4b --n_docs 4 \
      --out results_rev7/e11_real_criterion/compare.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rev7_e13_real_bound import capture


def bases(k_head, rank):
    _, _, vh = torch.linalg.svd(k_head, full_matrices=False)
    return vh[:rank].T.contiguous()


def principal_s(Va, Vb):
    m = Va.T @ Vb
    return (m * m).sum().item() / Va.shape[1]


def residual_ratio(k, basis):
    proj = k @ basis @ basis.T
    return (torch.linalg.norm(k - proj) / (torch.linalg.norm(k) + 1e-12)).item()


def features(cap_a, cap_b, layers, rank):
    """返回跨层平均的 s̄ 与 ρ̄（头 0；多层多头的扩展见说明）。"""
    ss, rs = [], []
    for layer in layers:
        ka = cap_a[layer]["k"][:, 0]
        kb = cap_b[layer]["k"][:, 0]
        va = bases(ka, min(rank, ka.shape[0]))
        vb = bases(kb, min(rank, kb.shape[0]))
        r = min(va.shape[1], vb.shape[1])
        ss.append(principal_s(va[:, :r], vb[:, :r]))
        rs.append(residual_ratio(ka, vb))
    return sum(ss) / len(ss), sum(rs) / len(rs)


def pr_scan(pairs, key, reverse=False, taus=21):
    """对单特征阈值扫描，返回 (阈值, SafeRecall, FMR) 列表。"""
    vals = sorted(p[key] for p in pairs)
    lo, hi = vals[0], vals[-1]
    out = []
    for i in range(taus):
        t = lo + (hi - lo) * i / (taus - 1)
        accept = (lambda v: v <= t) if reverse else (lambda v: v >= t)
        safe = [p for p in pairs if p["safe"]]
        unsafe = [p for p in pairs if not p["safe"]]
        sr = sum(1 for p in safe if accept(p[key])) / len(safe)
        fmr = sum(1 for p in unsafe if accept(p[key])) / len(unsafe)
        out.append({"threshold": t, "safe_recall": sr, "fmr": fmr})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-4b")
    ap.add_argument("--docs", default="data/longbench/extracted/gov_report.jsonl")
    ap.add_argument("--n_docs", type=int, default=4)
    ap.add_argument("--layers", default="3,7,11")
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--out", default="results_rev7/e11_real_criterion/compare.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = [int(x) for x in args.layers.split(",")]

    docs = [json.loads(l) for l in Path(args.docs).open(encoding="utf8") if l.strip()]
    prompts = []
    for i, rec in enumerate(docs[: args.n_docs]):
        ctx = rec["context"][:4000]
        prompts.append((f"doc{i}_q1", i, f"Document:\n{ctx}\n\nQuestion: What is the main point?\nAnswer:"))
        prompts.append((f"doc{i}_q2", i, f"Document:\n{ctx}\n\nQuestion: Based on the text, what is the main point?\nAnswer:"))

    caps = {}
    for rid, di, text in prompts:
        caps[rid] = capture(model, tok, text, layers[0], args.max_tokens, layers=layers)
        print(f"captured {rid}", flush=True)

    pairs = []
    ids = [p[0] for p in prompts]
    doc_of = {p[0]: p[1] for p in prompts}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            same = doc_of[a] == doc_of[b]
            # safe 对只取同文档的 q1/q2；跨文档对作为 unsafe
            s, r = features(caps[a], caps[b], layers, args.rank)
            pairs.append({"a": a, "b": b, "safe": same, "s_bar": s, "rho": r})
            print(f"pair {a}/{b} safe={same} s={s:.4f} rho={r:.4f}", flush=True)

    result = {
        "model": args.model, "layers": layers, "rank": args.rank,
        "n_pairs": len(pairs),
        "n_safe": sum(1 for p in pairs if p["safe"]),
        "n_unsafe": sum(1 for p in pairs if not p["safe"]),
        "pairs": pairs,
        "principal_angle_scan": pr_scan(pairs, "s_bar"),
        "residual_scan": pr_scan(pairs, "rho", reverse=True),
        "note": "s̄ 越大越相似（rev6 精判）；ρ 越小越相似（RC-PSM 残差门限）。"
                "safe=同文档，unsafe=跨文档。",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("pairs", "principal_angle_scan", "residual_scan")}, indent=2))


if __name__ == "__main__":
    main()
