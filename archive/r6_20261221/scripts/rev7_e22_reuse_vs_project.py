#!/usr/bin/env python
"""E22 端到端误差对比：KVShare 式直接复用 vs SubMerge 式子空间投影。

同一对请求、同一份真实 K/V/q：
  reuse   对齐共享文本段，直接搬用参考请求的 K/V（不匹配段保留当前值）
  project 用参考请求的右奇异基构造共享子空间，对当前 K 做投影重构（SubMerge 方式）

比较两者相对"完全不复用"的注意力输出误差，回答：
**非前缀场景下，子空间投影是否比直接搬运更保真？**

用法：
    python3 scripts/rev7_e22_reuse_vs_project.py \
      --requests /tmp/e22_short_req.jsonl --model models_local/qwen35-4b \
      --layers 3,7,11 --out results_rev7/e22_reuse_vs_project/compare.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rev7_e13_real_bound import capture
from rev7_e22_kv_drift import longest_common_block


def attn_out(k, v, q):
    logits = (k @ q) / (k.shape[1] ** 0.5)
    probs = torch.softmax(logits, dim=0)
    return probs @ v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--model", default="models_local/qwen35-4b")
    ap.add_argument("--layers", default="3,7,11")
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--out", default="results_rev7/e22_reuse_vs_project/compare.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = [int(x) for x in args.layers.split(",")]

    reqs = [json.loads(l) for l in Path(args.requests).open(encoding="utf8") if l.strip()]
    base = next(r for r in reqs if r["request_id"].endswith("__prefix"))
    other = next(r for r in reqs if r["request_id"].endswith("__lead"))

    ta = tok(base["prompt"], add_special_tokens=False)["input_ids"][-args.max_tokens:]
    tb = tok(other["prompt"], add_special_tokens=False)["input_ids"][-args.max_tokens:]
    span, ia, ib = longest_common_block(ta, tb)

    ca = capture(model, tok, base["prompt"], layers[0], args.max_tokens, layers=layers)
    cb = capture(model, tok, other["prompt"], layers[0], args.max_tokens, layers=layers)

    rows = []
    for layer in layers:
        for head in range(ca[layer]["k"].shape[1]):
            ka, va = ca[layer]["k"][:, head], ca[layer]["v"][:, head]
            kb, vb = cb[layer]["k"][:, head], cb[layer]["v"][:, head]
            q = ca[layer]["q"][-1, head]
            ref = attn_out(ka, va, q)

            # 方案 A：直接复用参考请求在共享段上的 K/V
            k_reuse, v_reuse = ka.clone(), va.clone()
            n = min(span, ka.shape[0] - ia, kb.shape[0] - ib)
            if n > 0:
                k_reuse[ia:ia + n] = kb[ib:ib + n]
                v_reuse[ia:ia + n] = vb[ib:ib + n]
            out_reuse = attn_out(k_reuse, v_reuse, q)

            # KVShare 式选择性重算（DHD 简化版）：
            # 偏差最大的 top-p% token 用回当前请求的真实 K/V（等价于对这些 token 重算）。
            deviation = (k_reuse - ka).norm(dim=1) + (v_reuse - va).norm(dim=1)
            order = torch.argsort(deviation, descending=True)
            dhd = {}
            for pct in (0.05, 0.10, 0.20, 0.50):
                k_d, v_d = k_reuse.clone(), v_reuse.clone()
                take = order[: max(1, int(len(order) * pct))]
                k_d[take] = ka[take]
                v_d[take] = va[take]
                dhd[pct] = torch.linalg.norm(attn_out(k_d, v_d, q) - ref).item()

            # 方案 B：SubMerge 式共享子空间投影
            _, _, vh = torch.linalg.svd(kb, full_matrices=False)
            qs = vh[: min(args.rank, vh.shape[0])].T.contiguous()
            k_proj = ka @ qs @ qs.T
            out_proj = attn_out(k_proj, va, q)

            rows.append({
                "layer": layer, "head": head, "shared_span": int(n),
                "reuse_err": torch.linalg.norm(out_reuse - ref).item(),
                "project_err": torch.linalg.norm(out_proj - ref).item(),
                "dhd_recompute_err": dhd,
            })
            print(f"L{layer} H{head}: reuse={rows[-1]['reuse_err']:.4f} "
                  f"project={rows[-1]['project_err']:.4f} "
                  f"dhd10%={dhd[0.10]:.4f} dhd20%={dhd[0.20]:.4f}", flush=True)

    summary = {
        "model": args.model, "rank": args.rank, "shared_span": int(span),
        "n_cases": len(rows),
        "reuse_err_mean": sum(r["reuse_err"] for r in rows) / len(rows),
        "project_err_mean": sum(r["project_err"] for r in rows) / len(rows),
        "reuse_better_cases": sum(1 for r in rows if r["reuse_err"] < r["project_err"]),
        "dhd_mean": {str(p): sum(r["dhd_recompute_err"][p] for r in rows) / len(rows)
                     for p in (0.05, 0.10, 0.20, 0.50)},
        "rows": rows,
        "note": "reuse=直接搬运参考 K/V；project=共享右奇异基投影（SubMerge）。误差为注意力输出 L2。",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
