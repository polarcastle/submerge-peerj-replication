#!/usr/bin/env python
"""E12：真实摘要任务上的质量评估（ROUGE），而非仅首 token 一致性。

对 gov_report 文档分别用 FullKV / SVD 压缩 / 前缀+合并 生成摘要，
以 LongBench 提供的参考摘要计算 ROUGE，检验压缩与合并是否损害任务质量。

用法：
    python3 scripts/rev7_e12_task_quality.py \
      --model models_local/qwen35-2b --n_docs 2 --max_new_tokens 96 \
      --out results_rev7/e12_task_quality/rouge.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.cache.submerge_cache import SubMergeCache, patch_model, unpatch_model
from submerge.constants import FULL_ATTN_LAYERS

PROMPT = "Summarise the following report in a few sentences.\n\nReport:\n{doc}\n\nSummary:"


def generate(model, tok, text, layers, rk, rv, arm, max_tokens, max_new, stop_id):
    # 与 E20 同一编码协议：chat template + 关闭 thinking。
    # 直接用裸文本 encode 时，压缩臂可能生成 <think> 标记并立即终止，
    # 那属于协议不一致造成的假象，不应计入质量差异。
    kwargs = dict(add_generation_prompt=True, tokenize=True, return_dict=True)
    if "enable_thinking" in (getattr(tok, "chat_template", "") or ""):
        kwargs["enable_thinking"] = False
    enc = tok.apply_chat_template([{"role": "user", "content": text}], **kwargs)
    ids = enc["input_ids"] if (hasattr(enc, "keys") and "input_ids" in enc) else enc
    if ids and isinstance(ids[0], int):
        ids = [ids]
    ids = torch.tensor(ids, dtype=torch.long)[:, -max_tokens:]
    if arm == "full":
        unpatch_model(model)
        cache = None
    else:
        patch_model(model, mode="svd", expected_layers=len(layers))
        tc = getattr(model.config, "text_config", model.config)
        rt = {l: {"rK": rk, "rV": rv} for l in layers}
        cache = SubMergeCache(tc, layers, mode="svd", rank_table=rt, value_basis=None)
    out = []
    with torch.inference_mode():
        step = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = step.past_key_values
        nxt = int(step.logits[:, -1, :].argmax(-1).item())
        out.append(nxt)
        for _ in range(max_new - 1):
            if nxt >= stop_id:
                break
            step = model(torch.tensor([[nxt]]), past_key_values=cache,
                         use_cache=True, logits_to_keep=1)
            cache = step.past_key_values
            nxt = int(step.logits[:, -1, :].argmax(-1).item())
            out.append(nxt)
    return tok.decode(out, skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-2b")
    ap.add_argument("--docs", default="data/longbench/extracted/gov_report.jsonl")
    ap.add_argument("--n_docs", type=int, default=2)
    ap.add_argument("--layers", default="3,7,11,15,19,23")
    ap.add_argument("--rk", type=int, default=96)
    ap.add_argument("--rv", type=int, default=128)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--stop_token_min_id", type=int, default=248044)
    ap.add_argument("--arms", default="full,compress")
    ap.add_argument("--out", default="results_rev7/e12_task_quality/rouge.json")
    args = ap.parse_args()

    from rouge import Rouge
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = [int(x) for x in args.layers.split(",")]
    arms = [a.strip() for a in args.arms.split(",")]
    rouge = Rouge()

    rows = []
    docs = [json.loads(l) for l in Path(args.docs).open(encoding="utf8") if l.strip()]
    for i, rec in enumerate(docs[: args.n_docs]):
        prompt = PROMPT.format(doc=rec["context"][:6000])
        reference = rec["answers"][0] if rec.get("answers") else ""
        gens = {}
        for arm in arms:
            text = generate(model, tok, prompt, layers, args.rk, args.rv, arm,
                            args.max_tokens, args.max_new_tokens, args.stop_token_min_id)
            gens[arm] = text
            scores = rouge.get_scores(text, reference)[0] if text.strip() and reference else {}
            rows.append({"doc_index": i, "arm": arm, "generated": text,
                         "n_chars": len(text),
                         "rouge1_f": scores.get("rouge-1", {}).get("f"),
                         "rouge2_f": scores.get("rouge-2", {}).get("f"),
                         "rougeL_f": scores.get("rouge-l", {}).get("f")})
            print(f"[E12] doc{i} arm={arm} rougeL={rows[-1]['rougeL_f']} chars={len(text)}",
                  flush=True)
        if len(arms) > 1:
            base = gens[arms[0]]
            for arm in arms[1:]:
                print(f"       {arm} vs {arms[0]} identical={gens[arm] == base}", flush=True)

    by_arm = {}
    for arm in arms:
        vals = [r["rougeL_f"] for r in rows if r["arm"] == arm and r["rougeL_f"] is not None]
        by_arm[arm] = {"n": len(vals), "rougeL_mean": sum(vals) / len(vals) if vals else None}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "summary": by_arm, "rows": rows},
                              indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(by_arm, indent=2))


if __name__ == "__main__":
    main()
