#!/usr/bin/env python
"""E2 单请求压缩主表（实验说明书 Sec. 5 E2）。

用法:
  python scripts/e2_single.py --config full,A,B,C --bench longbench --tasks narrativeqa,... \
      --out results/e2_single/e2_longbench.csv
  python scripts/e2_single.py --config full,A,B,C --bench ruler --len 4096 8192 --out ...
  python scripts/e2_single.py --config full,A,B,C --bench ppl --seq_len 4096 --out ...

同一进程内先跑 full 再跑压缩配置（配置按传入顺序，调用方把 full 放最前）。
样本级 JSONL 落盘于 CSV 同目录（断点续跑），CSV 为实验级汇总。
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd
import torch

from submerge.constants import MODEL_PATH
from submerge.eval.harness import Harness, load_model

LONGBENCH_SUBSET6 = ["narrativeqa", "qasper", "hotpotqa", "gov_report",
                     "passage_retrieval_en", "trec"]


def to_ids(tok, prompt: str) -> torch.Tensor:
    """生成式任务统一走 chat 模板（instruct 模型），关闭 thinking。

    与说明书口径的偏差记录：说明书未指定 chat 模板；本模型为 thinking 版
    instruct 模型，裸 prompt 会把生成预算耗在 <think> 段上，故采用
    enable_thinking=False 的 chat 模板（贪婪解码不变）。
    """
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True, return_dict=True)
    ids = enc["input_ids"]
    if ids and isinstance(ids[0], int):  # v5 单对话返回扁平 list，需补 batch 维
        ids = [ids]
    return torch.tensor(ids, dtype=torch.long)


def run_longbench(h: Harness, tok, configs, tasks, out_csv, max_samples_per_task=None):
    from submerge.eval.datasets import load_longbench, score_longbench
    samples = load_longbench(tasks=tasks, max_tokens=16000, tokenizer=tok)
    print(f"[e2-longbench] {len(samples)} samples from tasks={tasks}")
    # full 优先
    for cfg in sorted(configs, key=lambda c: c != "full"):
        for s in samples:
            if h.is_done(s["sample_id"], cfg):
                continue
            ids = to_ids(tok, s["prompt"]).to("cuda")
            if ids.shape[1] > 16000:
                half = 8000
                ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
            rec = h.run_sample(
                s["sample_id"], s["task"], ids, cfg, s["max_gen"],
                score_fn=lambda out_ids, s=s: {
                    "score": score_longbench(s["task"],
                                             tok.decode(out_ids, skip_special_tokens=True),
                                             s["answers"], s.get("all_classes")),
                    "metric": "longbench_official",
                },
                extra={"truncated": bool(s.get("truncated", False)),
                       "orig_len": s.get("orig_len"), "kept_len": s.get("kept_len")})
            print(f"[e2-longbench] {cfg} {s['sample_id']} score={rec.get('score'):.3f} "
                  f"ttft={rec['ttft_ms']:.0f}ms peak={rec['peak_mem_mib']:.0f}MiB")


def run_ruler(h: Harness, tok, configs, lengths, out_csv, n_per_task=100):
    from submerge.eval.datasets import gen_ruler, score_ruler
    for seq_len in lengths:
        samples = gen_ruler(seq_len=seq_len, n_per_task=n_per_task, seed=42, tokenizer=tok)
        print(f"[e2-ruler] len={seq_len}: {len(samples)} samples")
        for cfg in sorted(configs, key=lambda c: c != "full"):
            for s in samples:
                if h.is_done(s["sample_id"], cfg):
                    continue
                ids = to_ids(tok, s["prompt"]).to("cuda")
                rec = h.run_sample(
                    s["sample_id"], s["task"], ids, cfg, s["max_gen"],
                    score_fn=lambda out_ids, s=s: {
                        "score": score_ruler(tok.decode(out_ids, skip_special_tokens=True),
                                             s["answers"]),
                        "metric": "ruler_containment",
                    })
                print(f"[e2-ruler] {cfg} {s['sample_id']} score={rec.get('score'):.2f}")


def run_ppl(h: Harness, tok, configs, seq_len, out_csv):
    from submerge.eval.datasets import load_wikitext_chunks
    chunks = load_wikitext_chunks(tok, seq_len=seq_len, stride=seq_len)
    print(f"[e2-ppl] {len(chunks)} chunks of {seq_len}")
    for cfg in sorted(configs, key=lambda c: c != "full"):
        for i, ids in enumerate(chunks):
            sid = f"wikitext2_{i:04d}"
            if h.is_done(sid, cfg):
                continue
            rec = h.run_ppl_chunk(sid, ids.to("cuda"), cfg)
            if (i + 1) % 10 == 0:
                print(f"[e2-ppl] {cfg} chunk {i+1}/{len(chunks)}")


def summarize(jsonl_path: str, out_csv: str) -> None:
    rows = [json.loads(l) for l in open(jsonl_path)]
    if not rows:
        print("[e2] no records yet")
        return
    df = pd.DataFrame(rows)
    agg = {"score": ["mean", "std", "count"], "peak_mem_mib": "max",
           "kv_equiv_bytes_per_token": "mean", "ttft_ms": ["median", lambda x: x.quantile(0.95)],
           "tpot_ms": "median"}
    g = df.groupby(["experiment", "config", "task"], dropna=False).agg(agg)
    g.columns = ["_".join(c).strip("_") for c in g.columns]
    g = g.reset_index().rename(columns={
        "score_mean": "score_mean", "score_std": "score_std", "score_count": "n_samples",
        "ttft_ms_median": "ttft_p50_ms", "ttft_ms_<lambda>": "ttft_p95_ms",
        "tpot_ms_median": "tpot_p50_ms"})
    # PPL 行：nll_sum → ppl
    ppl_rows = df[df["metric"] == "nll_sum"]
    if len(ppl_rows):
        ppl = ppl_rows.groupby(["experiment", "config"]).apply(
            lambda x: math.exp(x["score"].sum() / x["n_tokens"].sum()),
            include_groups=False).reset_index(name="ppl")
        ppl["task"] = "wikitext2_ppl"
        g = g.merge(ppl, on=["experiment", "config", "task"], how="left")
    g.to_csv(out_csv, index=False)
    print(f"[e2] summary -> {out_csv}")
    print(g.to_string(max_rows=60))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="逗号分隔，如 full,A,B,C")
    ap.add_argument("--bench", required=True, choices=["longbench", "ruler", "ppl"])
    ap.add_argument("--tasks", default=None, help="longbench 任务子集，逗号分隔；缺省 subset6；'all' 为全部")
    ap.add_argument("--len", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--n_per_task", type=int, default=100)
    ap.add_argument("--max_samples_per_task", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    configs = args.config.split(",")
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    jsonl = str(out_csv.with_suffix(".jsonl"))

    model, tok = load_model(MODEL_PATH)
    h = Harness(model, tok, jsonl, experiment=f"e2_{args.bench}")

    if args.bench == "longbench":
        tasks = args.tasks.split(",") if args.tasks else LONGBENCH_SUBSET6
        if args.tasks == "all":
            tasks = None
        run_longbench(h, tok, configs, tasks, str(out_csv), args.max_samples_per_task)
    elif args.bench == "ruler":
        run_ruler(h, tok, configs, args.len, str(out_csv), args.n_per_task)
    else:
        run_ppl(h, tok, configs, args.seq_len, str(out_csv))
    summarize(jsonl, str(out_csv))


if __name__ == "__main__":
    main()
