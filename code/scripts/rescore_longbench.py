#!/usr/bin/env python
"""离线重打分（CPU）：按"首个特殊 token 截断"口径重算生成式任务分数。

背景（实测发现，NOTES.md #14）：压缩配置解码时模型可能不在 eos 停住而继续生成
虚假对话轮次（如正确答案后接 "user\nAnswer the question..."），使 F1 分暴跌。
output_ids 已落盘，离线按 id>=248044 截断后重算分数即可，无需重跑 GPU。
对所有配置（含 full）统一适用，保证同口径。

用法: python scripts/rescore_longbench.py [--inplace]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

SPECIAL_MIN = 248044


def truncate_at_special(output_ids: list[int]) -> list[int]:
    for i, t in enumerate(output_ids):
        if t >= SPECIAL_MIN:
            return output_ids[:i]
    return output_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="results/e2_single/e2_longbench.jsonl")
    ap.add_argument("--inplace", action="store_true", help="覆写 JSONL 并重算汇总 CSV")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from submerge.constants import MODEL_PATH
    from submerge.eval.datasets import load_longbench, score_longbench
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    samples = {s["sample_id"]: s for s in load_longbench(tasks=None, tokenizer=None)}

    rows = [json.loads(l) for l in open(args.jsonl)]
    n_changed = 0
    for r in rows:
        if "output_ids" not in r:
            continue
        trunc = truncate_at_special(r["output_ids"])
        if len(trunc) != len(r["output_ids"]):
            n_changed += 1
        s = samples.get(r["sample_id"])
        if s is None:
            continue
        pred = tok.decode(trunc, skip_special_tokens=True)
        r["score"] = score_longbench(r["task"], pred, s["answers"], s.get("all_classes"))
        r["metric"] = "longbench_official_rescored_stop_at_special"
    print(f"truncated-and-rescored: {n_changed}/{len(rows)}")

    if args.inplace:
        with open(args.jsonl, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        import pandas as pd
        df = pd.DataFrame(rows)
        g = df.groupby(["config", "task"])["score"].agg(["mean", "count"]).reset_index()
        print(g.pivot(index="task", columns="config", values="mean").round(3).to_string())
        # 量纲统一：F1/EM/分类（max<=1.5 的任务）×100
        means = df.groupby(["config", "task"])["score"].mean()
        f1_like = [t for t in means.index.levels[1] if means[(slice(None), t)].max() <= 1.5]
        df["score100"] = df.apply(
            lambda r: r["score"] * 100 if r["task"] in f1_like else r["score"], axis=1)
        summ = df.groupby("config")["score100"].mean().round(2).sort_values(ascending=False)
        print("\n=== 6 任务平均（×100 统一量纲） ===")
        print(summ.to_string())
        df.to_csv(args.jsonl.replace(".jsonl", "_rescored.csv"), index=False)


if __name__ == "__main__":
    main()
