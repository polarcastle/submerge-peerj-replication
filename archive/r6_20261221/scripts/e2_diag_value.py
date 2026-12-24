#!/usr/bin/env python
"""B/C 崩塌分解诊断（NOTES.md #15）：在 hotpotqa 全量上隔离三个因子。

臂：
  B                 既有（逐层秩表 + 校准 Value 基）——已跑，直接读
  B_nocalv          逐层秩表 + 逐请求 Value SVD —— 隔离"校准基"因子
  B_unifK_calibV    均匀 rK=96 + 逐层 rV + 校准基 —— 隔离"逐层 rK"因子
  B_unifV_calibV    逐层 rK + 均匀 rV=128 + 校准基 —— 隔离"逐层 rV"因子
  uniform_svd       既有（均匀 + 逐请求 V）——已跑
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch

from submerge.constants import FULL_ATTN_LAYERS, MODEL_PATH
from submerge.eval.harness import Harness, load_model


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e2_single import to_ids  # noqa: E402  重新导入（sys.path 修正后）
    from submerge.eval.datasets import load_longbench, score_longbench

    model, tok = load_model(MODEL_PATH)
    out_jsonl = "results/e2_single/e2_diag_value.jsonl"
    h = Harness(model, tok, out_jsonl, experiment="e2_diag_value")

    rt_B = {int(l): r for l, r in
            json.load(open("results/env/rank_table.json"))["tables"]["B"].items()}
    rt_unifK = {l: {"rK": 96, "rV": r["rV"]} for l, r in rt_B.items()}
    rt_unifV = {l: {"rK": r["rK"], "rV": 128} for l, r in rt_B.items()}
    h.factory.register_custom("B_unifK_calibV", rt_unifK, use_calib_value=True)
    h.factory.register_custom("B_unifV_calibV", rt_unifV, use_calib_value=True)

    samples = load_longbench(tasks=["hotpotqa"], max_tokens=16000, tokenizer=tok)
    print(f"[diag] hotpotqa samples: {len(samples)}")
    for cfg in ("B_nocalv", "B_unifK_calibV", "B_unifV_calibV"):
        for s in samples:
            if h.is_done(s["sample_id"], cfg):
                continue
            ids = to_ids(tok, s["prompt"]).cuda()
            if ids.shape[1] > 16000:
                half = 8000
                ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
            rec = h.run_sample(
                s["sample_id"], s["task"], ids, cfg, s["max_gen"],
                score_fn=lambda out_ids, s=s: {
                    "score": score_longbench(s["task"],
                                             tok.decode(out_ids, skip_special_tokens=True),
                                             s["answers"], s.get("all_classes")),
                    "metric": "raw"})
            print(f"[diag] {cfg} {s['sample_id']} score={rec.get('score'):.3f}")
    print("[diag] DONE")


if __name__ == "__main__":
    main()
