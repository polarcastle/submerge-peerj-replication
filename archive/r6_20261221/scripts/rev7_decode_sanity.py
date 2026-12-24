#!/usr/bin/env python
"""rev7 对照：CohortHarness 在不合并时须复现 Harness 的 uniform SVD 解码。"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from submerge.constants import MODEL_PATH
from submerge.eval.cohort_harness import CohortHarness
from submerge.eval.hardmerge_runner import load_hardmerge
from submerge.eval.harness import Harness, load_model
from rev7_label_smoke import _canonical_text


def main() -> None:
    out = Path("results_rev7/decode_sanity_default_position")
    out.mkdir(parents=True, exist_ok=True)
    requests, _ = load_hardmerge("results_rev7/hardmerge")
    req = dict(requests["hm_000000"])
    model, tokenizer = load_model(MODEL_PATH)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": req["prompt_text"]}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=True)["input_ids"]
    if ids and isinstance(ids[0], int):
        ids = [ids]
    ids = torch.tensor(ids, dtype=torch.long)
    if ids.shape[1] > 8192:
        ids = torch.cat([ids[:, :4096], ids[:, -4096:]], dim=1)
    harness = Harness(model, tokenizer, str(out / "independent.jsonl"), "rev7_decode_sanity")
    independent = harness.run_sample("decode_only", req["task"], ids.cuda(), "uniform_svd", 16)

    req.update({"request_id": "decode_only", "cohort_id": "decode_only", "member_idx": 0,
                "doc_id": req["source_doc_id"], "role": "decode_only", "arrival_ts": 0.0,
                "group_size_tags": [1], "gen_meta": {}})
    reference_path = out / "cohort_decode.jsonl"
    cohort = CohortHarness(
        model, tokenizer, merger={"tau": 0.997, "tau_e": 0.8, "eta": 0.15,
                                  "eps": 0.9, "eps_c": 0.9},
        merge_config_path=None, embed_fn=lambda _: np.array([1.0], dtype=np.float32),
        out_jsonl=str(reference_path), experiment="rev7_decode_sanity",
        max_input_tokens=8192, include_prefill_token=True)
    group = cohort.run_group([req], 1, decode_max_new_tokens=16,
                             require_caches=True, decode_micro_batch=1)
    records = [json.loads(line) for line in reference_path.read_text().splitlines()]
    merged = next(r for r in records if r.get("phase") == "decode")
    independent_text = _canonical_text(tokenizer, independent["output_ids"])
    cohort_text = _canonical_text(tokenizer, merged["output_ids"])
    result = {"status": "passed" if independent_text == cohort_text else "failed",
              "input_length": int(ids.shape[1]),
              "independent_output_ids": independent["output_ids"],
              "cohort_output_ids": merged["output_ids"],
              "independent_output": independent_text, "cohort_output": cohort_text,
              "outputs_match": independent_text == cohort_text,
              "group_role": merged["group_role"],
              "peak_memory_mib": max(independent["peak_mem_mib"], merged["peak_mem_mib"])}
    cohort.release_group(group)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["outputs_match"]:
        raise SystemExit("cohort independent decode differs from Harness")


if __name__ == "__main__":
    main()
