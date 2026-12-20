#!/usr/bin/env python
"""rev7 参考执行器 sanity：同租户完全相同请求的合并输出须等于独立 SVD。"""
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
    out = Path("results_rev7/reference_sanity_exact_basis")
    out.mkdir(parents=True, exist_ok=True)
    requests, _ = load_hardmerge("results_rev7/hardmerge")
    source = dict(requests["hm_000000"])
    model, tokenizer = load_model(MODEL_PATH)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": source["prompt_text"]}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=True)["input_ids"]
    if ids and isinstance(ids[0], int):
        ids = [ids]
    ids = torch.tensor(ids, dtype=torch.long)
    if ids.shape[1] > 8192:
        ids = torch.cat([ids[:, :4096], ids[:, -4096:]], dim=1)
    harness = Harness(model, tokenizer, str(out / "independent.jsonl"), "rev7_reference_sanity")
    independent = harness.run_sample("duplicate_b", source["task"], ids.cuda(), "uniform_svd",
                                     16, seed=42)

    cohort = []
    for i, suffix in enumerate(("a", "b")):
        req = dict(source)
        req.update({"request_id": f"duplicate_{suffix}", "cohort_id": "duplicate_sanity",
                    "member_idx": i, "doc_id": source["source_doc_id"],
                    "role": "reference_merge", "arrival_ts": 0.0, "group_size_tags": [2],
                    "gen_meta": {}})
        cohort.append(req)
    reference_path = out / "duplicate_merge.jsonl"
    cohort_harness = CohortHarness(
        model, tokenizer,
        merger={"tau": 0.0, "tau_e": -1.0, "eta": 0.15, "eps": 0.9, "eps_c": 0.9},
        merge_config_path=None, embed_fn=lambda _: np.array([1.0], dtype=np.float32),
        out_jsonl=str(reference_path), experiment="rev7_reference_sanity",
        use_chat_template=True, max_input_tokens=8192, forced=True,
        include_prefill_token=True)
    group = cohort_harness.run_group(cohort, 2, eta=0.15, decode_max_new_tokens=16,
                                     require_caches=True, decode_micro_batch=1)
    decode = [r for r in (json.loads(line) for line in reference_path.read_text().splitlines())
              if r.get("phase") == "decode"]
    merged = next(r for r in decode if r["sample_id"] == "duplicate_b")
    independent_text = _canonical_text(tokenizer, independent["output_ids"])
    merged_text = _canonical_text(tokenizer, merged["output_ids"])
    prefill = [json.loads(line) for line in reference_path.read_text().splitlines()]
    member_prefill = next(r for r in prefill if r.get("phase") == "prefill"
                          and r.get("sample_id") == "duplicate_b")
    master_state = next(st for st in group.members if st.group_role == "master")
    member_state = next(st for st in group.members if st.request["request_id"] == "duplicate_b")
    layer_errors = {}
    for layer in master_state.cache.full_attn_layers:
        master_comp = master_state.cache.layers[layer].compressor
        member_comp = member_state.cache.layers[layer].compressor
        K_ref, V_ref = master_comp.reconstruct()
        K_merged, V_merged = member_comp.reconstruct()
        T = master_state.input_len
        K_ref, K_merged = K_ref[:, :T].float(), K_merged[:, :T].float()
        V_ref, V_merged = V_ref[:, :T].float(), V_merged[:, :T].float()
        layer_errors[str(layer)] = {
            "key_relative_error": float((K_merged - K_ref).norm() / (K_ref.norm() + 1e-12)),
            "value_relative_error": float((V_merged - V_ref).norm() / (V_ref.norm() + 1e-12)),
            "key_max_abs_error": float((K_merged - K_ref).abs().max()),
        }
    result = {
        "status": "passed" if independent_text == merged_text else "failed",
        "source_request_id": source["request_id"], "input_length": int(ids.shape[1]),
        "independent_output_ids": independent["output_ids"],
        "merged_output_ids": merged["output_ids"],
        "independent_output": independent_text, "merged_output": merged_text,
        "outputs_match": independent_text == merged_text,
        "member_bytes": merged["req_bytes"],
        "member_deltaC_rank": merged["deltaC_rank_rc"],
        "member_s_bar": merged["s_bar"],
        "member_prefill_bytes_breakdown": member_prefill["bytes_breakdown"],
        "layer_reconstruction_errors_vs_identical_master": layer_errors,
        "next_tokens_equal": master_state.next_token == member_state.next_token,
        "max_peak_memory_mib": max(independent["peak_mem_mib"], merged["peak_mem_mib"]),
        "forced_flag_recorded": all(r.get("forced") is True for r in prefill),
    }
    cohort_harness.release_group(group)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["outputs_match"]:
        raise SystemExit("identical-request reference merge failed")


if __name__ == "__main__":
    main()
