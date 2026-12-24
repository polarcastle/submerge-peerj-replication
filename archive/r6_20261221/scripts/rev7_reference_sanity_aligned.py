#!/usr/bin/env python
"""rev7 同协议 sanity：Cohort 独立 SVD 与相同请求合并必须逐 token 一致。"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from submerge.constants import MODEL_PATH
from submerge.eval.cohort_harness import CohortHarness
from submerge.eval.hardmerge_runner import load_hardmerge
from submerge.eval.harness import load_model


def _read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def _request(source, suffix, cohort_id):
    req = dict(source)
    req.update({"request_id": f"duplicate_{suffix}", "cohort_id": cohort_id,
                "member_idx": 0 if suffix == "a" else 1, "doc_id": source["source_doc_id"],
                "role": "reference_merge", "arrival_ts": 0.0, "group_size_tags": [2],
                "gen_meta": {}})
    return req


def main() -> None:
    out = Path("results_rev7/reference_sanity_aligned")
    out.mkdir(parents=True, exist_ok=True)
    requests, _ = load_hardmerge("results_rev7/hardmerge")
    source = requests["hm_000000"]
    model, tokenizer = load_model(MODEL_PATH)

    def harness(path, experiment, forced):
        return CohortHarness(
            model, tokenizer,
            merger={"tau": 0.0 if forced else 0.997, "tau_e": -1.0 if forced else 0.8,
                    "eta": 0.15, "eps": 0.9, "eps_c": 0.9},
            merge_config_path=None, embed_fn=lambda _: np.array([1.0], dtype=np.float32),
            out_jsonl=str(path), experiment=experiment, use_chat_template=True,
            max_input_tokens=8192, forced=forced, include_prefill_token=True)

    independent_h = harness(out / "independent_cohort.jsonl", "rev7_aligned_independent", False)
    independent_group = independent_h.run_group(
        [_request(source, "b", "independent_sanity")], 1, decode_max_new_tokens=16,
        require_caches=True, decode_micro_batch=1)
    independent_records = _read(out / "independent_cohort.jsonl")
    independent = next(r for r in independent_records if r.get("phase") == "decode")
    independent_h.release_group(independent_group)

    reference_h = harness(out / "merged_cohort.jsonl", "rev7_aligned_merge", True)
    group = reference_h.run_group(
        [_request(source, "a", "aligned_sanity"), _request(source, "b", "aligned_sanity")],
        2, decode_max_new_tokens=16, require_caches=True, decode_micro_batch=1)
    merged = next(r for r in _read(out / "merged_cohort.jsonl")
                  if r.get("phase") == "decode" and r["sample_id"] == "duplicate_b")
    master_state = next(st for st in group.members if st.group_role == "master")
    member_state = next(st for st in group.members if st.request["request_id"] == "duplicate_b")
    layer_errors = {}
    for layer in master_state.cache.full_attn_layers:
        ref_comp = master_state.cache.layers[layer].compressor
        merged_comp = member_state.cache.layers[layer].compressor
        K_ref, V_ref = ref_comp.reconstruct()
        K_merged, V_merged = merged_comp.reconstruct()
        T = master_state.input_len
        K_ref, K_merged = K_ref[:, :T].float(), K_merged[:, :T].float()
        V_ref, V_merged = V_ref[:, :T].float(), V_merged[:, :T].float()
        layer_errors[str(layer)] = {
            "key_relative_error": float((K_merged - K_ref).norm() / (K_ref.norm() + 1e-12)),
            "value_relative_error": float((V_merged - V_ref).norm() / (V_ref.norm() + 1e-12)),
        }
    outputs_match = independent["output_ids"] == merged["output_ids"]
    result = {
        "status": "passed" if outputs_match else "failed", "outputs_match": outputs_match,
        "protocol": "Cohort prefill-SVD + native full-KV decode for both independent and merged arms",
        "include_prefill_token": True,
        "independent_output_ids": independent["output_ids"],
        "merged_output_ids": merged["output_ids"],
        "independent_input_length": independent["input_len"],
        "layer_reconstruction_errors": layer_errors,
        "max_peak_memory_mib": max(independent["peak_mem_mib"], merged["peak_mem_mib"]),
    }
    reference_h.release_group(group)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not outputs_match:
        raise SystemExit("aligned identical-request sanity failed")


if __name__ == "__main__":
    main()
