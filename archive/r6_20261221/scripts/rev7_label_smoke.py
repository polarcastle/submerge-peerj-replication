#!/usr/bin/env python
"""rev7 小规模参考标签闭环：FullKV / SVD-only / 强制参考合并。"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from submerge.analysis.eta_sweep import token_f1
from submerge.constants import MODEL_PATH
from submerge.eval.cohort_harness import CohortHarness
from submerge.eval.hardmerge_runner import load_hardmerge
from submerge.eval.harness import Harness, load_model

STOP_TOKEN_MIN_ID = 248044


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _canonical_text(tokenizer, ids: list[int]) -> str:
    kept = []
    for token in ids:
        if int(token) >= STOP_TOKEN_MIN_ID:
            break
        kept.append(int(token))
    return tokenizer.decode(kept, skip_special_tokens=True).strip()


def _select_pairs(pairs: list[dict], split: str, all_pairs: bool = False) -> list[dict]:
    if all_pairs:
        return [p for p in pairs if p["split"] == split
                and p["evaluation_scope"] != "isolation_only"]
    selected, seen = [], set()
    for pair in pairs:
        if pair["split"] != split or pair["evaluation_scope"] == "isolation_only":
            continue
        key = (pair["pair_type"], pair.get("pair_subtype"))
        if key not in seen:
            selected.append(pair)
            seen.add(key)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="results_rev7/hardmerge_smoke")
    parser.add_argument("--feature_dir", default="results_rev7/e11_smoke")
    parser.add_argument("--out_dir", default="results_rev7/e11_label_smoke")
    parser.add_argument("--split", default="development")
    parser.add_argument("--all_pairs", action="store_true")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--quality_budget", type=float, default=0.02,
                        help="merge-induced loss budget")
    parser.add_argument("--total_quality_budget", type=float, default=0.05,
                        help="additional total-loss budget versus FullKV")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = Path(args.dataset) / "label_protocol_frozen.json"
    protocol_status = "provisional_smoke_value_not_frozen_for_formal_calibration"
    protocol_hash = None
    if protocol_path.exists():
        import hashlib
        protocol = json.loads(protocol_path.read_text())
        expected = (protocol["max_input_tokens"], protocol["max_new_tokens"],
                    protocol["merge_induced_quality_budget"], protocol["total_quality_budget"])
        actual = (args.max_tokens, args.max_new_tokens, args.quality_budget, args.total_quality_budget)
        if actual != expected:
            raise SystemExit(f"label arguments differ from frozen protocol: {actual} != {expected}")
        protocol_status = "frozen:hardmerge_labels_rev7_v1"
        protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if args.split == "test":
        frozen = Path("results_rev7/e11_calibration/evaluation_on_development/frozen_thresholds.json")
        if not args.allow_test or protocol_hash is None or not frozen.is_file():
            raise SystemExit("test labels require --allow_test, frozen protocol and frozen thresholds")
    feature_summary = json.loads((Path(args.feature_dir) / "summary.json").read_text())
    if feature_summary.get("reference_output_reproducible") is False:
        raise SystemExit("FullKV reference outputs are not reproducible; fix that before labels")

    requests, pairs = load_hardmerge(args.dataset)
    selected = _select_pairs(pairs, args.split, args.all_pairs)
    predictions = {p["pair_id"]: p for p in _read_jsonl(Path(args.feature_dir) / "predictions.jsonl")
                   if p["status"] in ("smoke_features_only", "features_ok",
                                      "invalid_identical_after_truncation")}
    if args.all_pairs:
        available = set(predictions)
        selected = [p for p in selected if p["pair_id"] in available]
    invalid_pairs = [p for p in selected
                     if p["pair_type"] != "H9"
                     and predictions[p["pair_id"]].get("post_truncation_identical", False)]
    if invalid_pairs and not args.all_pairs:
        raise SystemExit(f"non-H9 pairs became identical after truncation: "
                         f"{[p['pair_id'] for p in invalid_pairs]}")
    if args.all_pairs:
        selected = [p for p in selected if p not in invalid_pairs]
    if not selected:
        raise SystemExit("no valid pairs available for reference labels")
    model, tokenizer = load_model(MODEL_PATH)
    independent_path = out / "independent_outputs.jsonl"
    harness = Harness(model, tokenizer, str(independent_path), "rev7_label_smoke")

    for pair in selected:
        member_id = predictions[pair["pair_id"]]["member_request_id"]
        req = requests[member_id]
        ids = harness_token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": req["prompt_text"]}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=True)["input_ids"]
        if ids and isinstance(ids[0], int):
            ids = [ids]
        ids = torch.tensor(ids, dtype=torch.long)
        if ids.shape[1] > args.max_tokens:
            half = args.max_tokens // 2
            ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
        ids = ids.cuda()
        if not harness.is_done(member_id, "full"):
            harness.run_sample(member_id, req["task"], ids, "full",
                               args.max_new_tokens, seed=42)

    independent_cohort_path = out / "independent_svd_cohort.jsonl"
    independent_cohort_existing = _read_jsonl(independent_cohort_path)
    independent_cohort_done = {r.get("sample_id") for r in independent_cohort_existing
                               if r.get("phase") == "decode"}
    independent_cohort = CohortHarness(
        model, tokenizer,
        merger={"tau": 0.997, "tau_e": 0.8, "eta": 0.15, "eps": 0.9, "eps_c": 0.9},
        merge_config_path=None, embed_fn=lambda _: np.array([1.0], dtype=np.float32),
        out_jsonl=str(independent_cohort_path), experiment="rev7_independent_svd",
        use_chat_template=True, max_input_tokens=args.max_tokens, forced=False,
        include_prefill_token=True)
    for pair in selected:
        member_id = predictions[pair["pair_id"]]["member_request_id"]
        if member_id in independent_cohort_done:
            continue
        req = dict(requests[member_id])
        req.update({"cohort_id": f"independent_{member_id}", "member_idx": 0,
                    "doc_id": req["source_doc_id"], "role": "independent_svd",
                    "arrival_ts": 0.0, "group_size_tags": [1], "gen_meta": {}})
        group = independent_cohort.run_group(
            [req], 1, decode_max_new_tokens=args.max_new_tokens,
            require_caches=True, decode_micro_batch=1)
        independent_cohort.release_group(group)

    reference_path = out / "reference_merge.jsonl"
    reference_existing = _read_jsonl(reference_path)
    decoded_request_pairs = {(r.get("cohort_id", "").removeprefix("reference_"), r.get("sample_id"))
                             for r in reference_existing if r.get("phase") == "decode"}
    cohort_harness = CohortHarness(
        model, tokenizer,
        merger={"tau": 0.0, "tau_e": -1.0, "eta": 0.15, "eps": 0.9, "eps_c": 0.9},
        merge_config_path=None, embed_fn=lambda _: np.array([1.0], dtype=np.float32),
        out_jsonl=str(reference_path), experiment="rev7_reference_merge_smoke",
        use_chat_template=True, max_input_tokens=args.max_tokens, forced=True,
        include_prefill_token=True)
    for pair in selected:
        if all((pair["pair_id"], pair[key]) in decoded_request_pairs
               for key in ("request_id_a", "request_id_b")):
            continue
        cohort = []
        for member_idx, key in enumerate(("request_id_a", "request_id_b")):
            req = dict(requests[pair[key]])
            req.update({"cohort_id": f"reference_{pair['pair_id']}", "member_idx": member_idx,
                        "doc_id": req["source_doc_id"], "role": "reference_merge",
                        "arrival_ts": 0.0, "group_size_tags": [2], "gen_meta": {}})
            cohort.append(req)
        group = cohort_harness.run_group(cohort, 2, eta=0.15,
                                         decode_max_new_tokens=args.max_new_tokens,
                                         require_caches=True, decode_micro_batch=1)
        cohort_harness.release_group(group)
        print(f"[label smoke] reference merge {pair['pair_id']} complete", flush=True)

    independent = {}
    for rec in _read_jsonl(independent_path):
        independent[(rec["sample_id"], rec["config"])] = rec
    for rec in _read_jsonl(independent_cohort_path):
        if rec.get("phase") == "decode":
            independent[(rec["sample_id"], "uniform_svd")] = rec
    reference_by_pair_request = {}
    for rec in _read_jsonl(reference_path):
        if rec.get("phase") == "decode":
            pair_id = rec.get("cohort_id", "").removeprefix("reference_")
            reference_by_pair_request[(pair_id, rec["sample_id"])] = rec

    labels = []
    if protocol_hash:
        label_status = ("test_measured_frozen_protocol" if args.split == "test" else
                        ("development_measured_frozen_protocol" if args.all_pairs
                         else "smoke_measured_frozen_protocol"))
    else:
        label_status = "development_measured_provisional" if args.all_pairs else "smoke_measured_provisional"
    for pair in selected:
        pair_id = pair["pair_id"]
        member_id = predictions[pair_id]["member_request_id"]
        full = independent[(member_id, "full")]
        svd = independent[(member_id, "uniform_svd")]
        merged = reference_by_pair_request[(pair_id, member_id)]
        full_text = _canonical_text(tokenizer, full["output_ids"])
        svd_text = _canonical_text(tokenizer, svd["output_ids"])
        merge_text = _canonical_text(tokenizer, merged["output_ids"])
        quality_svd = token_f1(svd_text, full_text)
        quality_merge = token_f1(merge_text, full_text)
        merge_loss = quality_svd - quality_merge
        labels.append({
            "pair_id": pair_id, "pair_type": pair["pair_type"], "split": pair["split"],
            "master_request_id": predictions[pair_id]["master_request_id"],
            "member_request_id": member_id,
            "safe": bool(merge_loss <= args.quality_budget
                         and 1.0 - quality_merge <= args.total_quality_budget),
            "status": label_status, "quality_fullkv": 1.0,
            "quality_svd_only": quality_svd, "quality_reference_merge": quality_merge,
            "merge_induced_loss": merge_loss, "total_loss_vs_fullkv": 1.0 - quality_merge,
            "merge_svd_token_f1": token_f1(merge_text, svd_text),
            "quality_budget": args.quality_budget,
            "total_quality_budget": args.total_quality_budget,
            "quality_metric": "token_f1_vs_fullkv_after_uniform_special_token_truncation",
            "policy_would_reject": pair["system_isolation_required"] or pair["tenant_isolation_required"],
            "output_fullkv": full_text, "output_svd_only": svd_text,
            "output_reference_merge": merge_text, "error": None,
        })
    for pair in invalid_pairs:
        labels.append({"pair_id": pair["pair_id"], "pair_type": pair["pair_type"],
                       "split": pair["split"], "master_request_id": None,
                       "member_request_id": None, "safe": None,
                       "status": "invalid_identical_after_truncation",
                       "quality_fullkv": None, "quality_svd_only": None,
                       "quality_reference_merge": None, "merge_induced_loss": None,
                       "total_loss_vs_fullkv": None, "quality_budget": args.quality_budget,
                       "total_quality_budget": args.total_quality_budget,
                       "error": "identical non-H9 inputs; excluded from safe/unsafe denominators"})
    label_path = out / "labels.jsonl"
    with label_path.open("w", encoding="utf-8") as f:
        for label in labels:
            f.write(json.dumps(label, ensure_ascii=False) + "\n")
    counts = Counter((x["pair_type"], x["safe"]) for x in labels)
    summary = {
        "status": ("test_labels_frozen_protocol" if args.split == "test" else
                   ("development_labels_provisional_not_for_formal_test" if args.all_pairs
                    else "smoke_labels_provisional_not_for_formal_test")),
        "split": args.split,
        "n_pairs": len(labels),
        "n_labeled": sum(x["safe"] is not None for x in labels),
        "n_safe": sum(x["safe"] is True for x in labels),
        "n_unsafe": sum(x["safe"] is False for x in labels),
        "n_invalid": sum(x["safe"] is None for x in labels),
        "counts_by_type": {kind: {"safe": counts[(kind, True)], "unsafe": counts[(kind, False)],
                                  "invalid": counts[(kind, None)]}
                           for kind in sorted({x["pair_type"] for x in labels})},
        "quality_budget": args.quality_budget,
        "total_quality_budget": args.total_quality_budget,
        "safety_rule": "merge_induced_loss <= quality_budget AND total_loss_vs_fullkv <= total_quality_budget",
        "quality_budget_status": protocol_status,
        "label_protocol_sha256": protocol_hash,
        "reference_merge_config": {"tau": 0.0, "tau_e": -1.0, "eta": 0.15,
                                   "basis_transition": True, "decode_micro_batch": 1,
                                   "include_prefill_token": True},
        "independent_svd_protocol": "same Cohort prefill-SVD + native full-KV decode as reference merge",
        "fullkv_protocol": "Harness native FullKV with prefill token included",
        "max_new_tokens": args.max_new_tokens,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
