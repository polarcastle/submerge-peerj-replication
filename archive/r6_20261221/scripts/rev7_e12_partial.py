#!/usr/bin/env python
"""rev7 E12：冻结证据上的部分层合并消融与断点续跑。"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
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
from submerge.eval.harness import load_model
from submerge.merge.partial_plan import MEASURED_ARMS, build_arm_masks, mask_summary

STOP_TOKEN_MIN_ID = 248044


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _decode_ids(tokenizer, ids) -> str:
    kept = []
    for token in ids:
        if int(token) >= STOP_TOKEN_MIN_ID:
            break
        kept.append(int(token))
    return tokenizer.decode(kept, skip_special_tokens=True).strip()


def _select_pairs(pairs: list[dict], predictions: dict[str, dict], split: str,
                  pairs_per_type: int | None, all_pairs: bool,
                  pair_ids: set[str] | None) -> list[dict]:
    eligible = []
    for pair in pairs:
        rec = predictions.get(pair["pair_id"])
        if pair["split"] != split or pair["pair_type"] == "H9" or rec is None:
            continue
        if pair_ids is not None and pair["pair_id"] not in pair_ids:
            continue
        eligible.append(pair)
    if pair_ids is not None:
        missing = pair_ids - {p["pair_id"] for p in eligible}
        if missing:
            raise ValueError(f"requested pairs lack valid features: {sorted(missing)}")
        return eligible
    if all_pairs:
        return eligible
    if pairs_per_type is None:
        raise ValueError("set --pairs_per_type, --pair_ids or --all_pairs")
    counts = Counter()
    selected = []
    for pair in eligible:
        if counts[pair["pair_type"]] < pairs_per_type:
            selected.append(pair)
            counts[pair["pair_type"]] += 1
    return selected


def _mask_statistics(plans: list[dict], arms: list[str]) -> dict:
    output = {}
    for arm in arms:
        fractions = [mask_summary({int(layer): keep for layer, keep in row["masks"][arm].items()})
                     ["merge_fraction"] for row in plans]
        output[arm] = {
            "n_pairs": len(plans),
            "any_merge_pairs": sum(x > 0 for x in fractions),
            "full_merge_pairs": sum(x == 1 for x in fractions),
            "all_reject_pairs": sum(x == 0 for x in fractions),
            "mean_layer_merge_fraction": sum(fractions) / len(fractions) if fractions else None,
        }
    return output


def _result_summary(rows: list[dict], arms: list[str]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    output = {}
    for arm in arms:
        values = grouped[arm]
        output[arm] = {
            "n": len(values),
            "mean_layer_merge_fraction": (sum(r["member_merge_fraction"] for r in values) / len(values)
                                           if values else None),
            "mean_member_stored_bytes": (sum(r["member_stored_bytes"] for r in values) / len(values)
                                          if values else None),
            "mean_quality_vs_fullkv": (sum(r["quality_vs_fullkv"] for r in values) / len(values)
                                        if values else None),
            "mean_merge_induced_loss": (sum(r["merge_induced_loss"] for r in values) / len(values)
                                         if values else None),
            "mean_reconstruct_ms": (sum(r["reconstruct_overhead_ms"] for r in values) / len(values)
                                     if values else None),
            "n_safe": sum(r["safe"] for r in values),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="results_rev7/hardmerge")
    parser.add_argument("--split", default="development",
                        choices=["development", "calibration", "test"])
    parser.add_argument("--features", default=None)
    parser.add_argument("--labels", default=None)
    parser.add_argument("--frozen_thresholds",
                        default="results_rev7/e11_calibration/evaluation_on_development/frozen_thresholds.json")
    parser.add_argument("--out_dir", default="results_rev7/e12_partial_development_smoke")
    parser.add_argument("--pairs_per_type", type=int, default=1)
    parser.add_argument("--all_pairs", action="store_true")
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--arms", default=",".join(MEASURED_ARMS))
    parser.add_argument("--oracle_masks", default=None)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--eta", type=float, default=0.15)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("E12 test requires --allow_test and frozen thresholds")
    if args.max_new_tokens != 16 and not args.plan_only:
        raise SystemExit("cached E11 references support exactly --max_new_tokens 16")
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    if not arms or len(set(arms)) != len(arms):
        raise SystemExit("--arms must be a nonempty unique comma-separated list")
    features = Path(args.features or f"results_rev7/e11_{args.split}")
    labels = Path(args.labels or ("results_rev7/e11_development_labels_aligned"
                                  if args.split == "development"
                                  else f"results_rev7/e11_{args.split}_labels"))
    frozen_path = Path(args.frozen_thresholds)
    frozen_bytes = frozen_path.read_bytes()
    configs = json.loads(frozen_bytes)["configs"]
    predictions = {r["pair_id"]: r for r in _read_jsonl(features / "predictions.jsonl")
                   if r.get("status") == "features_ok"}
    requests, pairs = load_hardmerge(args.dataset)
    pair_ids = set(args.pair_ids.split(",")) if args.pair_ids else None
    selected = _select_pairs(pairs, predictions, args.split,
                             None if args.all_pairs else args.pairs_per_type,
                             args.all_pairs, pair_ids)
    if not selected:
        raise SystemExit("no valid E12 pairs selected")
    oracle_rows = {r["pair_id"]: {int(layer): bool(keep) for layer, keep in r["layer_mask"].items()}
                   for r in _read_jsonl(Path(args.oracle_masks))} if args.oracle_masks else {}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plans = []
    for pair in selected:
        rec = predictions[pair["pair_id"]]
        masks = build_arm_masks(rec, configs, arms=arms,
                                oracle_mask=oracle_rows.get(pair["pair_id"]))
        plans.append({
            "pair_id": pair["pair_id"], "pair_type": pair["pair_type"], "split": args.split,
            "source_group_ids": rec["source_group_ids"],
            "master_request_id": rec["master_request_id"],
            "member_request_id": rec["member_request_id"],
            "masks": {arm: {str(layer): keep for layer, keep in mask.items()}
                      for arm, mask in masks.items()},
            "e11_pair_evaluation_ms": rec["latency_by_stage"]["pair_evaluation_ms"],
        })
    plan_payload = {"split": args.split, "pair_ids": [p["pair_id"] for p in selected],
                    "arms": arms, "frozen_thresholds_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
                    "features": str(features), "labels": str(labels),
                    "plans_sha256": hashlib.sha256(json.dumps(
                        plans, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                    "max_tokens": args.max_tokens, "max_new_tokens": args.max_new_tokens,
                    "eta": args.eta}
    plan_id = hashlib.sha256(json.dumps(plan_payload, sort_keys=True).encode()).hexdigest()
    manifest_path = out / "plan_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("plan_id") != plan_id:
            raise SystemExit("plan configuration differs; use a new out_dir instead of mixing results")
    else:
        manifest_path.write_text(json.dumps({"plan_id": plan_id, **plan_payload}, indent=2) + "\n")
    with (out / "plans.jsonl").open("w", encoding="utf-8") as f:
        for row in plans:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "status": "e12_plans_ready_oracle_pending" if "oracle_partial" not in arms
                  else "e12_plans_ready_six_arm",
        "split": args.split, "n_pairs": len(plans), "arms": arms,
        "smoke_not_formal": not args.all_pairs,
        "oracle_policy": "oracle_partial requires measured per-layer masks; never inferred from pair labels",
        "mask_statistics": _mask_statistics(plans, arms),
        "plan_id": plan_id,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return

    label_summary = json.loads((labels / "summary.json").read_text())
    if "same Cohort" not in label_summary.get("independent_svd_protocol", ""):
        raise SystemExit("E12 requires aligned Cohort reference labels")
    full = {r["sample_id"]: r for r in _read_jsonl(labels / "independent_outputs.jsonl")
            if r.get("config") == "full"}
    svd = {r["sample_id"]: r for r in _read_jsonl(labels / "independent_svd_cohort.jsonl")
           if r.get("phase") == "decode"}
    missing = [p["member_request_id"] for p in plans
               if p["member_request_id"] not in full or p["member_request_id"] not in svd]
    if missing:
        raise SystemExit(f"missing aligned member references: {sorted(set(missing))}")
    results_path = out / "results.jsonl"
    done = {(r["pair_id"], r["arm"]) for r in _read_jsonl(results_path)
            if r.get("status") == "e12_measured_frozen_plan"}
    pending = [(p, arm) for p in plans for arm in arms if (p["pair_id"], arm) not in done]
    if not pending:
        print("all selected E12 pair/arm results already complete", flush=True)
        return

    model, tokenizer = load_model(MODEL_PATH)
    harnesses = {}
    for arm in arms:
        harnesses[arm] = CohortHarness(
            model, tokenizer,
            merger={"tau": 0.0, "tau_e": -1.0, "eta": args.eta, "eps": 0.9, "eps_c": 0.9},
            merge_config_path=None, embed_fn=lambda _: np.array([1.0], dtype=np.float32),
            out_jsonl=str(out / f"{arm}.jsonl"), experiment=f"rev7_e12_{arm}",
            use_chat_template=True, max_input_tokens=args.max_tokens, forced=True,
            include_prefill_token=True)
    for plan, arm in pending:
        pair_id = plan["pair_id"]
        master_id, member_id = plan["master_request_id"], plan["member_request_id"]
        mask = {int(layer): keep for layer, keep in plan["masks"][arm].items()}

        def layer_mask_fn(member, master, expected_mask=mask,
                          expected_master=master_id, expected_member=member_id):
            actual_master = master.request["request_id"]
            actual_member = member.request["request_id"]
            if actual_master != expected_master or actual_member != expected_member:
                raise RuntimeError(f"master mismatch for {pair_id}: "
                                   f"{actual_master}/{actual_member} != {expected_master}/{expected_member}")
            return expected_mask

        harness = harnesses[arm]
        harness.layer_mask_fn = layer_mask_fn
        cohort = []
        for member_idx, request_id in enumerate((master_id, member_id)):
            req = dict(requests[request_id])
            req.update({"cohort_id": f"e12_{arm}_{pair_id}", "member_idx": member_idx,
                        "doc_id": req["source_doc_id"], "role": "e12_partial",
                        "arrival_ts": 0.0, "group_size_tags": [2], "gen_meta": {}})
            cohort.append(req)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        group = harness.run_group(cohort, 2, eta=args.eta, require_caches=True,
                                  decode_micro_batch=1, master_request_id=master_id)
        try:
            decoded = harness.decode_group(group, args.max_new_tokens, micro_batch=1)
            member_pos = next(i for i, st in enumerate(group.members) if st.member_idx == 1)
            member_state = group.members[member_pos]
            member_result = decoded[member_pos]
            merge_text = _decode_ids(tokenizer, member_result["output_ids"])
            full_text = _decode_ids(tokenizer, full[member_id]["output_ids"])
            svd_text = _decode_ids(tokenizer, svd[member_id]["output_ids"])
            quality_svd = token_f1(svd_text, full_text)
            quality_merge = token_f1(merge_text, full_text)
            layer_bytes = member_state.layer_bytes
            independent_bytes = (sum(x["independent_bytes"] for x in layer_bytes.values())
                                 if layer_bytes is not None else int(member_state.cache.num_bytes()))
            gold = requests[member_id].get("gold_answers") or []
            result = {
                "status": "e12_measured_frozen_plan", "plan_id": plan_id,
                "pair_id": pair_id, "pair_type": plan["pair_type"], "split": args.split,
                "arm": arm, "master_request_id": master_id, "member_request_id": member_id,
                "master_selection": "frozen_e11_plan",
                "layer_mask": {str(layer): keep for layer, keep in mask.items()},
                "member_merge_fraction": sum(mask.values()) / len(mask),
                "member_independent_bytes": independent_bytes,
                "member_stored_bytes": member_state.req_bytes,
                "group_total_bytes": group.group_total_bytes,
                "group_kv_equiv_bytes_per_token": group.kv_equiv_bytes_per_token(),
                "quality_svd_only": quality_svd, "quality_vs_fullkv": quality_merge,
                "merge_induced_loss": quality_svd - quality_merge,
                "total_loss_vs_fullkv": 1.0 - quality_merge,
                "safe": bool(quality_svd - quality_merge <= label_summary["quality_budget"]
                             and 1.0 - quality_merge <= label_summary["total_quality_budget"]),
                "gold_token_f1": max((token_f1(merge_text, answer) for answer in gold), default=None),
                "e11_certification_ms": plan["e11_pair_evaluation_ms"],
                "layer_mask_fn_ms": member_state.decision_overhead.get("layer_mask_fn_ms"),
                "prefill_ms": sum(st.decision_overhead.get("prefill_ms") or 0.0
                                  for st in group.members),
                "merge_ms": getattr(member_state, "_merge_ms", None),
                "reconstruct_overhead_ms": member_result["reconstruct_overhead_ms"],
                "tpot_ms": member_result["tpot_ms"],
                "peak_memory_mib": (torch.cuda.max_memory_allocated() / 2**20
                                     if torch.cuda.is_available() else None),
                "output_reference_fullkv": full_text, "output_svd_only": svd_text,
                "output_merge": merge_text,
            }
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"[E12] {pair_id} {arm} layers={sum(mask.values())}/{len(mask)} "
                  f"quality={quality_merge:.4f} bytes={member_state.req_bytes}", flush=True)
        finally:
            harness.release_group(group)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    rows = _read_jsonl(results_path)
    summary.update({"status": "e12_results_complete" if len(done) + len(pending) == len(plans) * len(arms)
                              else "e12_results_incomplete",
                    "result_statistics": _result_summary(rows, arms)})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
