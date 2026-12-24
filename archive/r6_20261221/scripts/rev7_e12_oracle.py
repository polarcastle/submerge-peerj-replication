#!/usr/bin/env python
"""rev7 E12：逐层单层干预 oracle，不从 pair 级标签推断。"""
import argparse
import hashlib
import json
import os
import sys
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
from submerge.merge.partial_plan import oracle_mask_from_interventions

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


def _write_masks(path: Path, plans: list[dict], rows: list[dict], layers: list[int],
                 quality_budget: float, total_quality_budget: float) -> dict[str, dict[int, bool]]:
    by_pair = {}
    for row in rows:
        by_pair.setdefault(row["pair_id"], []).append(row)
    masks = {}
    output = []
    for plan in plans:
        pair_id = plan["pair_id"]
        pair_rows = by_pair.get(pair_id, [])
        if {int(row["layer"]) for row in pair_rows} != set(layers):
            continue
        mask = oracle_mask_from_interventions(pair_rows, layers,
                                              quality_budget, total_quality_budget)
        masks[pair_id] = mask
        output.append({"pair_id": pair_id,
                       "layer_mask": {str(layer): keep for layer, keep in mask.items()},
                       "n_safe_layers": sum(mask.values()),
                       "status": "measured_single_layer_oracle"})
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return masks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans_dir", default="results_rev7/e12_partial_development_plans")
    parser.add_argument("--dataset", default="results_rev7/hardmerge")
    parser.add_argument("--out_dir", default="results_rev7/e12_oracle_development_smoke")
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--allow_test", action="store_true")
    args = parser.parse_args()
    plans_dir = Path(args.plans_dir)
    source_manifest = json.loads((plans_dir / "plan_manifest.json").read_text())
    split = source_manifest["split"]
    if split == "test" and not args.allow_test:
        raise SystemExit("E12 oracle test requires --allow_test")
    if source_manifest["max_new_tokens"] != 16:
        raise SystemExit("oracle requires the frozen 16-token reference protocol")
    plans = _read_jsonl(plans_dir / "plans.jsonl")
    if args.pair_ids:
        wanted = set(args.pair_ids.split(","))
        plans = [p for p in plans if p["pair_id"] in wanted]
        missing = wanted - {p["pair_id"] for p in plans}
        if missing:
            raise SystemExit(f"pairs missing from source plan: {sorted(missing)}")
    if not plans:
        raise SystemExit("no pairs selected for oracle")
    layers = sorted(int(layer) for layer in plans[0]["masks"]["dual_partial"])
    if any(sorted(int(layer) for layer in p["masks"]["dual_partial"]) != layers for p in plans):
        raise SystemExit("all oracle plans must have the same full-attention layers")
    features = Path(source_manifest["features"])
    labels = Path(source_manifest["labels"])
    label_summary = json.loads((labels / "summary.json").read_text())
    if "same Cohort" not in label_summary.get("independent_svd_protocol", ""):
        raise SystemExit("oracle requires aligned Cohort references")
    quality_budget = float(label_summary["quality_budget"])
    total_quality_budget = float(label_summary["total_quality_budget"])
    protocol = {
        "source_plan_id": source_manifest["plan_id"],
        "pair_ids": [p["pair_id"] for p in plans], "layers": layers,
        "quality_budget": quality_budget, "total_quality_budget": total_quality_budget,
        "eta": source_manifest["eta"], "max_tokens": source_manifest["max_tokens"],
        "max_new_tokens": 16,
        "rule": "single-layer merge only; merge_induced_loss <= quality_budget AND total_loss <= total_quality_budget",
        "oracle_semantics": "single-layer intervention oracle, not a global layer-combination optimum",
    }
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "oracle_protocol.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("protocol_sha256") != protocol_hash:
            raise SystemExit("oracle protocol differs; use a new out_dir")
    else:
        manifest_path.write_text(json.dumps(
            {"protocol_sha256": protocol_hash, **protocol}, ensure_ascii=False, indent=2) + "\n")

    requests, _ = load_hardmerge(args.dataset)
    predictions = {r["pair_id"]: r for r in _read_jsonl(features / "predictions.jsonl")
                   if r.get("status") == "features_ok"}
    full = {r["sample_id"]: r for r in _read_jsonl(labels / "independent_outputs.jsonl")
            if r.get("config") == "full"}
    svd = {r["sample_id"]: r for r in _read_jsonl(labels / "independent_svd_cohort.jsonl")
           if r.get("phase") == "decode"}
    interventions_path = out / "oracle_interventions.jsonl"
    masks_path = out / "oracle_masks.jsonl"
    rows = _read_jsonl(interventions_path)
    done = {(r["pair_id"], int(r["layer"])) for r in rows
            if r.get("status") in ("e12_single_layer_intervention", "policy_rejected")}

    for plan in plans:
        pair_id = plan["pair_id"]
        if predictions[pair_id].get("decision") != "reject_isolation_policy":
            continue
        for layer in layers:
            if (pair_id, layer) in done:
                continue
            row = {"status": "policy_rejected", "pair_id": pair_id, "layer": layer,
                   "master_request_id": plan["master_request_id"],
                   "member_request_id": plan["member_request_id"], "safe_layer": False}
            with interventions_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            done.add((pair_id, layer))
    masks = _write_masks(masks_path, plans, rows, layers, quality_budget, total_quality_budget)
    pending = [(p, layer) for p in plans for layer in layers
               if (p["pair_id"], layer) not in done]

    def write_summary(status: str) -> None:
        summary = {
            "status": status, "split": split, "protocol_sha256": protocol_hash,
            "n_pairs": len(plans), "n_complete_pairs": len(masks),
            "n_interventions": len(done), "n_required_interventions": len(plans) * len(layers),
            "n_safe_layers": sum(sum(mask.values()) for mask in masks.values()),
            "n_pairs_with_any_oracle_layer": sum(any(mask.values()) for mask in masks.values()),
            "n_policy_rejected_pairs": sum(predictions[p["pair_id"]].get("decision")
                                           == "reject_isolation_policy" for p in plans),
            "quality_budget": quality_budget, "total_quality_budget": total_quality_budget,
            "oracle_semantics": protocol["oracle_semantics"],
            "source_plan_id": source_manifest["plan_id"],
        }
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if not pending:
        write_summary("e12_oracle_complete")
        return
    write_summary("e12_oracle_in_progress")
    model, tokenizer = load_model(MODEL_PATH)
    harness = CohortHarness(
        model, tokenizer,
        merger={"tau": 0.0, "tau_e": -1.0, "eta": source_manifest["eta"], "eps": 0.9, "eps_c": 0.9},
        merge_config_path=None, embed_fn=lambda _: np.array([1.0], dtype=np.float32),
        out_jsonl=str(out / "oracle_cohort.jsonl"), experiment="rev7_e12_single_layer_oracle",
        use_chat_template=True, max_input_tokens=source_manifest["max_tokens"], forced=True,
        include_prefill_token=True)
    for plan, layer in pending:
        pair_id = plan["pair_id"]
        master_id, member_id = plan["master_request_id"], plan["member_request_id"]
        if member_id not in full or member_id not in svd:
            raise SystemExit(f"missing aligned reference for {member_id}")
        mask = {candidate: candidate == layer for candidate in layers}

        def layer_mask_fn(member, master, expected_mask=mask,
                          expected_master=master_id, expected_member=member_id):
            if master.request["request_id"] != expected_master \
                    or member.request["request_id"] != expected_member:
                raise RuntimeError(f"frozen master mismatch for {pair_id}")
            return expected_mask

        harness.layer_mask_fn = layer_mask_fn
        cohort = []
        for member_idx, request_id in enumerate((master_id, member_id)):
            req = dict(requests[request_id])
            req.update({"cohort_id": f"e12_oracle_{pair_id}_l{layer}", "member_idx": member_idx,
                        "doc_id": req["source_doc_id"], "role": "e12_single_layer_oracle",
                        "arrival_ts": 0.0, "group_size_tags": [2], "gen_meta": {}})
            cohort.append(req)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        group = harness.run_group(cohort, 2, eta=source_manifest["eta"], require_caches=True,
                                  decode_micro_batch=1, master_request_id=master_id)
        try:
            decoded = harness.decode_group(group, 16, micro_batch=1)
            member_pos = next(i for i, st in enumerate(group.members) if st.member_idx == 1)
            member_state = group.members[member_pos]
            member_result = decoded[member_pos]
            merge_text = _decode_ids(tokenizer, member_result["output_ids"])
            full_text = _decode_ids(tokenizer, full[member_id]["output_ids"])
            svd_text = _decode_ids(tokenizer, svd[member_id]["output_ids"])
            quality_svd = token_f1(svd_text, full_text)
            quality_merge = token_f1(merge_text, full_text)
            safe_layer = bool(quality_svd - quality_merge <= quality_budget
                              and 1.0 - quality_merge <= total_quality_budget)
            layer_bytes = member_state.layer_bytes
            row = {
                "status": "e12_single_layer_intervention", "protocol_sha256": protocol_hash,
                "pair_id": pair_id, "pair_type": plan["pair_type"], "split": split,
                "layer": layer, "master_request_id": master_id, "member_request_id": member_id,
                "quality_svd_only": quality_svd, "quality_vs_fullkv": quality_merge,
                "merge_induced_loss": quality_svd - quality_merge,
                "total_loss_vs_fullkv": 1.0 - quality_merge, "safe_layer": safe_layer,
                "member_independent_bytes": sum(x["independent_bytes"] for x in layer_bytes.values()),
                "member_stored_bytes": member_state.req_bytes,
                "e11_certification_ms": plan["e11_pair_evaluation_ms"],
                "layer_mask_fn_ms": member_state.decision_overhead.get("layer_mask_fn_ms"),
                "prefill_ms": sum(st.decision_overhead.get("prefill_ms") or 0.0
                                  for st in group.members),
                "merge_ms": getattr(member_state, "_merge_ms", None),
                "reconstruct_overhead_ms": member_result["reconstruct_overhead_ms"],
                "tpot_ms": member_result["tpot_ms"],
                "peak_memory_mib": (torch.cuda.max_memory_allocated() / 2**20
                                     if torch.cuda.is_available() else None),
                "output_merge": merge_text,
            }
            with interventions_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            done.add((pair_id, layer))
            masks = _write_masks(masks_path, plans, rows, layers,
                                 quality_budget, total_quality_budget)
            write_summary("e12_oracle_in_progress")
            print(f"[E12 oracle] {pair_id} layer={layer} safe={safe_layer} "
                  f"quality={quality_merge:.4f} bytes={member_state.req_bytes}", flush=True)
        finally:
            harness.release_group(group)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    write_summary("e12_oracle_complete" if len(masks) == len(plans) else "e12_oracle_incomplete")


if __name__ == "__main__":
    main()
