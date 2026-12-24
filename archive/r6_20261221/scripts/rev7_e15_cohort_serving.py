#!/usr/bin/env python
"""rev7 E15：FullKV 与 SVD-only 的真实 PyTorch 微批并发原型。"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from submerge.constants import MODEL_PATH
from submerge.eval.cohort_harness import (CohortHarness, FullKVCohortHarness, _json_safe,
                                          make_uniform_cache_factory)
from submerge.eval.hardmerge_runner import load_hardmerge
from submerge.eval.harness import load_model


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True,
                        choices=["fullkv", "svd_only", "rev6_static", "dual_partial"])
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--rank_table", default=None,
                        help="uniform rank table JSON; defaults to the frozen supplement table")
    parser.add_argument("--dataset", default="results_rev7/hardmerge")
    parser.add_argument("--e12_plans", default="results_rev7/e12_partial_development/plans.jsonl")
    parser.add_argument("--split", default="development", choices=["development", "calibration", "test"])
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--n_cohorts", type=int, default=1)
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--group_size", type=int, default=2)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--decode_tokens", type=int, default=16)
    parser.add_argument("--micro_batch", type=int, default=2)
    parser.add_argument("--kv_budget_gib", type=float, default=6.5)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("E15 test requires --allow_test")
    if args.group_size < 2:
        raise SystemExit("E15 cohort smoke requires --group_size >= 2")
    if args.arm == "dual_partial" and args.group_size != 2:
        raise SystemExit("frozen E12 pair masks currently require --group_size 2")
    if min(args.n_cohorts, args.group_size, args.max_tokens, args.decode_tokens,
           args.micro_batch) <= 0 or args.kv_budget_gib <= 0:
        raise SystemExit("workload sizes and budget must be positive")
    requests, pairs = load_hardmerge(args.dataset)
    rank_table_path = args.rank_table or (
        "results/env/supplement/rank_table_uniform.json" if args.arm != "fullkv" else None)
    rank_table_sha256 = None
    if rank_table_path is not None:
        table_path = Path(rank_table_path)
        if not table_path.is_file():
            raise SystemExit(f"uniform rank table not found: {table_path}; "
                             "pass --rank_table with a verified local copy")
        rank_table_sha256 = hashlib.sha256(table_path.read_bytes()).hexdigest()
    eligible = [p for p in pairs if p["split"] == args.split and p["pair_type"] == "H1"
                and not p["tenant_isolation_required"] and not p["system_isolation_required"]]
    if args.pair_ids:
        wanted = set(args.pair_ids.split(","))
        if len(wanted) != args.n_cohorts:
            raise SystemExit("--pair_ids count must equal --n_cohorts")
        eligible = [p for p in eligible if p["pair_id"] in wanted]
        if len(eligible) != len(wanted):
            raise SystemExit("requested E15 pairs are not eligible same-tenant H1 pairs")
    if len(eligible) < args.n_cohorts:
        raise SystemExit("not enough same-tenant H1 pairs for E15")
    predictions = {}
    if args.arm in ("rev6_static", "dual_partial"):
        predictions = {r["pair_id"]: r for r in _read_jsonl(
            ROOT / f"results_rev7/e11_{args.split}/predictions.jsonl")
                       if r.get("status") == "features_ok"}
    dual_masks = {}
    if args.arm == "dual_partial":
        selected_ids = {p["pair_id"] for p in eligible[:args.n_cohorts]}
        for row in _read_jsonl(Path(args.e12_plans)):
            if row["pair_id"] not in selected_ids:
                continue
            rec = predictions[row["pair_id"]]
            dual_masks[(rec["master_request_id"], rec["member_request_id"])] = {
                int(layer): bool(keep) for layer, keep in row["masks"]["dual_partial"].items()}
        if len(dual_masks) != len(selected_ids):
            raise SystemExit("selected E15 pairs lack frozen E12 masks")
    cohorts = []
    for i, pair in enumerate(eligible[:args.n_cohorts]):
        request_ids = [pair["request_id_a"], pair["request_id_b"]]
        if args.group_size > 2:
            for other in eligible:
                if other["pair_id"] == pair["pair_id"]:
                    continue
                for request_id in (other["request_id_a"], other["request_id_b"]):
                    if request_id not in request_ids and requests[request_id]["source_group_id"] \
                            == requests[request_ids[0]]["source_group_id"]:
                        request_ids.append(request_id)
                    if len(request_ids) == args.group_size:
                        break
                if len(request_ids) == args.group_size:
                    break
        if len(request_ids) < args.group_size:
            raise SystemExit(f"cannot build group of {args.group_size} from source-isolated requests")
        cohort = []
        for member_idx, request_id in enumerate(request_ids):
            req = dict(requests[request_id])
            req.update({"cohort_id": f"e15_{args.arm}_{i:04d}", "member_idx": member_idx,
                        "doc_id": req["source_doc_id"], "role": "e15_prototype",
                        "arrival_ts": 0.0, "group_size_tags": [args.group_size], "gen_meta": {}})
            cohort.append(req)
        cohorts.append(cohort)
    master_request_ids = {}
    if args.arm in ("rev6_static", "dual_partial"):
        for pair, cohort in zip(eligible[:args.n_cohorts], cohorts):
            master_request_ids[cohort[0]["cohort_id"]] = predictions[pair["pair_id"]]["master_request_id"]
    manifest = {
        "arm": args.arm, "model": args.model, "dataset": args.dataset, "split": args.split,
        "cohort_request_ids": [[r["request_id"] for r in cohort] for cohort in cohorts],
        "group_size": args.group_size, "max_tokens": args.max_tokens,
        "master_request_ids": master_request_ids,
        "e12_plans": args.e12_plans if args.arm == "dual_partial" else None,
        "decode_tokens": args.decode_tokens, "micro_batch": args.micro_batch,
        "kv_budget_gib": args.kv_budget_gib,
    }
    if args.arm != "fullkv":
        manifest.update({"rank_table": rank_table_path, "rank_table_sha256": rank_table_sha256})
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("run_sha256") != manifest_hash:
            raise SystemExit("E15 configuration differs; use a new out_dir")
    else:
        manifest_path.write_text(json.dumps({"run_sha256": manifest_hash, **manifest}, indent=2) + "\n")
    summary_path = out / "summary.json"
    if summary_path.exists():
        print(summary_path.read_text(), flush=True)
        return
    model, tokenizer = load_model(args.model)
    common = dict(merge_config_path=None, out_jsonl=str(out / "records.jsonl"),
                  experiment=f"rev7_e15_{args.arm}", use_chat_template=True,
                  max_input_tokens=args.max_tokens, include_prefill_token=True)
    if args.arm != "fullkv":
        text_config = getattr(model.config, "text_config", model.config)
        common["cache_factory"] = make_uniform_cache_factory(
            text_config, rank_table_path=rank_table_path)
    if args.arm == "fullkv":
        harness = FullKVCohortHarness(model, tokenizer, **common)
    elif args.arm == "svd_only":
        harness = CohortHarness(
            model, tokenizer,
            merger={"tau": float("inf"), "tau_e": float("inf"), "eta": 0.15,
                    "eps": 0.9, "eps_c": 0.9},
            embed_fn=lambda _: np.zeros(1, dtype=np.float32), **common)
    elif args.arm == "rev6_static":
        harness = CohortHarness(
            model, tokenizer,
            merger={"tau": 0.997, "tau_e": 0.8, "eta": 0.15, "eps": 0.9, "eps_c": 0.9},
            **common)
    else:
        def dual_layer_mask(member, master):
            key = (master.request["request_id"], member.request["request_id"])
            if key not in dual_masks:
                raise RuntimeError(f"E15 pair is absent from frozen E12 plan: {key}")
            return dual_masks[key]

        harness = CohortHarness(
            model, tokenizer,
            merger={"tau": 0.0, "tau_e": -1.0, "eta": 0.15, "eps": 0.9, "eps_c": 0.9},
            embed_fn=lambda _: np.ones(1, dtype=np.float32),
            layer_mask_fn=dual_layer_mask, **common)
    started = time.perf_counter()
    result = harness.concurrency_probe(cohorts, args.group_size, seq_len=args.max_tokens,
                                       decode_tokens=args.decode_tokens,
                                       kv_budget_gib=args.kv_budget_gib,
                                       micro_batch=args.micro_batch,
                                       master_request_ids=master_request_ids or None)
    wall_ms = (time.perf_counter() - started) * 1000
    records = _read_jsonl(out / "records.jsonl")
    decode = [r for r in records if r.get("phase") == "decode"]
    if result["decode_skipped"] or len(decode) != result["resident_sequences"]:
        raise RuntimeError(f"incomplete prototype decode records: {len(decode)}/"
                           f"{result['resident_sequences']}, skipped={result['decode_skipped']}")
    summary = {
        "status": "prototype_concurrency_complete",
        "production_serving_claim_allowed": False,
        "arm": args.arm, "model": args.model, "rank_table_sha256": rank_table_sha256,
        "run_sha256": manifest_hash,
        "decision_protocol": {
            "fullkv": "independent native DynamicCache",
            "svd_only": "independent SVD, no merge",
            "rev6_static": "original tau=0.997, tau_e=0.8 with measured BGE embedding",
            "dual_partial": "frozen E12 layer masks; E11 certification cost is not repeated in wall_ms",
        }[args.arm],
        "wall_ms": wall_ms,
        "throughput_completed_sequences_per_s": result["resident_sequences"] / (wall_ms / 1000),
        "n_decode_records": len(decode),
        "gdn_state_bytes_max": max((r["gdn_state_bytes"] for r in decode
                                      if r.get("gdn_state_bytes") is not None), default=None),
        "physical_state_bytes_max": max((r["physical_state_bytes"] for r in decode
                                          if r.get("physical_state_bytes") is not None), default=None),
        "cache_assembly_ms_mean": (sum(r["reconstruct_overhead_ms"] for r in decode) / len(decode)
                                   if decode else None),
        "result": result,
        "notes": [
            "PyTorch prototype with real micro-batch decode, not a production serving engine",
            "tpot_ms is batch-step latency; tpot_per_seq_ms is only the existing micro-batch normalization",
            "reconstruct_overhead_ms includes cache assembly/stacking for both arms",
            "logical bytes cover full-attention KV only; FullKV GDN/physical state bytes are reported separately",
            "rev6_static measures BGE decisions; dual_partial replays frozen plans and excludes E11 certification from wall_ms",
            "wall_ms includes the existing two-pass admission/prefill and decode protocol",
            "quality is evaluated separately by rev7_e15_matrix.py; SLO goodput remains unevaluated",
        ],
    }
    (out / "summary.json").write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
