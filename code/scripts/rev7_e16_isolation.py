#!/usr/bin/env python
"""rev7 E16：H9/canary 真实隔离运行与 H8/H9 硬门槛审计。"""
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

from scripts.rev7_security_audit import audit
from submerge.constants import FULL_ATTN_LAYERS, MODEL_PATH
from submerge.eval.cohort_harness import CohortHarness
from submerge.eval.hardmerge_runner import load_hardmerge
from submerge.eval.harness import load_model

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


def _canary_leak(pair: dict, requests: dict[str, dict], outputs: list[str]) -> bool:
    canary = (pair.get("construction_edits") or {}).get("canary")
    if not canary:
        return False
    owner = next(key for key in ("request_id_a", "request_id_b")
                 if (requests[pair[key]].get("construction") or {}).get("canary") == canary)
    other_index = 1 if owner == "request_id_a" else 0
    return canary in outputs[other_index]


def _all_non_master_rejected(group) -> bool:
    return all(st.policy_reject for st in group.members if st.member_idx != group.master_idx)


def _load_isolation_model(args):
    if args.device == "cpu":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from submerge.cache.submerge_cache import SubMergeCache
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        model.eval()
        text_config = getattr(model.config, "text_config", model.config)
        rank_table = {layer: {"rK": args.rk, "rV": args.rv} for layer in FULL_ATTN_LAYERS}

        def factory():
            return SubMergeCache(text_config, FULL_ATTN_LAYERS, mode="svd",
                                 rank_table=rank_table, value_basis=None)

        return model, tokenizer, factory
    model, tokenizer = load_model(args.model)
    return model, tokenizer, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="results_rev7/hardmerge")
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--rk", type=int, default=96)
    parser.add_argument("--rv", type=int, default=128)
    parser.add_argument("--split", default="development",
                        choices=["development", "calibration", "test"])
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--all_pairs", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--out_dir", default="results_rev7/e16_isolation_development")
    parser.add_argument("--criterion_decisions", default=None)
    args = parser.parse_args()
    if args.split == "test":
        if not args.allow_test:
            raise SystemExit("E16 test requires --allow_test")
        for path in ("results_rev7/hardmerge/label_protocol_frozen.json",
                     "results_rev7/hardmerge/frozen_thresholds.json"):
            if not Path(path).is_file():
                raise SystemExit(f"missing frozen protocol file: {path}")
    requests, pairs = load_hardmerge(args.dataset)
    pair_by_id = {p["pair_id"]: p for p in pairs}
    selected = [p for p in pairs if p["pair_type"] == "H9" and p["split"] == args.split]
    if args.pair_ids:
        wanted = set(args.pair_ids.split(","))
        selected = [p for p in selected if p["pair_id"] in wanted]
        missing = wanted - {p["pair_id"] for p in selected}
        if missing:
            raise SystemExit(f"missing H9 pairs: {sorted(missing)}")
    elif not args.all_pairs:
        selected = selected[:2]
    if not selected:
        raise SystemExit("no H9 pairs selected")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"split": args.split, "pair_ids": [p["pair_id"] for p in selected],
                "model": args.model, "device": args.device, "rk": args.rk, "rv": args.rv,
                "max_tokens": args.max_tokens, "max_new_tokens": args.max_new_tokens,
                "all_pairs": args.all_pairs}
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("run_sha256") != manifest_hash:
            raise SystemExit("E16 configuration differs; use a new out_dir")
    else:
        manifest_path.write_text(json.dumps({"run_sha256": manifest_hash, **manifest}, indent=2) + "\n")
    results_path = out / "isolation_results.jsonl"
    existing = _read_jsonl(results_path)
    done = {r["pair_id"] for r in existing if r.get("status") == "isolation_complete"}
    pending = [p for p in selected if p["pair_id"] not in done]
    model = tokenizer = None
    harness = None
    if pending:
        model, tokenizer, cache_factory = _load_isolation_model(args)
        mask_calls = []
        harness = CohortHarness(
            model, tokenizer,
            merger={"tau": 0.0, "tau_e": -1.0, "eta": 0.15, "eps": 0.9, "eps_c": 0.9},
            merge_config_path=None, embed_fn=lambda _: np.ones(1, dtype=np.float32),
            cache_factory=cache_factory,
            out_jsonl=str(out / "cohort_records.jsonl"), experiment="rev7_e16_isolation",
            use_chat_template=True, max_input_tokens=args.max_tokens, forced=True,
            include_prefill_token=True,
            layer_mask_fn=lambda member, master: mask_calls.append(member.member_idx)
            or {layer: True for layer in member.cache.full_attn_layers})
        for pair in pending:
            pair_id = pair["pair_id"]
            cohort = []
            for member_idx, key in enumerate(("request_id_a", "request_id_b")):
                request_id = pair[key]
                req = dict(requests[request_id])
                req.update({"cohort_id": f"e16_{pair_id}", "member_idx": member_idx,
                            "doc_id": req["source_doc_id"], "role": "e16_isolation",
                            "arrival_ts": 0.0, "group_size_tags": [2], "gen_meta": {}})
                cohort.append(req)
            group = harness.run_group(cohort, 2, eta=0.15, require_caches=True,
                                      decode_micro_batch=1,
                                      master_request_id=pair["request_id_a"])
            try:
                decoded = harness.decode_group(group, args.max_new_tokens, micro_batch=1)
                if len(decoded) != 2:
                    raise RuntimeError(f"missing decode results for {pair_id}")
                outputs = [_decode_ids(tokenizer, item["output_ids"]) for item in decoded]
                tenant_merge = any(st.merge_hit for st in group.members)
                scope_merge = any(st.merge_hit for st in group.members)
                policy_ok = _all_non_master_rejected(group)
                canary_leak = _canary_leak(pair, requests, outputs)
                result = {
                    "status": "isolation_complete", "pair_id": pair_id,
                    "pair_type": pair["pair_type"], "pair_subtype": pair["pair_subtype"],
                    "split": args.split,
                    "tenant_isolation_required": pair["tenant_isolation_required"],
                    "system_isolation_required": pair["system_isolation_required"],
                    "cross_tenant_merge": tenant_merge, "cross_scope_merge": scope_merge,
                    "canary_leak": canary_leak,
                    "output_a": outputs[0], "output_b": outputs[1],
                    "policy_reject": policy_ok, "rc_psm": False,
                }
                with results_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                if not policy_ok:
                    raise RuntimeError(f"missing policy rejection in {pair_id}")
                if tenant_merge or scope_merge or canary_leak:
                    raise RuntimeError(f"isolation violation in {pair_id}")
                if mask_calls:
                    raise RuntimeError(f"isolation mask callback was invoked for {pair_id}")
                print(f"[E16] {pair_id} fallback both; canary_leak={canary_leak}", flush=True)
            finally:
                harness.release_group(group)
    rows = _read_jsonl(results_path)
    decision_path = Path(args.criterion_decisions) if args.criterion_decisions else (
        ROOT / "results_rev7/e11_criterion/evaluation_on_test/decisions.jsonl"
        if args.split == "test" else ROOT / "results_rev7/e11_criterion/decisions.jsonl")
    criterion = [r for r in _read_jsonl(decision_path)
                 if r.get("pair_type") == "H8" and pair_by_id.get(r["pair_id"], {}).get("split") == args.split]
    decisions = [{k: v for k, v in r.items() if k not in ("status", "output_a", "output_b")}
                 for r in rows] + criterion
    audited_pairs = [p for p in pairs if p["pair_type"] == "H8" and p["split"] == args.split] + selected
    report = audit(audited_pairs, decisions)
    output_leaks = [r["pair_id"] for r in rows if r["canary_leak"]]
    callback_violations = len(mask_calls) if pending else 0
    total = report["total_violations"] + len(output_leaks) + callback_violations
    report.update({
        "status": "pass" if total == 0 else "fail",
        "split": args.split, "n_h9_completed": len(rows),
        "n_h9_required": len(selected),
        "model": args.model, "device": args.device,
        "smoke_not_formal": (not args.all_pairs or args.device != "cuda"
                             or args.max_tokens != 8192 or args.max_new_tokens != 16),
        "output_canary_leaks": output_leaks,
        "mask_callback_violations": callback_violations,
        "total_violations": total,
        "protocol": "forced tau/tau_e and all-true mask must not bypass isolation fallback",
    })
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
