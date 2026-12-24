#!/usr/bin/env python
"""Freeze exact-prefix hits with cold-cohort or native-eviction C1 fuzzy paths."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.hardmerge_runner import load_hardmerge, prompt_sha256
from submerge.workloads.course_qa import chat_token_ids
from scripts.rev7_hybrid_prefix_experiment import (
    _common_prefix, _envelope, _fuzzy_prompt, _hash, _registration_row, _write_jsonl)


def build(args) -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    requests, pairs = load_hardmerge(args.dataset)
    selection = json.loads(Path(args.base_selection).read_text())
    documents = sorted({pair["source_doc_ids"][0] for pair in pairs
                        if pair["pair_id"] in set(selection["selected_pair_ids"])})
    if args.document_ids:
        documents = args.document_ids.split(",")
    if len(documents) < 2 or len(documents) % 2:
        raise ValueError("cold hybrid requires an even number of documents")
    selected = [next(pair_id for pair_id in selection["selected_pair_ids"]
                     if next(row for row in pairs if row["pair_id"] == pair_id)["source_doc_ids"][0]
                     == document) for document in documents]
    model = Path(args.model)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite cold hybrid experiment")
    (out / "dataset").mkdir(parents=True)
    workload, pending, fuzzy_requests, fuzzy_pairs = [], [], [], []
    prefix_requests = []
    prefix_ids, prior_fuzzy = [], []
    for document_index, (document, pair_id) in enumerate(zip(documents, selected)):
        pair = next(row for row in pairs if row["pair_id"] == pair_id)
        source = [requests[pair["request_id_a"]], requests[pair["request_id_b"]]]
        if document_index % 2 == 0:
            for original, phase in zip(source, ("warmup", "measurement")):
                request = dict(original)
                prompt_text, intervention = _fuzzy_prompt(
                    original, "shared", "aligned_substitution", ordinal=document_index)
                request["prompt_text"] = prompt_text
                request["construction"] = dict(original["construction"])
                request["construction"].update(intervention)
                request["construction"]["prompt_sha256"] = prompt_sha256(prompt_text)
                prefix_requests.append(request)
                ids = chat_token_ids(tokenizer, request["prompt_text"])
                if len(ids) != request["input_length"]:
                    raise ValueError(f"prefix token mismatch: {request['request_id']}")
                prefix_ids.append(ids)
                workload.append({"request_id": request["request_id"],
                                 "cohort_id": f"prefix_{pair_id}",
                                 "source_group_id": request["source_group_id"],
                                 "tenant_id": request["tenant_id"],
                                 "system_scope_id": request["system_scope_id"],
                                 "split": request["split"],
                                 "course_id": request["construction"]["course_id"],
                                 "prompt_token_ids": ids, "prompt_tokens": len(ids),
                                 "prompt_sha256": prompt_sha256(prompt_text),
                                 "expected_path": "prefix_only", "phase": phase})
                pending.append(_registration_row(
                    _envelope(request, ids, model, tokenizer), f"prefix_{pair_id}",
                    request["request_id"], "prefix_only"))
            continue
        fuzzy_ids = []
        for original in source:
            request = dict(original)
            request["request_id"] = original["request_id"] + (
                "_hybrid_eviction" if args.eviction_mode else "_hybrid_cold")
            if args.eviction_mode:
                prompt_text = original["prompt_text"]
                intervention = {"hybrid_native_cache_eviction": True}
            else:
                prompt_text, intervention = _fuzzy_prompt(
                    original, "shared", "aligned_substitution", ordinal=document_index)
            request["prompt_text"] = prompt_text
            request["construction"] = dict(original["construction"])
            request["construction"].update(intervention)
            request["construction"].update({
                "hybrid_cold_cache_miss": True,
                "prompt_sha256": prompt_sha256(prompt_text)})
            ids = chat_token_ids(tokenizer, prompt_text)
            if len(ids) != original["input_length"]:
                raise ValueError("cold fuzzy substitution changed token count")
            request["input_length"] = len(ids)
            request["construction"]["actual_chat_tokens"] = len(ids)
            fuzzy_ids.append(ids)
            fuzzy_requests.append(request)
            workload.append({"request_id": request["request_id"], "cohort_id": f"hybrid_{pair_id}",
                             "source_group_id": request["source_group_id"],
                             "tenant_id": request["tenant_id"],
                             "system_scope_id": request["system_scope_id"],
                             "split": request["split"],
                             "course_id": request["construction"]["course_id"],
                             "prompt_token_ids": ids, "prompt_tokens": len(ids),
                             "prompt_sha256": request["construction"]["prompt_sha256"],
                             "expected_path": "submerge", "phase": "measurement",
                             "reset_prefix_cache_before": args.eviction_mode})
            pending.append(_registration_row(
                _envelope(request, ids, model, tokenizer), f"hybrid_{pair_id}",
                request["request_id"], "frozen_rc_psm"))
        cold_pair = dict(pair)
        cold_pair.update({"pair_id": pair_id + "_hybrid",
                          "request_id_a": fuzzy_requests[-2]["request_id"],
                          "request_id_b": fuzzy_requests[-1]["request_id"],
                          "input_lengths": [len(fuzzy_ids[0]), len(fuzzy_ids[1])],
                          "identical_context": True, "identical_prompt": False,
                          "safe": None, "label_status": "pending_reference_outputs"})
        fuzzy_pairs.append(cold_pair)
        for other in [] if args.eviction_mode else prefix_ids + prior_fuzzy:
            for current in fuzzy_ids:
                if _common_prefix(other, current) >= 16:
                    raise ValueError("a cold fuzzy document shares a cacheable prefix with another document")
        prior_fuzzy.extend(fuzzy_ids)
    workload.sort(key=lambda row: (0 if row["phase"] == "warmup" else
                                   (2 if row["expected_path"] == "submerge" else 1)
                                   if args.eviction_mode else
                                   (1 if row["expected_path"] == "submerge" else 2)))
    config = {"version": "hybrid_eviction_c1_v1" if args.eviction_mode else "hybrid_cold_c1_v1",
              "seed": 42, "split": "validation",
              "context_policy": "native_eviction_C1" if args.eviction_mode
                  else "cold_concurrent_C1_aligned_instruction", "formal": False,
              "generation": "greedy", "enable_thinking": False, "max_new_tokens": 128,
              "test_tuning_allowed": False}
    config_hash = _hash(config)
    for pair in fuzzy_pairs:
        pair["config_hash"] = config_hash
    (out / "dataset/protocol.json").write_text(json.dumps(
        {**config, "config_hash": config_hash, "status": "draft_cold_cohort",
         "physical_memory_saving_claim_allowed": False}, indent=2) + "\n")
    _write_jsonl(out / "dataset/requests.jsonl", fuzzy_requests)
    _write_jsonl(out / "dataset/prefix_requests.jsonl", prefix_requests)
    _write_jsonl(out / "dataset/pairs.jsonl", fuzzy_pairs)
    _write_jsonl(out / "workload.jsonl", workload)
    (out / "registry_pending.json").write_text(json.dumps(
        {"registrations": pending}, indent=2) + "\n")
    manifest = {"status": "hybrid_workload_frozen_awaiting_fuzzy_plan",
                "base_selection_sha256": hashlib.sha256(Path(args.base_selection).read_bytes()).hexdigest(),
                "selected_pair_ids": selected, "documents": documents,
                "n_documents": len(documents),
                "n_warmup": sum(row["phase"] == "warmup" for row in workload),
                "n_measurement": sum(row["phase"] == "measurement" for row in workload),
                "n_prefix_measurement": sum(row["expected_path"] == "prefix_only"
                                            and row["phase"] == "measurement" for row in workload),
                "n_submerge_measurement": len(fuzzy_requests),
                "actual_tokens_range": [min(row["prompt_tokens"] for row in workload),
                                        max(row["prompt_tokens"] for row in workload)],
                "selection_rule": "first frozen eligible C1 pair per document; even documents exact-prefix warm path, odd documents cold fuzzy path",
                "native_cache_eviction": args.eviction_mode,
                "cold_pair_concurrency_required": None if args.eviction_mode else 2,
                "cohort_schedule": "serial fuzzy requests with actual native-prefix reset before each"
                    if args.eviction_mode else
                    "cold fuzzy pairs are admitted before other measurement paths; identical across arms",
                "textual_nonprefix_claimed": False,
                "cross_document_prefix_guard_lt_16_verified": not args.eviction_mode,
                "natural_course_material": False, "physical_memory_saving_claimed": False}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def _prefix_audit_rows(rows: list[dict]) -> list[dict]:
    return [{**row, "master_request_id": row["envelope"]["request_id"],
             "merge_policy": "prefix_only", "layer_mask": None, "plan_sha256": None}
            for row in rows]


def _master_first_order(workload: list[dict], plans: list[dict]) -> list[dict]:
    masters = {}
    for row in plans:
        masters[row["cohort_id"]] = row["master_request_id"]
        if row["cohort_id"].endswith("_hybrid"):
            masters["hybrid_" + row["cohort_id"].removesuffix("_hybrid")] = row["master_request_id"]
    prefix = [row for row in workload if row["expected_path"] != "submerge"]
    groups = defaultdict(list)
    for row in workload:
        if row["expected_path"] == "submerge":
            groups[row["cohort_id"]].append(row)
    fuzzy = []
    for cohort_id, rows in groups.items():
        if cohort_id not in masters:
            raise ValueError(f"missing cold cohort master: {cohort_id}")
        fuzzy.extend(sorted(rows, key=lambda row: row["request_id"] != masters[cohort_id]))
    return prefix + fuzzy


def finalize(args) -> None:
    from scripts.rev7_hybrid_prefix_experiment import finalize as finalize_primary
    finalize_primary(args)
    out = Path(args.out_dir)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("native_cache_eviction"):
        workload = list(map(json.loads, (out / "workload.jsonl").read_text().splitlines()))
        plans = list(map(json.loads, (Path(args.plan_dir) / "plans.jsonl").read_text().splitlines()))
        _write_jsonl(out / "workload.jsonl", _master_first_order(workload, plans))
        manifest["master_first_eviction_order"] = True
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    rows = _prefix_audit_rows(json.loads((out / "registry_final.json").read_text())["registrations"])
    path = out / "registry_prefix_audit.json"
    path.write_text(json.dumps({"registrations": rows}, indent=2) + "\n")
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["prefix_audit_registry_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"prefix_audit_registry": str(path),
                      "sha256": manifest["prefix_audit_registry_sha256"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--dataset", required=True)
    build_parser.add_argument("--base_selection", required=True)
    build_parser.add_argument("--model", required=True)
    build_parser.add_argument("--document_ids", default=None)
    build_parser.add_argument("--out_dir", required=True)
    build_parser.add_argument("--eviction_mode", action="store_true")
    final_parser = sub.add_parser("finalize")
    final_parser.add_argument("--out_dir", required=True)
    final_parser.add_argument("--plan_dir", required=True)
    args = parser.parse_args()
    build(args) if args.command == "build" else finalize(args)


if __name__ == "__main__":
    main()
