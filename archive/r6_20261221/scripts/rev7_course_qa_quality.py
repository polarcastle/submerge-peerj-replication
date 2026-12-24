#!/usr/bin/env python
"""Run matched CourseQA FullKV/SVD/SubMerge/KIVI quality arms in PyTorch."""
import argparse
import gc
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from submerge.cache.submerge_cache import SubMergeCache, unpatch_model
from submerge.eval.cohort_harness import (CohortHarness, FullKVCohortHarness,
                                          full_cache_num_bytes)
from submerge.eval.course_qa_quality import (prompt_token_sha256, score_answer,
                                             select_quality_cohorts)
from submerge.eval.harness import load_model
from submerge.workloads.course_qa import chat_token_ids, read_jsonl
from scripts.rev7_vllm_server_bench import GPUMemoryMonitor, _query_gpu_memory_mib

ARMS = ("fullkv", "svd_only", "submerge", "merge_reference", "kivi2", "kivi4")
SPLITS = ("development", "calibration", "validation", "test", "external")


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _layers(model) -> list[int]:
    config = getattr(model.config, "text_config", model.config)
    layer_types = list(getattr(config, "layer_types", []) or [])
    if layer_types:
        return [index for index, kind in enumerate(layer_types) if kind == "full_attention"]
    return [index for index in range(config.num_hidden_layers)
            if (index + 1) % config.full_attention_interval == 0]


def _validate_qwen35_4b(model) -> None:
    config = getattr(model.config, "text_config", model.config)
    expected = {"num_hidden_layers": 32, "num_attention_heads": 16,
                "num_key_value_heads": 4, "head_dim": 256}
    actual = {name: getattr(config, name, None) for name in expected}
    if actual != expected or _layers(model) != [3, 7, 11, 15, 19, 23, 27, 31]:
        raise ValueError(f"CourseQA primary model configuration mismatch: {actual}")
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    if rope.get("partial_rotary_factor", getattr(config, "partial_rotary_factor", None)) != 0.25:
        raise ValueError("Qwen3.5-4B partial_rotary_factor must be 0.25")


def _cache_factory(model, args):
    config = getattr(model.config, "text_config", model.config)
    layers = _layers(model)
    if args.arm.startswith("kivi"):
        bits = int(args.arm[-1])

        def kivi_factory():
            return SubMergeCache(config, layers, mode="kivi", kivi_bits=bits,
                                 kivi_group_size=args.kivi_group_size,
                                 kivi_residual_length=args.kivi_residual_length)
        return kivi_factory
    rank_table = {layer: {"rK": args.rK, "rV": args.rV} for layer in layers}

    def svd_factory():
        return SubMergeCache(config, layers, mode="svd", rank_table=rank_table, value_basis=None)
    return svd_factory


def _load_plans(directory: str | None, split: str) -> tuple[dict[str, dict], dict | None]:
    if directory is None:
        return {}, None
    root = Path(directory)
    manifest = json.loads((root / "plan_manifest.json").read_text())
    if manifest["status"] != "course_qa_replay_plan_frozen" or manifest["split"] != split \
            or manifest.get("labels_used") is not False or manifest.get("test_tuning_allowed") is not False:
        raise ValueError("invalid CourseQA replay plan")
    plans = {row["cohort_id"]: row for row in read_jsonl(root / "plans.jsonl")}
    expected_hash = hashlib.sha256(json.dumps(list(plans.values()), sort_keys=True,
                                               ensure_ascii=False).encode()).hexdigest()
    if expected_hash != manifest["plans_sha256"]:
        raise ValueError("plan file hash mismatch")
    return plans, manifest


def _kivi_bytes(cache) -> dict | None:
    if getattr(cache, "mode", None) != "kivi":
        return None
    output = {}
    for layer in cache.full_attn_layers:
        breakdown = cache.layers[layer].compressor.bytes_breakdown()
        for name, value in breakdown.items():
            output[name] = output.get(name, 0) + int(value)
    return output


def _make_harness(model, tokenizer, args, plans, out: Path):
    common = dict(merge_config_path=None, out_jsonl=str(out / "harness_records.jsonl"),
                  experiment=f"course_qa_{args.arm}", use_chat_template=True,
                  max_input_tokens=None, include_prefill_token=True)
    if args.arm == "fullkv":
        return FullKVCohortHarness(model, tokenizer, **common)
    common["cache_factory"] = _cache_factory(model, args)
    if args.arm in ("svd_only", "kivi2", "kivi4"):
        return CohortHarness(model, tokenizer,
                             merger={"tau": float("inf"), "tau_e": float("inf"), "eta": args.eta,
                                     "eps": 0.9, "eps_c": 0.9},
                             embed_fn=lambda _: np.zeros(1, dtype=np.float32), **common)
    if args.arm == "merge_reference":
        def all_layers(member, master):
            return {layer: True for layer in member.cache.full_attn_layers}
        return CohortHarness(model, tokenizer,
                             merger={"tau": 0.0, "tau_e": -1.0, "eta": args.eta,
                                     "eps": 0.9, "eps_c": 0.9},
                             embed_fn=lambda _: np.ones(1, dtype=np.float32), forced=True,
                             layer_mask_fn=all_layers, **common)

    def frozen_mask(member, master):
        cohort_id = member.request["cohort_id"]
        plan = plans[cohort_id]
        master_id = plan["master_request_id"]
        member_id = member.request["request_id"]
        if master.request["request_id"] != master_id or member_id == master_id:
            raise RuntimeError(f"frozen plan mismatch for {cohort_id}")
        mask = plan["members"][member_id]["layer_mask"]
        if mask is None:
            raise RuntimeError("master cannot be used as a member")
        return {int(layer): bool(keep) for layer, keep in mask.items()}

    return CohortHarness(model, tokenizer,
                         merger={"tau": 0.0, "tau_e": -1.0, "eta": args.eta,
                                 "eps": 0.9, "eps_c": 0.9},
                         embed_fn=lambda _: np.ones(1, dtype=np.float32), forced=True,
                         layer_mask_fn=frozen_mask, **common)


def run(args) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    if summary_path.exists():
        old = json.loads(summary_path.read_text())
        if old.get("status") == "course_qa_quality_arm_complete":
            print(json.dumps(old, ensure_ascii=False, indent=2))
            return
        raise FileExistsError("failed arm is preserved; use a new output directory after correction")
    dataset_protocol_path = Path(args.dataset) / "protocol.json"
    dataset_protocol_bytes = dataset_protocol_path.read_bytes()
    dataset_protocol = json.loads(dataset_protocol_bytes)
    if args.formal and dataset_protocol.get("status") != "formal_dataset_frozen":
        raise ValueError("formal inference requires a fully reviewed formal dataset")
    if args.formal and (args.max_cohorts is not None or args.cohort_ids or args.pair_ids):
        raise ValueError("formal inference cannot use smoke selection flags")
    if args.split in ("test", "external") and not args.allow_test:
        raise ValueError("test/external quality requires --allow_test")
    requests, cohorts, _ = select_quality_cohorts(
        args.dataset, args.split, selection=args.selection,
        cohort_ids=set(args.cohort_ids.split(",")) if args.cohort_ids else None,
        pair_ids=set(args.pair_ids.split(",")) if args.pair_ids else None,
        max_cohorts=args.max_cohorts, include_isolation=args.include_isolation)
    plans, plan_manifest = _load_plans(args.plan_dir, args.split) if args.arm == "submerge" else ({}, None)
    if args.arm == "submerge":
        missing = {cohort["cohort_id"] for cohort in cohorts} - set(plans)
        if missing:
            raise ValueError(f"frozen plan lacks selected cohorts: {sorted(missing)}")
    expected_ids = sorted({request_id for cohort in cohorts for request_id in cohort["request_ids"]})
    expected_keys = sorted({(cohort["cohort_id"], request_id)
                            for cohort in cohorts for request_id in cohort["request_ids"]})
    workload_sha = _hash(cohorts)
    protocol = {
        "status": "course_qa_quality_protocol_frozen", "model": args.model,
        "dataset": str(Path(args.dataset).resolve()),
        "dataset_protocol_sha256": hashlib.sha256(dataset_protocol_bytes).hexdigest(),
        "split": args.split, "arm": args.arm, "selection": args.selection,
        "selection_cohort_ids": [cohort["cohort_id"] for cohort in cohorts],
        "expected_request_ids": expected_ids,
        "expected_observation_keys": [list(key) for key in expected_keys], "workload_sha256": workload_sha,
        "rK": args.rK, "rV": args.rV, "eta": args.eta,
        "kivi_group_size": args.kivi_group_size, "kivi_residual_length": args.kivi_residual_length,
        "max_new_tokens": args.max_new_tokens, "decode_micro_batch": 1,
        "ignore_eos": args.ignore_eos,
        "decoding": f"greedy; apply_chat_template; enable_thinking=False; {'ignore EOS' if args.ignore_eos else 'natural EOS'}",
        "output_agreement_threshold": 0.90, "formal": args.formal,
        "test_tuning_allowed": False, "labels_used_by_policy": False,
        "reference_label_generation_arm": args.arm == "merge_reference",
        "logical_bytes_scope": "actual prefill KV immediately after admission; generated tokens are reported separately",
        "physical_memory_saving_claim_allowed": False,
        "plan_sha256": plan_manifest["plans_sha256"] if plan_manifest else None,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cuda_allocator_env": {key: os.environ[key] for key in
                               ("PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF")
                               if os.environ.get(key)},
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("existing quality protocol differs")
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    records_path = out / "records.jsonl"
    completed_list = read_jsonl(records_path) if records_path.exists() else []
    completed_keys = {(row["cohort_id"], row["sample_id"]) for row in completed_list}
    if len(completed_keys) != len(completed_list) or any(row["workload_sha256"] != workload_sha
                                                         for row in completed_list):
        raise ValueError("duplicate or stale quality records")
    monitor = GPUMemoryMonitor()
    monitor.start()
    model = tokenizer = harness = None
    failure = None
    try:
        model, tokenizer = load_model(args.model)
        _validate_qwen35_4b(model)
        prompt_rows = []
        for request_id in expected_ids:
            ids = chat_token_ids(tokenizer, requests[request_id]["prompt_text"])
            if len(ids) != requests[request_id]["input_length"]:
                raise ValueError(f"prepared input length differs for {request_id}")
            prompt_rows.append({"request_id": request_id, "prompt_token_ids": ids,
                                "prompt_tokens": len(ids), "prompt_sha256": prompt_token_sha256(ids)})
        prompts_path = out / "prompts.jsonl"
        encoded = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in prompt_rows)
        if prompts_path.exists() and prompts_path.read_text() != encoded:
            raise ValueError("existing prompt token IDs differ")
        prompts_path.write_text(encoded)
        prompt_by_id = {row["request_id"]: row for row in prompt_rows}
        harness = _make_harness(model, tokenizer, args, plans, out)
        for cohort in cohorts:
            ids = list(cohort["request_ids"])
            done = [(cohort["cohort_id"], request_id) in completed_keys for request_id in ids]
            if all(done):
                continue
            if any(done):
                raise ValueError(f"partial cohort requires a fresh arm directory: {cohort['cohort_id']}")
            members = []
            for member_idx, request_id in enumerate(ids):
                request = dict(requests[request_id])
                request.update({"cohort_id": cohort["cohort_id"], "member_idx": member_idx,
                                "doc_id": request["source_doc_id"], "role": cohort["scenario"],
                                "arrival_ts": float(member_idx), "group_size_tags": [len(ids)],
                                "gen_meta": {"selection": args.selection}})
                members.append(request)
            master_id = None
            if args.arm == "submerge":
                master_id = plans[cohort["cohort_id"]]["master_request_id"]
            group = harness.run_group(members, len(ids), eta=args.eta, require_caches=True,
                                      decode_micro_batch=1, master_request_id=master_id)
            try:
                decoded = harness.decode_group(group, args.max_new_tokens, micro_batch=1,
                                               stop_at_eos=not args.ignore_eos)
                decoded_by_id = {row["request_id"]: row for row in decoded}
                rows = []
                for state in group.members:
                    request = state.request
                    request_id = request["request_id"]
                    result = decoded_by_id[request_id]
                    output_ids = [int(token) for token in result["output_ids"]]
                    text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
                    metrics = score_answer(text, request["gold_answers"],
                                           request["construction"]["question_type"],
                                           numeric_tolerance=float(request["construction"].get(
                                               "numeric_tolerance", 0.0)))
                    prompt = prompt_by_id[request_id]
                    raw_record = getattr(state, "_record", {}) or {}
                    row = {
                        "sample_id": request_id, "question_id": request["construction"]["question_id"],
                        "course_id": request["construction"]["course_id"], "split": args.split,
                        "question_type": request["construction"]["question_type"],
                        "difficulty": request["construction"]["difficulty"],
                        "length_target": request["construction"]["length_target"],
                        "source_group_ids": sorted(request["construction"]["source_group_ids"]),
                        "cohort_id": cohort["cohort_id"], "group_size": len(ids),
                        "member_idx": state.member_idx, "pair_type": cohort.get("pair_type"),
                        "evaluated_for_selection": request_id in cohort.get("evaluation_request_ids", ids),
                        "arm": args.arm, "model": args.model, "workload_sha256": workload_sha,
                        "protocol_sha256": protocol_sha,
                        "prompt_sha256": prompt["prompt_sha256"], "prompt_tokens": prompt["prompt_tokens"],
                        "output_token_ids": output_ids, "output_text": text,
                        "output_tokens": len(output_ids),
                        "finish_reason": "stop" if output_ids and output_ids[-1] >= 248044 else "length",
                        "task_score": metrics["qa_f1"], "exact_match": metrics["exact_match"],
                        "numeric_exact_match": metrics["numeric_exact_match"],
                        "human_score": metrics["human_score"],
                        "input_len": state.input_len, "req_bytes": int(state.req_bytes),
                        "logical_bytes_scope": protocol["logical_bytes_scope"],
                        "bytes_breakdown": {name: int(value) for name, value in state.breakdown.items()},
                        "kivi_bytes_breakdown": _kivi_bytes(state.cache),
                        "gdn_state_bytes": (raw_record.get("gdn_state_bytes")
                            if raw_record.get("gdn_state_bytes") is not None
                            else full_cache_num_bytes(state.cache, include_gdn=True)),
                        "physical_state_bytes": raw_record.get("physical_state_bytes"),
                        "group_role": state.group_role, "is_master": state.group_role == "master",
                        "merge_hit": state.merge_hit, "policy_reject": state.policy_reject,
                        "layer_mask": ({str(layer): bool(keep) for layer, keep in state.layer_mask.items()}
                                       if state.layer_mask is not None else None),
                        "layer_bytes": ({str(layer): values for layer, values in state.layer_bytes.items()}
                                        if state.layer_bytes is not None else None),
                        "decision_overhead": state.decision_overhead,
                        "prefill_ms": state.decision_overhead.get("prefill_ms"),
                        "ttft_ms": None, "tpot_ms": result["tpot_ms"],
                        "reconstruct_overhead_ms": result["reconstruct_overhead_ms"],
                        "torch_peak_mem_mib": result["peak_mem_mib"],
                        "cache_mode": getattr(state.cache, "mode", None),
                        "quant_bits": raw_record.get("quant_bits"),
                        "status": "course_qa_request_complete",
                    }
                    if args.require_nonempty and not text:
                        raise RuntimeError(f"empty generated answer for {request_id}")
                    rows.append(row)
                _write_jsonl(records_path, rows)
                completed_keys.update((row["cohort_id"], row["sample_id"]) for row in rows)
                (out / "run_state.json").write_text(json.dumps({
                    "status": "course_qa_quality_arm_in_progress", "completed": len(completed_keys),
                    "required": len(expected_keys), "last_cohort_id": cohort["cohort_id"]}, indent=2) + "\n")
            finally:
                harness.release_group(group)
                torch.cuda.empty_cache()
    except Exception as exc:
        failure = exc
        _write_jsonl(out / "errors.jsonl", [{"error_type": type(exc).__name__, "error": str(exc),
                                             "traceback": traceback.format_exc()}])
    finally:
        if model is not None:
            unpatch_model(model)
        del harness, model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        memory = monitor.stop()
        (out / "memory.json").write_text(json.dumps({
            **memory, "scope": "whole-card nvidia-smi samples every 0.5s",
            "after_cleanup_mib": _query_gpu_memory_mib()}, indent=2) + "\n")
    if failure is not None:
        raise RuntimeError(f"CourseQA arm failed; preserved {out / 'errors.jsonl'}") from failure
    final_records = read_jsonl(records_path)
    final_keys = [(row["cohort_id"], row["sample_id"]) for row in final_records]
    complete = len(set(final_keys)) == len(final_keys) and set(final_keys) == set(expected_keys)
    result = {
        "status": "course_qa_quality_arm_complete" if complete else "course_qa_quality_arm_incomplete",
        "arm": args.arm, "model": args.model, "split": args.split, "selection": args.selection,
        "n_cohorts": len(cohorts), "n_samples": len(final_records), "n_expected": len(expected_keys),
        "n_unique_requests": len(expected_ids),
        "mean_task_score": float(np.mean([row["task_score"] for row in final_records])) if final_records else None,
        "merge_hit_rate": float(np.mean([row["merge_hit"] for row in final_records])) if final_records else None,
        "logical_bytes": sum(row["req_bytes"] for row in final_records),
        "workload_sha256": workload_sha, "protocol_sha256": protocol_sha,
        "runner_sha256": protocol["runner_sha256"],
        "cuda_allocator_env": protocol["cuda_allocator_env"],
        "records_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
        "gpu_memory_used_mib_max": memory["gpu_memory_used_mib_max"],
        "gpu_memory_after_cleanup_mib": _query_gpu_memory_mib(),
        "formal": args.formal, "test_tuning_allowed": False,
        "ignore_eos": args.ignore_eos,
        "independent_svd_protocol": f"same Cohort, same prompts, greedy {args.max_new_tokens}-token outputs; ignore_eos={args.ignore_eos}",
        "physical_memory_saving_claimed": False, "production_performance_claim_allowed": False,
    }
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not complete:
        raise RuntimeError("quality arm is incomplete")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--selection", default="primary",
                        choices=("primary", "length_panel", "all_cohorts", "pairs"))
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--plan_dir", default=None)
    parser.add_argument("--rK", type=int, default=96)
    parser.add_argument("--rV", type=int, default=128)
    parser.add_argument("--eta", type=float, default=0.15)
    parser.add_argument("--kivi_group_size", type=int, default=32)
    parser.add_argument("--kivi_residual_length", type=int, default=32)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--ignore_eos", action="store_true")
    parser.add_argument("--cohort_ids", default=None)
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--max_cohorts", type=int, default=None)
    parser.add_argument("--include_isolation", action="store_true")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--require_nonempty", action="store_true")
    args = parser.parse_args()
    if args.arm == "submerge" and not args.plan_dir:
        raise SystemExit("SubMerge quality requires --plan_dir")
    if args.max_new_tokens < 1 or args.rK < 1 or args.rV < 1:
        raise SystemExit("rank and generation limits must be positive")
    run(args)


if __name__ == "__main__":
    main()
