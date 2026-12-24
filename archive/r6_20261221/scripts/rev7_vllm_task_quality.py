#!/usr/bin/env python
"""Evaluate LongBench-derived QA quality with matched bounded vLLM batches."""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.analysis.eta_sweep import token_f1
from submerge.eval.datasets import load_longbench, score_longbench
from submerge.eval.serving_workload import chat_token_ids
from submerge.eval.vllm_env import configure_vllm_environment
from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.serving.schema import PromptEnvelope
from scripts.rev7_vllm_offline_pool_compare import _prefill_schedule
from scripts.rev7_vllm_submerge_smoke import _llm_options
from scripts.rev7_vllm_server_bench import GPUMemoryMonitor, _query_gpu_memory_mib

SUPPORTED_TASKS = ("hotpotqa", "multifieldqa_en", "qasper", "2wikimqa", "musique", "triviaqa")
SUMMARY_TASKS = ("gov_report", "qmsum", "multi_news", "samsum")


def _json_hash(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _write_jsonl(path: Path, rows) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_workload(tokenizer, model: str, tasks: list[str], n_per_task: int,
                   max_input_tokens: int, max_new_tokens: int,
                   max_model_len: int = 768, sample_offset: int = 0) -> list[dict]:
    if n_per_task <= 0 or max_input_tokens < 2 or max_new_tokens < 2 \
            or max_model_len < max_new_tokens or sample_offset < 0:
        raise ValueError("sample count, token limits and sample offset must be valid")
    if any(task not in SUPPORTED_TASKS + SUMMARY_TASKS for task in tasks):
        raise ValueError(f"supported QA/summary tasks: {SUPPORTED_TASKS + SUMMARY_TASKS}")
    rows = []
    for task in tasks:
        samples = load_longbench([task], tokenizer=tokenizer,
                                 max_tokens=max_input_tokens,
                                 hf_home=ROOT / "data/hf_cache")[sample_offset:sample_offset + n_per_task]
        if len(samples) != n_per_task:
            raise ValueError(f"insufficient LongBench samples for {task} at offset {sample_offset}")
        for sample in samples:
            ids = chat_token_ids(tokenizer, sample["prompt"], max_input_tokens)
            if len(ids) + max_new_tokens > max_model_len:
                raise ValueError("prompt and generation exceed the selected model context")
            rows.append({
                "sample_id": sample["sample_id"], "task": task,
                "prompt_token_ids": ids, "prompt_tokens": len(ids),
                "answers": sample["answers"], "all_classes": sample["all_classes"],
                "official_max_gen": sample["max_gen"], "generation_limit": max_new_tokens,
                "task_metric": "rouge_l_percent" if task in SUMMARY_TASKS else "qa_f1",
                "truncated": sample["truncated"], "orig_len": sample["orig_len"],
                "kept_len": sample["kept_len"],
            })
    if not rows or len(rows) % 2:
        raise ValueError("the synchronized quality protocol requires an even nonzero sample count")
    return rows


def _quality_llm_options(args) -> dict:
    utilization = getattr(args, "gpu_memory_utilization", 0.85)
    if not 0 < utilization <= 0.85:
        raise ValueError("gpu_memory_utilization must be in (0, 0.85]")
    options = _llm_options(argparse.Namespace(
        model=args.model, max_model_len=args.max_model_len,
        architecture=args.architecture))
    options["gpu_memory_utilization"] = utilization
    return options


def _cuda_allocator_env() -> dict[str, str]:
    keys = ("PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF")
    return {key: os.environ[key] for key in keys if os.environ.get(key)}


def prepare_registry(workload: list[dict], model: str, output: Path, chat_template: str) -> PromptRegistry:
    tokenizer_hash = hashlib.sha256((ROOT / model / "tokenizer_config.json").read_bytes()).hexdigest()
    config = json.loads((ROOT / model / "config.json").read_text())
    text_config = config.get("text_config", config)
    registrations = []
    for row in workload:
        envelope = PromptEnvelope(
            request_id=row["sample_id"], tenant_id="tenant-a", system_scope_id="system-a",
            model_key=Path(model).name, tokenizer_hash=tokenizer_hash,
            chat_template_hash=hashlib.sha256(chat_template.encode()).hexdigest(),
            prompt_token_ids=tuple(row["prompt_token_ids"]),
            rope_config_hash=hashlib.sha256(json.dumps(
                text_config.get("rope_parameters", {}), sort_keys=True).encode()).hexdigest(),
            dtype="bf16")
        registrations.append(RequestRegistration(envelope, "independent_quality", row["sample_id"]))
    registry = PromptRegistry(registrations)
    payload = {"registrations": [{"envelope": registration.envelope.to_dict(),
                                  "cohort_id": registration.cohort_id,
                                  "master_request_id": registration.master_request_id}
                                 for registration in registrations]}
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if output.exists() and output.read_text() != encoded:
        raise ValueError("quality registry differs from the existing workload")
    output.write_text(encoded)
    return registry


def _expected_decode_steps(output, terminal_token_ids: set[int]) -> int:
    token_ids = list(output.token_ids)
    if not token_ids:
        return 0
    if output.finish_reason == "stop" and token_ids[-1] in terminal_token_ids:
        return len(token_ids)
    return len(token_ids) - 1


def _warmup_prefill_indices(records: list[dict]) -> set[int]:
    indices = set()
    for record in records:
        if not record["request"]["registered"] and not record["layer"]["registered"] \
                and record["layer"]["content_hash"] is None and record["request"]["content_hash"] is None \
                and not record["active_merge_enabled"] and record["layer"]["role"] == "independent_svd":
            indices.add(record["layer"]["prefill_index"])
    return indices


def audit_shadow_records(directory: Path, registry: PromptRegistry, arm: str,
                         layers: list[int], max_new_tokens: int,
                         expected_prefill_count: int,
                         sample_ids: set[str] | None = None,
                         output_token_counts: dict[str, int] | None = None,
                         decode_step_counts: dict[str, int] | None = None,
                         batch_size: int = 2,
                         allow_unregistered_warmup: bool = False,
                         allow_engine_restart: bool = False) -> list[dict]:
    if batch_size not in (1, 2):
        raise ValueError("quality audit supports only serial or two-request batches")
    expected = {registration.content_hash: len(registration.envelope.prompt_token_ids)
                for registration in registry.registrations
                if sample_ids is None or registration.envelope.request_id in sample_ids}
    if output_token_counts is not None and set(output_token_counts) != {
            registration.envelope.request_id for registration in registry.registrations
            if sample_ids is None or registration.envelope.request_id in sample_ids}:
        raise ValueError("output token counts do not match the current quality pair")
    if len(expected) != batch_size:
        raise ValueError("quality audit sample count differs from the selected batch size")
    all_records = [json.loads(path.read_text())
                   for path in sorted(directory.glob("block_*_generation_*/layer_*.json"))]
    known_hashes = {registration.content_hash for registration in registry.registrations}
    for record in all_records:
        if record["layer"]["content_hash"] in known_hashes:
            continue
        if allow_unregistered_warmup and not record["request"]["registered"] \
                and not record["layer"]["registered"] and record["layer"]["content_hash"] is None \
                and record["request"]["content_hash"] is None \
                and not record["active_merge_enabled"] and record["layer"]["role"] == "independent_svd":
            continue
        raise ValueError("unregistered request entered the quality workload")
    records = [record for record in all_records
               if record["layer"]["content_hash"] in expected]
    warmup_prefill_count = len(_warmup_prefill_indices(all_records)) \
        if allow_unregistered_warmup and not allow_engine_restart else 0
    groups = {}
    for record in records:
        layer = record["layer"]
        if layer["content_hash"] not in expected:
            raise ValueError("unregistered request entered the quality workload")
        request_id = next(registration.envelope.request_id for registration in registry.registrations
                          if registration.content_hash == layer["content_hash"])
        output_tokens = output_token_counts[request_id] if output_token_counts is not None \
            else max_new_tokens
        if decode_step_counts is not None and set(decode_step_counts) != set(output_token_counts or {}):
            raise ValueError("decode-step counts must cover the same pair as output-token counts")
        decode_steps = decode_step_counts[request_id] if decode_step_counts is not None \
            else max(0, output_tokens - 1)
        if not 0 <= output_tokens <= max_new_tokens:
            raise ValueError("output token count exceeds the quality protocol")
        groups.setdefault(layer["content_hash"], []).append(record)
        lifecycle_prefill_count = layer["prefill_count"] if allow_engine_restart \
            else expected_prefill_count + warmup_prefill_count
        if layer["tokens"] != expected[layer["content_hash"]] + decode_steps \
                or layer["decode_steps"] != decode_steps \
                or layer["prefill_count"] != lifecycle_prefill_count \
                or layer["batch_size_max"] != batch_size \
                or layer["role"] != "independent_svd" or record["active_merge_enabled"] \
                or (allow_engine_restart and not 1 <= layer["prefill_index"] <= layer["prefill_count"]):
            raise ValueError(f"invalid quality lifecycle: expected_output_tokens={output_tokens}, "
                             f"expected_decode_steps={decode_steps}, actual={layer}")
        if record["latent_backing_bound"] is not (arm == "release") \
                or record["production_compression_enabled"] is not (arm != "full") \
                or record["native_paged_attention_bypassed"] is not (arm != "full") \
                or record["reference_storage_not_freed"] is (arm == "release"):
            raise ValueError(f"invalid arm protocol: {arm}")
    if allow_engine_restart and any(
            len({row["layer"]["prefill_count"] for row in rows}) != 1
            or len({row["layer"]["prefill_index"] for row in rows}) != 1
            for rows in groups.values()):
        raise ValueError("inconsistent prefill lifecycle within a request")
    if len(groups) != batch_size or any({row["layer"]["layer_idx"] for row in rows} != set(layers)
                              for rows in groups.values()):
        raise ValueError("quality audit must contain every selected request and every full-attention layer")
    return records


def _wait_for_shadow_audit(directory: Path, registry: PromptRegistry, arm: str,
                           layers: list[int], max_new_tokens: int, expected_prefill_count: int,
                           sample_ids: set[str], output_token_counts: dict[str, int],
                           decode_step_counts: dict[str, int], batch_size: int,
                           timeout_seconds: float = 30.0,
                           allow_engine_restart: bool = False) -> list[dict]:
    started = time.monotonic()
    last_error = None
    while time.monotonic() - started <= timeout_seconds:
        try:
            return audit_shadow_records(
                directory, registry, arm, layers, max_new_tokens, expected_prefill_count,
                sample_ids=sample_ids, output_token_counts=output_token_counts,
                decode_step_counts=decode_step_counts, batch_size=batch_size,
                allow_unregistered_warmup=True, allow_engine_restart=allow_engine_restart)
        except (FileNotFoundError, ValueError) as exc:
            last_error = exc
            time.sleep(0.05)
    raise TimeoutError(f"asynchronous shadow capture incomplete: {last_error}")


def _quarantine_incomplete_shadow(out: Path, next_pair_start: int) -> Path | None:
    source_root = out / "shadow"
    if not list(source_root.glob("block_*_generation_*")):
        return None
    archive_root = out / "incomplete_shadow"
    index = 0
    while (archive_root / f"recovery_{index:04d}").exists():
        index += 1
    destination = archive_root / f"recovery_{index:04d}"
    _collect_pair_shadow(source_root, destination)
    (destination / "recovery.json").write_text(json.dumps({
        "status": "incomplete_attempt_quarantined", "next_pair_start": next_pair_start,
        "scope": "preserved failed-attempt state; not a completed request or quality result"}, indent=2) + "\n")
    return destination


def _collect_pair_shadow(root: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    sources = sorted(root.glob("block_*_generation_*"))
    if not sources:
        raise RuntimeError("the engine did not write pair shadow records")
    for source in sources:
        source.rename(destination / source.name)


def _quality_inference(rows: list[dict], n_boot: int = 2000, seed: int = 42) -> dict:
    if len(rows) < 16:
        return {"evaluated": False, "reason": "at least 16 paired samples are required"}
    import numpy as np
    rng = np.random.default_rng(seed)
    tasks = sorted({row["task"] for row in rows})
    groups = [[index for index, row in enumerate(rows) if row["task"] == task] for task in tasks]
    estimates = {arm: {"task_score_delta": [], "quality_vs_fullkv": []}
                 for arm in ("continuous", "release")}
    for _ in range(n_boot):
        sampled = [index for group in groups for index in rng.choice(group, size=len(group), replace=True)]
        for arm in estimates:
            estimates[arm]["task_score_delta"].append(float(np.mean(
                [rows[index][f"{arm}_task_score_delta"] for index in sampled])))
            estimates[arm]["quality_vs_fullkv"].append(float(np.mean(
                [rows[index][f"{arm}_quality_vs_fullkv"] for index in sampled])))
    result = {"evaluated": True, "n_boot": n_boot, "seed": seed,
              "method": "paired bootstrap resampling within each task",
              "tasks": tasks, "arms": {}}
    for arm, metrics in estimates.items():
        result["arms"][arm] = {name: {
            "mean": float(np.mean(values)),
            "ci95": [float(value) for value in np.percentile(values, [2.5, 97.5])],
        } for name, values in metrics.items()}
    return result


def _per_task_metrics(rows: list[dict], arm: str) -> dict:
    result = {}
    for task in sorted({row["task"] for row in rows}):
        selected = [row for row in rows if row["task"] == task]
        result[task] = {
            "n": len(selected),
            "mean_task_score": sum(row[f"{arm}_task_score"] for row in selected) / len(selected),
        }
        if arm != "full":
            result[task].update({
                "mean_task_score_delta": sum(row[f"{arm}_task_score_delta"] for row in selected) / len(selected),
                "mean_quality_vs_fullkv": sum(row[f"{arm}_quality_vs_fullkv"] for row in selected) / len(selected),
                "min_quality_vs_fullkv": min(row[f"{arm}_quality_vs_fullkv"] for row in selected),
            })
    return result


def compare_quality(root: Path) -> dict:
    arms = ("full", "continuous", "release")
    summaries = {}
    records = {}
    schedules = {}
    for arm in arms:
        directory = root / arm
        summaries[arm] = json.loads((directory / "summary.json").read_text())
        if summaries[arm]["status"] != "task_quality_arm_complete":
            raise ValueError(f"incomplete task-quality arm: {arm}")
        records[arm] = {row["sample_id"]: row for row in
                        map(json.loads, (directory / "records.jsonl").read_text().splitlines())}
        audit_path = directory / "state_audit.jsonl"
        if audit_path.exists():
            audits = sorted(map(json.loads, audit_path.read_text().splitlines()),
                            key=lambda row: row["pair_start"])
            batch_size = summaries[arm].get("max_num_seqs", 2)
            if batch_size not in (1, 2):
                raise ValueError(f"unsupported quality batch size: {batch_size}")
            if len(audits) * batch_size != len(records[arm]):
                raise ValueError(f"state-audit batches differ from quality records: {arm}")
            if any("sample_ids" in audit and len(audit["sample_ids"]) != batch_size
                   for audit in audits):
                raise ValueError(f"state-audit batch size differs from the protocol: {arm}")
            schedules[arm] = [row["schedule"] for row in audits]
        else:
            schedules[arm] = _prefill_schedule(directory)
    if any(value is None for value in schedules.values()):
        raise ValueError("missing task-quality prefill schedules")
    same_schedule = schedules["full"] == schedules["continuous"] == schedules["release"]
    sample_ids = set(records["full"])
    if any(set(rows) != sample_ids for rows in records.values()):
        raise ValueError("task-quality sample IDs differ")
    ordered = sorted(sample_ids)
    output_rows = []
    for sample_id in ordered:
        baseline = records["full"][sample_id]
        row = {"sample_id": sample_id, "task": baseline["task"],
               "full_task_score": baseline["task_score"]}
        for arm in ("continuous", "release"):
            candidate = records[arm][sample_id]
            if candidate["prompt_tokens"] != baseline["prompt_tokens"]:
                raise ValueError(f"task-quality protocol differs for {sample_id}")
            row[f"{arm}_task_score"] = candidate["task_score"]
            row[f"{arm}_task_score_delta"] = candidate["task_score"] - baseline["task_score"]
            row[f"{arm}_quality_vs_fullkv"] = token_f1(candidate["output_text"], baseline["output_text"])
            row[f"{arm}_exact_token_match"] = candidate["output_token_ids"] == baseline["output_token_ids"]
        row["release_vs_continuous_exact_token_match"] = \
            records["release"][sample_id]["output_token_ids"] == records["continuous"][sample_id]["output_token_ids"]
        row["release_vs_continuous_quality"] = token_f1(
            records["release"][sample_id]["output_text"], records["continuous"][sample_id]["output_text"])
        row["release_task_score_delta_vs_continuous"] = \
            records["release"][sample_id]["task_score"] - records["continuous"][sample_id]["task_score"]
        output_rows.append(row)
    arm_metrics = {}
    for arm in arms:
        arm_metrics[arm] = {
            "n": len(ordered),
            "mean_task_score": sum(records[arm][sample_id]["task_score"] for sample_id in ordered) / len(ordered),
            "by_task": _per_task_metrics(output_rows, arm),
        }
        if arm != "full":
            agreement = [row[f"{arm}_quality_vs_fullkv"] for row in output_rows]
            arm_metrics[arm].update({
                "mean_task_score_delta": sum(row[f"{arm}_task_score_delta"] for row in output_rows) / len(ordered),
                "mean_quality_vs_fullkv": sum(agreement) / len(agreement),
                "min_quality_vs_fullkv": min(agreement),
                "exact_token_match_rate": sum(row[f"{arm}_exact_token_match"] for row in output_rows) / len(ordered),
                "output_agreement_gate_pass": min(agreement) >= 0.90,
            })
    inference = _quality_inference(output_rows)
    return {
        "status": "task_quality_comparison_complete" if same_schedule
                  else "task_quality_schedule_mismatch",
        "paired_bootstrap": inference,
        "model": summaries["full"]["model"],
        "tasks": summaries["full"]["tasks"],
        "task_metric_scales": {task: "rouge_l_percent" if task in SUMMARY_TASKS else "qa_f1"
                               for task in summaries["full"]["tasks"]},
        "n_samples": len(ordered),
        "same_prefill_schedule": same_schedule,
        "prefill_schedules": schedules,
        "arm_metrics": arm_metrics,
        "release_vs_continuous": {
            "exact_token_match_rate": sum(row["release_vs_continuous_exact_token_match"] for row in output_rows) / len(ordered),
            "mean_quality": sum(row["release_vs_continuous_quality"] for row in output_rows) / len(ordered),
            "min_quality": min(row["release_vs_continuous_quality"] for row in output_rows),
            "all_outputs_identical": all(row["release_vs_continuous_exact_token_match"] for row in output_rows),
            "mean_task_score_delta": sum(row["release_task_score_delta_vs_continuous"] for row in output_rows) / len(ordered),
        },
        "protocol_preregistered": all(summaries[arm].get("protocol_preregistered", False) for arm in arms),
        "records": output_rows,
        "task_quality_evaluated": True,
        "task_metric_gate_not_frozen": True,
        "inferential_statistics_evaluated": inference["evaluated"],
        "output_agreement_threshold": 0.90,
        "scope": "LongBench-derived task prompts with bounded input/output lengths; not the full official benchmark",
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
    }


def _start_memory_monitor(out: Path):
    monitor = GPUMemoryMonitor()
    monitor.start()

    def finish():
        payload = {**monitor.stop(),
                   "scope": "whole-card nvidia-smi samples every 0.5s; not process-only peak or stable capacity"}
        (out / "memory.json").write_text(json.dumps(payload, indent=2) + "\n")
        return payload

    return monitor, weakref.finalize(monitor, finish)


def _close_engine(llm) -> None:
    shutdown = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    shutdown = getattr(shutdown, "shutdown", None)
    if shutdown is None:
        raise RuntimeError("vLLM engine does not expose explicit shutdown")
    shutdown()


def _release_engine(llm, completed: int, next_pair_start: int, history_path: Path) -> int:
    if llm is not None:
        _close_engine(llm)
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    memory = _query_gpu_memory_mib()
    _write_jsonl(history_path, [{"completed": completed, "next_pair_start": next_pair_start,
                                 "gpu_memory_after_shutdown_mib": memory}])
    if memory > 14336:
        raise RuntimeError(f"GPU memory remains above the warning after engine shutdown: {memory} MiB")
    return memory


def _write_chunk_protocol(protocol_path: Path, protocol: dict, chunk_size: int) -> dict | None:
    if not protocol_path.exists():
        return None
    existing = json.loads(protocol_path.read_text())
    if existing == protocol:
        return None
    allowed = {"engine_request_chunk_size", "engine_shutdown"}
    if set(existing) - allowed != set(protocol) - allowed \
            or any(existing[key] != protocol[key] for key in set(existing) - allowed) \
            or existing.get("engine_request_chunk_size", 0) != 0 or not chunk_size:
        raise ValueError("existing task-quality protocol differs")
    previous = protocol_path.with_name("protocol_initial_single_engine.json")
    if previous.exists() and json.loads(previous.read_text()) != existing:
        raise FileExistsError(f"initial protocol already differs: {previous}")
    previous.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
    encoded = json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    migration = {
        "status": "engine_chunk_fallback_authorized",
        "algorithm_fields_unchanged": True,
        "initial_protocol": str(previous),
        "initial_protocol_sha256": hashlib.sha256(previous.read_bytes()).hexdigest(),
        "chunked_protocol_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "engine_request_chunk_size": chunk_size,
        "scope": "memory-only engine lifecycle fallback; all samples, inputs, outputs, ranks and thresholds unchanged",
    }
    migration_path = protocol_path.with_name("protocol_chunk_fallback.json")
    if migration_path.exists() and json.loads(migration_path.read_text()) != migration:
        raise FileExistsError(f"chunk fallback record differs: {migration_path}")
    migration_path.write_text(json.dumps(migration, ensure_ascii=False, indent=2) + "\n")
    protocol_path.write_text(encoded)
    return migration


def run_arm(args) -> None:
    from submerge.eval.vllm_submerge_model import register_submerge_model
    import transformers
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    root = Path(args.out_dir)
    chunk_size = getattr(args, "engine_request_chunk_size", 0)
    if chunk_size < 0 or chunk_size % args.max_num_seqs:
        raise ValueError("engine_request_chunk_size must be zero or a multiple of max_num_seqs")
    out = root / args.arm
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"refuse to overwrite completed arm: {out / 'summary.json'}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    tasks = args.tasks.split(",")
    workload = build_workload(tokenizer, args.model, tasks, args.n_per_task,
                              args.max_input_tokens, args.max_new_tokens,
                              max_model_len=args.max_model_len,
                              sample_offset=args.sample_offset)
    workload_path = root / "workload.jsonl"
    encoded = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in workload)
    if workload_path.exists() and workload_path.read_text() != encoded:
        raise ValueError("existing workload does not match this protocol")
    workload_path.write_text(encoded)
    workload_sha = hashlib.sha256(encoded.encode()).hexdigest()
    registry = prepare_registry(workload, args.model, root / "registry.json", tokenizer.chat_template)
    protocol = {
        "model": args.model, "architecture": args.architecture,
        "arms": ["full", "continuous", "release"],
        "tasks": tasks, "n_per_task": args.n_per_task,
        "sample_selection": f"{args.split} samples starting at offset {args.sample_offset} in load_longbench order",
        "split": args.split, "sample_offset": args.sample_offset,
        "rK": args.rK, "rV": args.rV,
        "max_input_tokens": args.max_input_tokens, "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len, "max_num_seqs": args.max_num_seqs, "synchronized_prefill_requests": args.max_num_seqs,
        "split": args.split, "sample_offset": args.sample_offset, "rK": args.rK, "rV": args.rV,
        "ignore_eos": not args.allow_eos,
        "decoding": f"greedy, enable_thinking=False, ignore_eos={not args.allow_eos}",
        "output_agreement_threshold": 0.90, "absolute_task_metric_gate": None,
        "scope": "LongBench-derived bounded task-quality pilot; not the full official benchmark",
        "workload_sha256": workload_sha,
    }
    if chunk_size:
        protocol.update({"engine_request_chunk_size": chunk_size,
                         "engine_shutdown": "explicit after each completed chunk; preserve all samples and thresholds"})
    if args.gpu_memory_utilization != 0.85:
        protocol["gpu_memory_utilization"] = args.gpu_memory_utilization
    allocator_env = _cuda_allocator_env()
    if allocator_env:
        protocol["cuda_allocator_env"] = allocator_env
    protocol_path = root / "protocol.json"
    if protocol_path.exists():
        _write_chunk_protocol(protocol_path, protocol, chunk_size)
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    by_id = {row["sample_id"]: row for row in workload}
    records_path = out / "records.jsonl"
    completed = {}
    if records_path.exists():
        for row in map(json.loads, records_path.read_text().splitlines()):
            if row["sample_id"] not in by_id or row["workload_sha256"] != workload_sha:
                raise ValueError("stale or unknown task-quality record")
            completed[row["sample_id"]] = row
    os.environ.update({
        "SUBMERGE_ACTIVE": "0" if args.arm == "full" else "1",
        "SUBMERGE_VALIDATE_NATIVE": "0", "SUBMERGE_MULTI_INDEPENDENT": "1",
        "SUBMERGE_LATENT_POOL": "1" if args.arm == "release" else "0",
        "SUBMERGE_RELEASE_DENSE_REFERENCES": "1" if args.arm == "release" else "0",
        "SUBMERGE_RK": str(args.rK), "SUBMERGE_RV": str(args.rV),
        "SUBMERGE_COHORT_ENABLE": "0", "SUBMERGE_DEBUG_POOL_TENSORS": "0",
        "SUBMERGE_HYBRID_CACHE_AUDIT": "", "SUBMERGE_DEBUG_DIR": "",
        "SUBMERGE_PROMPT_REGISTRY_FILE": str((root / "registry.json").resolve()),
        "SUBMERGE_METADATA_OUT": str((out / "gdn_metadata.jsonl").resolve()),
        "SUBMERGE_CACHE_VIEW_AUDIT": str((out / "cache_views.jsonl").resolve()),
        "SUBMERGE_SHADOW_ARMED_FILE": str((out / "armed.flag").resolve()),
        "SUBMERGE_SHADOW_OUT": str((out / "shadow").resolve()),
        "SUBMERGE_SYNCHRONIZED_PREFILL": str(args.max_num_seqs),
    })
    Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
    configure_vllm_environment(ROOT)
    if args.architecture == "SubmergeTransformersForCausalLM":
        from submerge.eval.vllm_dense_model import register_submerge_dense_model
        register_submerge_dense_model()
    else:
        register_submerge_model()
    options = _quality_llm_options(args)
    options["max_num_seqs"] = args.max_num_seqs
    monitor, finish_memory = _start_memory_monitor(out)
    layers = full_attention_layers_from_config(args.model)
    model_config = json.loads((ROOT / args.model / "config.json").read_text())
    raw_eos = model_config.get("text_config", model_config).get("eos_token_id")
    terminal_token_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    if isinstance(raw_eos, int):
        terminal_token_ids.add(raw_eos)
    elif isinstance(raw_eos, list):
        terminal_token_ids.update(raw_eos)
    engine_batches = 0
    current_engine_prefill_count = 0
    llm = None
    for start in range(0, len(workload), args.max_num_seqs):
        pair = workload[start:start + args.max_num_seqs]
        if len(pair) != args.max_num_seqs:
            raise ValueError("the quality protocol requires a full request batch")
        if all(row["sample_id"] in completed for row in pair):
            continue
        if any(row["sample_id"] in completed for row in pair):
            raise ValueError("partial pair output requires a fresh arm directory")
        if llm is None:
            Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
            llm = LLM(**options)
            Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).touch()
            current_engine_prefill_count = 0
        attempt_dir = out / "shadow" / f"pair_{start:04d}_attempt_0"
        attempt = 1
        while attempt_dir.exists():
            attempt_dir = out / "shadow" / f"pair_{start:04d}_attempt_{attempt}"
            attempt += 1
        metadata_path = out / "gdn_metadata.jsonl"
        metadata_offset = metadata_path.stat().st_size if metadata_path.exists() else 0
        recovery = _quarantine_incomplete_shadow(out, start)
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=row["prompt_token_ids"]) for row in pair],
            SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens,
                           ignore_eos=not args.allow_eos, skip_special_tokens=True), use_tqdm=False)
        if len(outputs) != len(pair):
            raise RuntimeError("quality batch did not return all outputs")
        engine_batches += 1
        current_engine_prefill_count += 1
        decode_step_counts = {row["sample_id"]: _expected_decode_steps(output.outputs[0], terminal_token_ids)
                              for row, output in zip(pair, outputs)}
        wait_started = time.monotonic()
        state_records = _wait_for_shadow_audit(
            out / "shadow", registry, args.arm, layers, args.max_new_tokens,
            current_engine_prefill_count, sample_ids={row["sample_id"] for row in pair},
            output_token_counts={row["sample_id"]: len(output.outputs[0].token_ids)
                                 for row, output in zip(pair, outputs)},
            decode_step_counts=decode_step_counts, batch_size=args.max_num_seqs,
            allow_engine_restart=bool(chunk_size))
        shadow_wait_seconds = time.monotonic() - wait_started
        _collect_pair_shadow(out / "shadow", attempt_dir)
        with metadata_path.open("rb") as handle:
            handle.seek(metadata_offset)
            (attempt_dir / "gdn_metadata.jsonl").write_bytes(handle.read())
        _write_jsonl(out / "raw_outputs.jsonl", [{
            "sample_id": row["sample_id"], "attempt_dir": attempt_dir.name,
            "output_token_ids": list(output.outputs[0].token_ids),
            "finish_reason": output.outputs[0].finish_reason,
            "stop_reason": output.outputs[0].stop_reason,
            "output_text": output.outputs[0].text,
        } for row, output in zip(pair, outputs)])
        state_records = audit_shadow_records(
            attempt_dir, registry, args.arm, layers, args.max_new_tokens,
            current_engine_prefill_count, sample_ids={row["sample_id"] for row in pair},
            output_token_counts={row["sample_id"]: len(output.outputs[0].token_ids)
                                 for row, output in zip(pair, outputs)},
            decode_step_counts=decode_step_counts, batch_size=args.max_num_seqs,
            allow_unregistered_warmup=True, allow_engine_restart=bool(chunk_size))
        new_records = []
        for row, output in zip(pair, outputs):
            if len(output.outputs) != 1 or not 0 <= len(output.outputs[0].token_ids) <= args.max_new_tokens \
                    or output.outputs[0].finish_reason not in ("stop", "length"):
                raise RuntimeError(f"incomplete output for {row['sample_id']}")
            new_records.append({
                "sample_id": row["sample_id"], "task": row["task"], "arm": args.arm,
                "model": args.model, "workload_sha256": workload_sha,
                "prompt_tokens": row["prompt_tokens"],
                "output_tokens": len(output.outputs[0].token_ids),
                "finish_reason": output.outputs[0].finish_reason,
                "cache_decode_steps": decode_step_counts[row["sample_id"]],
                "output_token_ids": list(output.outputs[0].token_ids),
                "output_text": output.outputs[0].text,
                "task_score": score_longbench(row["task"], output.outputs[0].text,
                                               row["answers"], row["all_classes"]),
                "task_metric": row["task_metric"],
            })
        _write_jsonl(records_path, new_records)
        _write_jsonl(out / "state_audit.jsonl", [{
            "pair_start": start, "sample_ids": [row["sample_id"] for row in pair],
            "engine_prefill_count": args.max_num_seqs * engine_batches,
            "current_engine_prefill_count": current_engine_prefill_count,
            "resume_recovery": None if recovery is None else str(recovery),
            "shadow_wait_seconds": shadow_wait_seconds,
            "schedule": _prefill_schedule(attempt_dir),
            "records": state_records}])
        completed.update({row["sample_id"]: row for row in new_records})
        (out / "run_state.json").write_text(json.dumps({
            "status": "task_quality_arm_in_progress", "completed": len(completed),
            "required": len(workload), "next_pair_start": start + args.max_num_seqs}, indent=2) + "\n")
        next_start = start + args.max_num_seqs
        if chunk_size and next_start % chunk_size == 0 and next_start < len(workload) and llm is not None:
            _release_engine(llm, len(completed), next_start, out / "engine_restart_history.jsonl")
            llm = None
    if llm is not None:
        _release_engine(llm, len(completed), len(workload), out / "engine_restart_history.jsonl")
        llm = None
    scores = [completed[row["sample_id"]]["task_score"] for row in workload]
    memory = finish_memory()
    result = {
        "status": "task_quality_arm_complete" if len(completed) == len(workload)
                  else "task_quality_arm_incomplete",
        "arm": args.arm, "model": args.model, "tasks": tasks,
        "n_samples": len(completed), "completion_rate": len(completed) / len(workload),
        "mean_task_score": sum(scores) / len(scores) if scores else None,
        "max_input_tokens": args.max_input_tokens, "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len, "max_num_seqs": args.max_num_seqs, "synchronized_prefill_requests": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "cuda_allocator_env": allocator_env,
        "split": args.split, "sample_offset": args.sample_offset, "rK": args.rK, "rV": args.rV,
        "ignore_eos": not args.allow_eos,
        "workload_sha256": workload_sha,
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "protocol_preregistered": True,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "records_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
        "task_quality_evaluated": True, "physical_memory_saving_claimed": False,
        "gpu_memory_used_mib_max": memory["gpu_memory_used_mib_max"],
        "memory_observation_scope": memory["scope"],
    }
    if chunk_size:
        result["engine_request_chunk_size"] = chunk_size
        history_path = out / "engine_restart_history.jsonl"
        result["engine_restart_history"] = [json.loads(line) for line in history_path.read_text().splitlines()] \
            if history_path.exists() else []
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if result["status"] != "task_quality_arm_complete":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models_local/qwen35-2b-text")
    parser.add_argument("--architecture", default="SubmergeQwen3_5ForCausalLM",
                        choices=("SubmergeQwen3_5ForCausalLM", "SubmergeTransformersForCausalLM"))
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--arm", choices=("full", "continuous", "release"))
    parser.add_argument("--tasks", default="hotpotqa,multifieldqa_en")
    parser.add_argument("--n_per_task", type=int, default=2)
    parser.add_argument("--max_input_tokens", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_model_len", type=int, default=768)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85,
                        help="vLLM memory fraction; values above 0.85 are rejected")
    parser.add_argument("--max_num_seqs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--engine_request_chunk_size", type=int, default=0,
                        help="restart the engine after this many requests; zero preserves the original single engine")
    parser.add_argument("--sample_offset", type=int, default=0)
    parser.add_argument("--split", choices=("development", "evaluation"), default="evaluation")
    parser.add_argument("--rK", type=int, default=96)
    parser.add_argument("--rV", type=int, default=128)
    parser.add_argument("--allow_eos", action="store_true")
    parser.add_argument("--compare_only", action="store_true")
    parser.add_argument("--comparison_out")
    args = parser.parse_args()
    root = Path(args.out_dir)
    if args.compare_only:
        result = compare_quality(root)
        out = Path(args.comparison_out) if args.comparison_out else root / "comparison.json"
        if out.exists():
            raise SystemExit(f"refuse to overwrite quality comparison: {out}")
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["status"] != "task_quality_comparison_complete":
            raise SystemExit(1)
        return
    if args.arm is None:
        raise SystemExit("--arm is required unless --compare_only is used")
    run_arm(args)


if __name__ == "__main__":
    main()
