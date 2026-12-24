#!/usr/bin/env python
"""Freeze a CourseQA vLLM registry carrying the precomputed RC-PSM replay plan."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.course_qa_quality import select_quality_cohorts
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.serving.schema import PromptEnvelope
from submerge.workloads.course_qa import chat_token_ids
from scripts.rev7_course_qa_quality import _load_plans


def build_course_workload(model: str, tokenizer, dataset: str, split: str, plan_dir: str,
                          out: Path, *, selection: str = "primary", scenario: str = "same_student_burst",
                          group_size: int | None = None, cohort_ids: set[str] | None = None,
                          max_cohorts: int | None = None, repetitions: int = 1,
                          warmup_requests: int = 1, max_tokens: int = 128,
                          max_model_len: int = 22208, concurrency: int | None = None,
                          gpu_memory_utilization: float = 0.46,
                          allow_test: bool = False) -> dict:
    if split in ("test", "external") and not allow_test:
        raise ValueError("test/external vLLM registry requires --allow_test")
    if repetitions < 1 or warmup_requests < 0 or max_tokens < 2:
        raise ValueError("invalid repetitions, warmup or output budget")
    requests, cohorts, _ = select_quality_cohorts(
        dataset, split, selection=selection, cohort_ids=cohort_ids, max_cohorts=None)
    if scenario == "same_student_burst":
        cohorts = [cohort for cohort in cohorts
                   if cohort["scenario"] in ("same_student_burst", "unpaired_fallback")]
    elif scenario != "any":
        cohorts = [cohort for cohort in cohorts if cohort["scenario"] == scenario]
    if group_size is not None:
        cohorts = [cohort for cohort in cohorts if cohort["group_size"] == group_size]
    if max_cohorts is not None:
        if max_cohorts < 1:
            raise ValueError("max_cohorts must be positive")
        cohorts = cohorts[:max_cohorts]
    if not cohorts:
        raise ValueError("no vLLM CourseQA cohorts selected")
    plans, plan_manifest = _load_plans(plan_dir, split)
    config = json.loads((Path(model) / "config.json").read_text())
    text_config = config.get("text_config", config)
    tokenizer_hash = hashlib.sha256((Path(model) / "tokenizer_config.json").read_bytes()).hexdigest()
    chat_hash = hashlib.sha256(str(getattr(tokenizer, "chat_template", "")).encode()).hexdigest()
    rope_hash = hashlib.sha256(json.dumps(text_config.get("rope_parameters", {}),
                                          sort_keys=True).encode()).hexdigest()
    registrations = []
    workload = []
    seen = set()
    for cohort in cohorts:
        plan = plans[cohort["cohort_id"]]
        master_id = plan["master_request_id"]
        for request_id in cohort["request_ids"]:
            if request_id in seen:
                raise ValueError("a request appears in multiple selected vLLM cohorts")
            seen.add(request_id)
            request = requests[request_id]
            ids = chat_token_ids(tokenizer, request["prompt_text"])
            if len(ids) != request["input_length"] or len(ids) + max_tokens > max_model_len:
                raise ValueError(f"token workload exceeds its frozen bounds: {request_id}")
            envelope = PromptEnvelope(
                request_id=request_id, tenant_id=request["tenant_id"],
                system_scope_id=request["system_scope_id"], model_key=Path(model).name,
                tokenizer_hash=tokenizer_hash, chat_template_hash=chat_hash,
                prompt_token_ids=tuple(ids), rope_config_hash=rope_hash, dtype="bf16")
            mask = plan["members"][request_id]["layer_mask"]
            normalized_mask = None if mask is None else tuple(sorted(
                (int(layer), bool(keep)) for layer, keep in mask.items()))
            registrations.append(RequestRegistration(
                envelope, cohort["cohort_id"], master_id, merge_policy="frozen_rc_psm",
                layer_mask=normalized_mask, plan_sha256=plan_manifest["plans_sha256"]))
            workload.append({"request_id": request_id, "cohort_id": cohort["cohort_id"],
                             "master_request_id": master_id, "split": split,
                             "prompt_token_ids": ids, "prompt_tokens": len(ids)})
    registry = PromptRegistry(registrations)
    if out.exists() or (out.parent / "protocol.json").exists():
        raise FileExistsError("refuse to overwrite an existing CourseQA registry or protocol")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"registrations": [{"envelope": registration.envelope.to_dict(),
                                  "cohort_id": registration.cohort_id,
                                  "master_request_id": registration.master_request_id,
                                  "merge_policy": registration.merge_policy,
                                  "layer_mask": registration.layer_mask,
                                  "plan_sha256": registration.plan_sha256}
                                 for registration in registrations]}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    concurrency = concurrency or max(cohort["group_size"] for cohort in cohorts)
    protocol = {
        "status": "course_qa_serving_protocol_frozen", "model": model,
        "dataset": dataset, "split": split, "selection": selection, "scenario": scenario,
        "n_requests": len(registrations), "cohort_ids": [cohort["cohort_id"] for cohort in cohorts],
        "concurrency": concurrency, "warmup_requests": warmup_requests,
        "repetitions": repetitions, "max_tokens": max_tokens, "ignore_eos": True,
        "max_model_len": max_model_len, "gpu_memory_utilization": gpu_memory_utilization,
        "enable_prefix_caching": False, "enable_chunked_prefill": False,
        "disable_thinking": True, "default_chat_template_kwargs": {"enable_thinking": False},
        "expected_states": warmup_requests + len(registrations) * repetitions,
        "expected_prefill_count": warmup_requests + len(registrations) * repetitions,
        "expected_decode_steps": max_tokens - 1,
        "expected_prompt_token_counts": [row["prompt_tokens"] for row in workload],
        "merge_policy": "frozen_rc_psm", "plan_sha256": plan_manifest["plans_sha256"],
        "eta": 0.15, "basis_transition": True, "partial_layer_fallback": True,
        "arms": ["native", "independent_svd", "cohort"],
        "test_tuning_allowed": False, "task_quality_evaluated_separately": True,
        "dense_release_supported_for_cohort": False,
        "registry_manifest": registry.manifest(),
        "registry_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "smoke_selection": max_cohorts is not None or cohort_ids is not None,
    }
    (out.parent / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    with (out.parent / "workload.jsonl").open("w", encoding="utf-8") as handle:
        for row in workload:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True,
                        choices=("development", "calibration", "validation", "test", "external"))
    parser.add_argument("--plan_dir", required=True)
    parser.add_argument("--out", required=True, help="registry.json path")
    parser.add_argument("--selection", default="primary", choices=("primary", "length_panel", "all_cohorts"))
    parser.add_argument("--scenario", default="same_student_burst")
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--cohort_ids", default=None)
    parser.add_argument("--max_cohorts", type=int, default=None)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup_requests", type=int, default=1)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--max_model_len", type=int, default=22208)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.46)
    parser.add_argument("--allow_test", action="store_true")
    args = parser.parse_args()
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    protocol = build_course_workload(
        args.model, tokenizer, args.dataset, args.split, args.plan_dir, Path(args.out),
        selection=args.selection, scenario=args.scenario, group_size=args.group_size,
        cohort_ids=set(args.cohort_ids.split(",")) if args.cohort_ids else None,
        max_cohorts=args.max_cohorts, repetitions=args.repetitions,
        warmup_requests=args.warmup_requests, max_tokens=args.max_tokens,
        max_model_len=args.max_model_len, concurrency=args.concurrency,
        gpu_memory_utilization=args.gpu_memory_utilization, allow_test=args.allow_test)
    print(json.dumps(protocol, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
