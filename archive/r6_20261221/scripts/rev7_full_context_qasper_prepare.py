#!/usr/bin/env python
"""Freeze and precheck the untruncated qasper quality workload without starting an engine."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_vllm_task_quality import _cuda_allocator_env, build_workload
from submerge.eval.datasets import DATASET2PROMPT
from submerge.serving.schema import token_ids_sha256

CONFIG_URL = "https://raw.githubusercontent.com/THUDM/LongBench/main/LongBench/config/dataset2maxlen.json"
PROMPT_URL = "https://raw.githubusercontent.com/THUDM/LongBench/main/LongBench/config/dataset2prompt.json"


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"refuse to overwrite full-context precheck artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def prepare(args) -> dict:
    import transformers

    out = Path(args.out_dir)
    official_config_path = out / "official_dataset2maxlen.json"
    official_prompt_path = out / "official_qasper_prompt.json"
    official_config = json.loads(official_config_path.read_text())
    official_prompt = json.loads(official_prompt_path.read_text())
    official_max_gen = official_config["qasper"]
    if official_max_gen != args.max_new_tokens:
        raise ValueError("generation limit does not match the frozen official qasper configuration")
    utilization = args.gpu_memory_utilization
    if not 0 < utilization <= 0.85:
        raise ValueError("gpu_memory_utilization must be in (0, 0.85]")
    if DATASET2PROMPT["qasper"] != official_prompt["qasper"]:
        raise ValueError("local qasper prompt differs from the frozen official prompt")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    workload = build_workload(tokenizer, args.model, ["qasper"], 200,
                              args.max_input_tokens, args.max_new_tokens,
                              max_model_len=args.max_model_len, sample_offset=0)
    if len(workload) != 200 or len({row["sample_id"] for row in workload}) != 200:
        raise ValueError("full-context qasper requires 200 unique sample IDs")
    prompt_hashes = [token_ids_sha256(row["prompt_token_ids"]) for row in workload]
    if len(set(prompt_hashes)) != 200:
        raise ValueError("full-context qasper requires 200 unique prompts")
    if not all(not row["truncated"] for row in workload):
        raise ValueError("full-context workload contains a truncated prompt")
    if not all(row["generation_limit"] == official_max_gen for row in workload):
        raise ValueError("workload generation limit differs from official config")
    if not all(row["prompt_tokens"] + args.max_new_tokens <= args.max_model_len for row in workload):
        raise ValueError("prompt and generation exceed the model context")
    encoded = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in workload)
    workload_sha = hashlib.sha256(encoded.encode()).hexdigest()
    protocol = {
        "model": args.model, "architecture": args.architecture,
        "arms": ["full", "continuous", "release"], "tasks": ["qasper"], "n_per_task": 200,
        "sample_selection": "evaluation samples starting at offset 0 in load_longbench order",
        "split": "evaluation", "sample_offset": 0, "rK": args.rK, "rV": args.rV,
        "max_input_tokens": args.max_input_tokens, "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len, "max_num_seqs": 1, "synchronized_prefill_requests": 1,
        "ignore_eos": False, "decoding": "greedy, enable_thinking=False, ignore_eos=False",
        "output_agreement_threshold": 0.90, "absolute_task_metric_gate": None,
        "scope": "LongBench-derived bounded task-quality pilot; not the full official benchmark",
        "workload_sha256": workload_sha, "engine_request_chunk_size": args.engine_request_chunk_size,
        "engine_shutdown": "explicit after each completed chunk; preserve all samples and thresholds",
    }
    if utilization != 0.85:
        protocol["gpu_memory_utilization"] = utilization
    allocator_env = _cuda_allocator_env()
    if allocator_env:
        protocol["cuda_allocator_env"] = allocator_env
    protocol_text = json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    lengths = sorted(row["prompt_tokens"] for row in workload)
    result = {
        "status": "full_context_qasper_precheck_pass", "n_samples": 200,
        "unique_sample_ids": 200, "unique_prompts": len(set(prompt_hashes)),
        "all_prompts_untruncated": True, "prompt_token_min": min(lengths),
        "prompt_token_max": max(lengths), "median_prompt_tokens": lengths[len(lengths) // 2],
        "p90_prompt_tokens": lengths[int(0.9 * (len(lengths) - 1))],
        "p95_prompt_tokens": lengths[int(0.95 * (len(lengths) - 1))],
        "over_4096": sum(value > 4096 for value in lengths),
        "over_8192": sum(value > 8192 for value in lengths),
        "over_16384": sum(value > 16384 for value in lengths),
        "max_prompt_plus_generation": max(row["prompt_tokens"] + args.max_new_tokens for row in workload),
        "model_context": args.max_model_len, "official_qasper_max_gen": official_max_gen,
        "official_prompt_template_match": True,
        "historical_local_dataset2maxlen_qasper": sorted({row["official_max_gen"] for row in workload}),
        "official_config_url": CONFIG_URL, "official_prompt_url": PROMPT_URL,
        "official_config_sha256": hashlib.sha256(official_config_path.read_bytes()).hexdigest(),
        "official_prompt_sha256": hashlib.sha256(official_prompt_path.read_bytes()).hexdigest(),
        "official_commit_pin": None,
        "official_commit_note": "content hashes are frozen; public main commit lookup was unavailable during preparation",
        "workload_sha256": workload_sha,
        "protocol_sha256": hashlib.sha256(protocol_text.encode()).hexdigest(),
        "runner_sha256": hashlib.sha256((ROOT / "scripts/rev7_vllm_task_quality.py").read_bytes()).hexdigest(),
        "engine_request_chunk_size": args.engine_request_chunk_size,
        "gpu_memory_utilization": utilization, "cuda_allocator_env": allocator_env,
        "memory_fallback_from": args.memory_fallback_from,
        "memory_warning_mib": 14336, "memory_redline_mib": 16384,
        "scope": "all 200 qasper samples with untruncated prompts and official current 128-token generation cap; Qwen chat-template and vLLM adaptation are not an official leaderboard reproduction",
        "algorithm_rank_or_threshold_tuned": False,
        "physical_memory_saving_claim_allowed": False,
        "production_performance_claim_allowed": False,
        "springer_publication_readiness_claim_allowed": False,
    }
    _write_new(out / "workload.jsonl", encoded)
    _write_new(out / "protocol.json", protocol_text)
    _write_new(out / "workload_precheck.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models_local/qwen25-3b-instruct")
    parser.add_argument("--architecture", default="SubmergeTransformersForCausalLM")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_input_tokens", type=int, default=32768)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max_model_len", type=int, default=32768)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--memory_fallback_from", default=None)
    parser.add_argument("--engine_request_chunk_size", type=int, default=16)
    parser.add_argument("--rK", type=int, default=96)
    parser.add_argument("--rV", type=int, default=128)
    args = parser.parse_args()
    result = prepare(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
