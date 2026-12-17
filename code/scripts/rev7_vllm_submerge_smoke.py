#!/usr/bin/env python
"""Run the explicitly limited single-request vLLM shadow-capture smoke."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import MODEL_PATH, FULL_ATTN_LAYERS
from submerge.eval.vllm_env import configure_vllm_environment
from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
from submerge.eval.vllm_submerge_model import register_submerge_model
from scripts.rev7_vllm_server_bench import GPUMemoryMonitor, _query_gpu_memory_mib


def _llm_options(args) -> dict:
    return {
        "model": args.model, "dtype": "bfloat16", "max_model_len": args.max_model_len,
        "gpu_memory_utilization": 0.85, "enforce_eager": True, "seed": 42,
        "enable_prefix_caching": False, "enable_chunked_prefill": False,
        "hf_overrides": {"architectures": [getattr(args, "architecture", "SubmergeQwen3_5ForCausalLM")]},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--architecture", default="SubmergeQwen3_5ForCausalLM",
                        choices=("SubmergeQwen3_5ForCausalLM", "SubmergeTransformersForCausalLM"))
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--active", action="store_true")
    parser.add_argument("--max_model_len", type=int, default=128)
    parser.add_argument("--max_tokens", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    out = Path(args.out_dir or ("results_rev7/e15_submerge_active" if args.active
                                else "results_rev7/e15_submerge_shadow"))
    out.mkdir(parents=True, exist_ok=True)
    os.environ["SUBMERGE_ACTIVE"] = "1" if args.active else "0"
    os.environ["SUBMERGE_VALIDATE_NATIVE"] = "1" if args.active else "0"
    os.environ["SUBMERGE_DEBUG_DIR"] = str(out / "debug") if args.debug else ""
    os.environ["SUBMERGE_SHADOW_OUT"] = str(out / "shadow")
    armed_flag = out / "armed.flag"
    if armed_flag.exists():
        armed_flag.unlink()
    os.environ["SUBMERGE_SHADOW_ARMED_FILE"] = str(armed_flag)
    result = {
        "status": "submerge_active_smoke_running" if args.active else "submerge_shadow_smoke_running",
        "model": args.model,
        "architecture": args.architecture,
        "shadow_only": True,
        "single_request": True,
        "active_merge_enabled": False,
        "production_compression_enabled": args.active,
        "native_paged_attention_bypassed": args.active,
        "reference_storage_not_freed": True,
        "production_performance_claim_allowed": False,
        "slo_goodput_evaluated": False,
    }
    monitor = None
    started = time.perf_counter()
    try:
        configure_vllm_environment(ROOT)
        import transformers
        from vllm import LLM, SamplingParams
        if args.architecture == "SubmergeTransformersForCausalLM":
            from submerge.eval.vllm_dense_model import register_submerge_dense_model
            register_submerge_dense_model()
        else:
            register_submerge_model()
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Answer with one short sentence: What is KV cache?"}],
            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        monitor = GPUMemoryMonitor()
        monitor.start()
        llm = LLM(**_llm_options(args))
        armed_flag.touch()
        generated = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=args.max_tokens))
        completion = generated[0].outputs[0]
        if not completion.token_ids:
            raise RuntimeError("shadow smoke returned no generated tokens")
        records = []
        for layer in full_attention_layers_from_config(args.model):
            path = out / "shadow" / f"layer_{layer}.json"
            if not path.exists():
                raise RuntimeError(f"missing shadow capture for layer {layer}")
            record = json.loads(path.read_text())
            layer_record = record["layer"]
            if record["status"] != "shadow_capture_recorded" \
                    or not record["shadow_only"] \
                    or record["production_compression_enabled"] is not args.active \
                    or record["native_paged_attention_bypassed"] is not args.active \
                    or record["attention_uses_compressed_reconstruction"] is not args.active \
                    or not record["reference_storage_not_freed"] or record["active_merge_enabled"] \
                    or layer_record["tokens"] <= 0 or layer_record["compressed_bytes"] <= 0 \
                    or layer_record.get("prefill_count") != 1 \
                    or (args.active and (layer_record.get("active_relative_error") is None
                                         or not math.isfinite(layer_record["active_relative_error"])
                                         or layer_record.get("dense_path_relative_error") is None
                                         or not math.isfinite(layer_record["dense_path_relative_error"])
                                         or layer_record["dense_path_relative_error"] > 0.02)):
                raise RuntimeError(f"invalid shadow record for layer {layer}: {record}")
            records.append(record)
        result.update({
            "status": "submerge_active_smoke_pass" if args.active else "submerge_shadow_smoke_pass",
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "generated_token_count": len(completion.token_ids),
            "output_text": completion.text,
            "n_full_attention_layers": len(records),
            "shadow_records": records,
            "notes": (["single-request compressed reconstruction is used for attention",
                       "dense reference storage is retained; no memory saving is claimed",
                       "no cohort merge, stable production throughput or SLO-goodput is evaluated"]
                      if args.active else
                      ["single-request shadow registration and pre-RoPE SVD validation only",
                       "shadow compression is not used for decode; reference dense storage is retained",
                       "no cohort merge, active production compression or SLO-goodput is evaluated"]),
        })
    except Exception as exc:
        result.update({"status": "submerge_active_smoke_failed" if args.active
                       else "submerge_shadow_smoke_failed",
                       "elapsed_ms": (time.perf_counter() - started) * 1000,
                       "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        if monitor is not None:
            result.update(monitor.stop())
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    expected_status = "submerge_active_smoke_pass" if args.active else "submerge_shadow_smoke_pass"
    if result["status"] != expected_status:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
