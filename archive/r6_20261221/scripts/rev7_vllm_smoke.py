#!/usr/bin/env python
"""用真实 vLLM 加载 Qwen3.5-4B 并生成，验证生产栈基线。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import MODEL_PATH
from scripts.rev7_vllm_server_bench import GPUMemoryMonitor, _query_gpu_memory_mib


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--out", default="results_rev7/e15_vllm_smoke/summary.json")
    parser.add_argument("--max_model_len", type=int, default=128)
    parser.add_argument("--max_tokens", type=int, default=4)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--enforce_eager", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = {
        "status": "production_stack_smoke_running",
        "model": args.model, "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens, "enforce_eager": args.enforce_eager,
        "production_performance_claim_allowed": False,
        "submerge_cache_hook_validated": False,
    }
    monitor = None
    try:
        import torch
        import transformers
        import vllm
        from submerge.eval.vllm_env import configure_vllm_environment
        configure_vllm_environment(ROOT)
        from vllm import LLM, SamplingParams
        monitor = GPUMemoryMonitor()
        monitor.start()

        result.update({"vllm": vllm.__version__, "torch": torch.__version__,
                       "transformers": transformers.__version__, "cuda": torch.version.cuda,
                       "gpu": torch.cuda.get_device_name(0),
                       "capability": list(torch.cuda.get_device_capability(0))})
        from vllm.model_executor.models import ModelRegistry
        config = json.loads((ROOT / args.model / "config.json").read_text())
        text_config = config.get("text_config", config)
        architectures = text_config.get("architectures", [])
        supported = ModelRegistry.get_supported_archs()
        supported_exact = {arch: arch in supported for arch in architectures}
        result.update({"model_type": text_config.get("model_type"),
                       "architectures": architectures,
                       "architecture_supported": supported_exact})
        if not architectures or not all(supported_exact.values()):
            raise RuntimeError(f"vLLM architecture registry rejected: {supported_exact}")
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Answer with one short sentence: What is KV cache?"}],
            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  enforce_eager=args.enforce_eager, seed=42)
        outputs = llm.generate([prompt], SamplingParams(temperature=0.0, n=1,
                                                       max_tokens=args.max_tokens))
        completion = outputs[0].outputs[0]
        text = completion.text
        if not completion.token_ids:
            raise RuntimeError("vLLM returned zero generated tokens")
        result.update({
            "status": "production_stack_smoke_pass",
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "generated_token_count": len(completion.token_ids),
            "output_text": text,
            "peak_mem_mib": None,
            "parent_process_peak_mem_mib": torch.cuda.max_memory_allocated() / 2**20,
            "notes": ["offline vLLM Python API smoke, not a networked continuous-serving benchmark",
                      "whole-card memory is sampled with nvidia-smi; parent-process allocation is not engine memory",
                      "SubMerge cache hooks and production performance remain unvalidated"],
        })
    except Exception as exc:
        result.update({"status": "production_stack_smoke_failed",
                       "elapsed_ms": (time.perf_counter() - started) * 1000,
                       "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        if monitor is not None:
            result.update(monitor.stop())
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != "production_stack_smoke_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
