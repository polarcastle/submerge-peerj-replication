#!/usr/bin/env python
"""Generate the matched monolithic independent-SVD reference for PD decode."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_vllm_server_bench import (GPUMemoryMonitor, _prompts,
                                            _query_gpu_memory_mib)


def run(model: str, out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite compressed reference: {out}")
    out.mkdir(parents=True)
    os.environ.update({
        "PYTORCH_NO_CUDA_MEMORY_CACHING": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "SUBMERGE_ACTIVE": "1", "SUBMERGE_VALIDATE_NATIVE": "0",
        "SUBMERGE_MULTI_INDEPENDENT": "1", "SUBMERGE_LATENT_POOL": "1",
        "SUBMERGE_RELEASE_DENSE_REFERENCES": "1", "SUBMERGE_RK": "96",
        "SUBMERGE_RV": "128", "SUBMERGE_SHADOW_OUT": str((out / "shadow").resolve()),
        "SUBMERGE_CACHE_VIEW_AUDIT": str((out / "cache_views.jsonl").resolve()),
        "SUBMERGE_PHYSICAL_CACHE_AUDIT": str((out / "physical_cache.jsonl").resolve()),
        "SUBMERGE_PD_EXPORT_DIR": str((out / "export").resolve()),
        "SUBMERGE_SHADOW_ARMED_FILE": str((out / "armed.flag").resolve()),
    })
    Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
    monitor = GPUMemoryMonitor()
    monitor.start()
    result = {"status": "independent_svd_reference_running", "model": model,
              "rank_k": 96, "rank_v": 128, "dense_reference_released": True}
    try:
        import transformers
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from submerge.eval.vllm_env import configure_vllm_environment
        from submerge.eval.vllm_submerge_model import (register_submerge_model,
                                                       submerge_architecture)
        configure_vllm_environment(ROOT)
        register_submerge_model()
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
        prompt = _prompts("classroom", 1)[0]
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True)
        if hasattr(token_ids, "input_ids"):
            token_ids = token_ids.input_ids
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], (list, tuple)):
            token_ids = token_ids[0]
        token_ids = [int(token) for token in token_ids]
        if len(token_ids) != 1444:
            raise ValueError(f"unexpected prompt length: {len(token_ids)}")
        started = time.perf_counter()
        llm = LLM(model=model, dtype="bfloat16", kv_cache_dtype="auto",
                  max_model_len=1536, gpu_memory_utilization=0.45,
                  kv_cache_memory_bytes=268435456, max_num_seqs=1,
                  enforce_eager=True, enable_prefix_caching=False,
                  enable_chunked_prefill=False,
                  hf_overrides={"architectures": [submerge_architecture(model)]})
        Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).touch()
        output = llm.generate([TokensPrompt(prompt_token_ids=token_ids)],
            SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))[0]
        generated = list(output.outputs[0].token_ids)
        record = {"request_id": "measurement_00_000", "status": "ok",
                  "prompt_tokens": len(token_ids), "output_token_ids": generated,
                  "output_text": output.outputs[0].text}
        (out / "records.jsonl").write_text(json.dumps(record) + "\n")
        shadows = [json.loads(path.read_text())
                   for path in sorted((out / "shadow").glob("block_*/layer_*.json"))]
        checks = {
            "eight_output_tokens": len(generated) == 8,
            "eight_full_attention_layers": len(shadows) == 8,
            "latent_backing_bound": all(row["latent_backing_bound"] for row in shadows),
            "dense_reference_released": all(not row["reference_storage_not_freed"]
                                            for row in shadows),
            "compressed_attention": all(row["attention_uses_compressed_reconstruction"]
                                        for row in shadows),
            "single_monolithic_prefill": all(row["layer"]["prefill_count"] == 1
                                             for row in shadows),
        }
        result.update({"status": "independent_svd_reference_pass" if all(checks.values())
                       else "independent_svd_reference_failed",
                       "prompt_sha256": hashlib.sha256(
                           json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest(),
                       "prompt_tokens": len(token_ids), "output_token_ids": generated,
                       "elapsed_ms": (time.perf_counter() - started) * 1000,
                       "checks": checks})
    except Exception as exc:
        result.update({"status": "independent_svd_reference_failed",
                       "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        result.update(monitor.stop())
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != "independent_svd_reference_pass":
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/msi/models/Qwen3.5-4B-FP8")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    run(args.model, Path(args.out_dir))


if __name__ == "__main__":
    main()
