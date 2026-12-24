#!/usr/bin/env python
"""check_model.py — 模型加载自检（实验说明书 2.4 节）。

任一断言失败即中止并打印实际值与期望值差异。
产出:
  results/env/env_check.json       驱动/CUDA/torch/transformers 版本、GPU 型号、sm_120 验证
  results/env/config_assert.json   模型 config 关键字段断言结果
  results/env/memory_baseline.json 显存基线与 1K token KV 常数实测

用法: python scripts/check_model.py [--model models_local/qwen35-4b-bf16-text]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

EXPECTED = {
    "num_hidden_layers": 32,
    "full_attention_interval": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "hidden_size": 2560,
    "max_position_embeddings": 262144,
}
EXPECTED_FULL_ATTN = [3, 7, 11, 15, 19, 23, 27, 31]
EXPECTED_KV_BYTES_PER_TOKEN = 2 * 8 * 4 * 256 * 2  # K/V × 8层 × 4KV头 × 256维 × BF16 = 32768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_local/qwen35-4b-bf16-text")
    ap.add_argument("--out", default="results/env")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 1. 环境检查 ----------
    env = {"torch": torch.__version__, "cuda": torch.version.cuda}
    import transformers
    env["transformers"] = transformers.__version__
    env["gpu_name"] = torch.cuda.get_device_name(0)
    env["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    env["gpu_mem_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2**20
    try:
        env["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"]).decode().strip()
    except Exception as e:  # noqa: BLE001
        env["nvidia_smi"] = f"unavailable: {e}"
    assert tuple(env["gpu_capability"]) == (12, 0), f"capability mismatch: {env['gpu_capability']}"
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()
    env["sm120_matmul_norm"] = y.norm().item()
    assert torch.isfinite(y).all(), "sm_120 matmul produced non-finite values"
    del x, y
    torch.cuda.empty_cache()
    env["model_path"] = str(Path(args.model).resolve())
    env["load_path"] = "text-only BF16 (dequantized from FP8, vision/mtp stripped)"
    json.dump(env, open(out / "env_check.json", "w"), indent=2, ensure_ascii=False)
    print("[env]", json.dumps(env, indent=2, ensure_ascii=False))

    # ---------- 2. config 断言 ----------
    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(args.model)
    tc = getattr(cfg, "text_config", cfg)
    diffs = {k: {"actual": getattr(tc, k, None), "expected": v}
             for k, v in EXPECTED.items() if getattr(tc, k, None) != v}
    rope = getattr(tc, "rope_parameters", None) or getattr(tc, "rope_scaling", None) or {}
    prf = rope.get("partial_rotary_factor", getattr(tc, "partial_rotary_factor", None))
    if prf != 0.25:
        diffs["partial_rotary_factor"] = {"actual": prf, "expected": 0.25}
    layer_types = list(getattr(tc, "layer_types", []) or [])
    if layer_types:
        full_attn_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    else:
        itv = tc.full_attention_interval
        full_attn_layers = [l for l in range(tc.num_hidden_layers) if (l + 1) % itv == 0]
    if full_attn_layers != EXPECTED_FULL_ATTN:
        diffs["full_attention_layers"] = {"actual": full_attn_layers, "expected": EXPECTED_FULL_ATTN}
    record = {"expected": EXPECTED, "expected_full_attn_layers": EXPECTED_FULL_ATTN,
              "actual_full_attn_layers": full_attn_layers,
              "layer_types_source": "config.layer_types" if layer_types else "derived_from_interval",
              "rope_parameters": rope, "diffs": diffs}
    json.dump(record, open(out / "config_assert.json", "w"), indent=2, ensure_ascii=False)
    if diffs:
        print("[config] MISMATCH:", json.dumps(diffs, indent=2, ensure_ascii=False))
        sys.exit(1)
    print(f"[config] all assertions passed; full-attention layers = {full_attn_layers}")

    # ---------- 3. 加载模型 + 显存基线 ----------
    from transformers import AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa")
    model.eval()
    torch.cuda.synchronize()
    baseline = {
        "allocated_gib": torch.cuda.memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.memory_reserved() / 2**30,
    }
    print(f"[memory] baseline allocated={baseline['allocated_gib']:.2f} GiB "
          f"reserved={baseline['reserved_gib']:.2f} GiB")
    assert baseline["allocated_gib"] < 10, "权重显存远超预期，检查是否误用 FP32"

    # ---------- 4. KV 常数实测 ----------
    # 主口径：直接对 cache 内 KV 张量字节数求和（精确，不受 kernel workspace 噪声影响）；
    # 参考口径：预热后 1K→2K prefill 的 memory_allocated 差分（允许 kernel workspace 上偏）。
    def prefill(n_tokens: int):
        text = "The quick brown fox jumps over the lazy dog. " * (n_tokens // 9 + 1)
        ids = tok(text, return_tensors="pt").input_ids[:, :n_tokens].to("cuda")
        with torch.inference_mode():
            out_ = model(ids, use_cache=True)
        cache = out_.past_key_values
        del out_, ids
        return cache

    def cache_kv_bytes(cache) -> int:
        total = 0
        for i in full_attn_layers:
            ly = cache.layers[i]
            total += ly.keys.numel() * ly.keys.element_size()
            total += ly.values.numel() * ly.values.element_size()
        return total

    # 预热：吸收 cublas/cudnn workspace 等一次性分配
    warm = prefill(512)
    del warm
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    m0 = torch.cuda.memory_allocated()
    cache1 = prefill(1024)
    torch.cuda.synchronize()
    m1 = torch.cuda.memory_allocated()
    exact_per_token = cache_kv_bytes(cache1) / 1024
    cache2 = prefill(2048)
    torch.cuda.synchronize()
    m2 = torch.cuda.memory_allocated()
    exact_per_token_2k = cache_kv_bytes(cache2) / 2048
    per_token_diff = (m2 - m1) / 1024
    print(f"[kv] exact tensor bytes: {exact_per_token:.0f} B/token (1K), "
          f"{exact_per_token_2k:.0f} B/token (2K); expected {EXPECTED_KV_BYTES_PER_TOKEN}")
    print(f"[kv] memory_allocated differential (2K-1K)/1024 = {per_token_diff:.1f} B/token "
          f"(含 workspace 上偏，仅供参考)")
    assert exact_per_token == EXPECTED_KV_BYTES_PER_TOKEN, \
        f"KV per-token constant mismatch: {exact_per_token}"
    assert exact_per_token_2k == EXPECTED_KV_BYTES_PER_TOKEN
    layer_shapes = {}
    try:
        layers = getattr(cache2, "layers", None)
        if layers is not None:
            for i, ly in enumerate(layers):
                ks = getattr(ly, "keys", None)
                if ks is not None and hasattr(ks, "shape"):
                    layer_shapes[str(i)] = list(ks.shape)
                else:
                    layer_shapes[str(i)] = type(ly).__name__
    except Exception as e:  # noqa: BLE001
        layer_shapes = {"error": str(e)}
    print("[kv] cache layer shapes:", json.dumps(layer_shapes, indent=2))
    baseline.update({
        "kv_bytes_per_token_expected": EXPECTED_KV_BYTES_PER_TOKEN,
        "kv_bytes_per_token_measured_exact": exact_per_token,
        "kv_bytes_per_token_memdiff_reference": per_token_diff,
        "kv_1k_prefill_delta_mib": (m1 - m0) / 2**20,
        "cache_type": type(cache2).__name__,
        "cache_layer_shapes": layer_shapes,
    })
    json.dump(baseline, open(out / "memory_baseline.json", "w"), indent=2, ensure_ascii=False)
    del cache1, cache2
    torch.cuda.empty_cache()
    print("[check_model] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
