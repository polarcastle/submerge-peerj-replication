#!/usr/bin/env python
"""convert_fp8_to_bf16.py — 将 Qwen3.5-4B-FP8 离线反量化为纯文本 BF16 权重。

- 只读源目录 ~/models/Qwen3.5-4B-FP8/，不修改其中任何文件；
- 块级 FP8 (F8_E4M3 + weight_scale_inv, 128x128 block) 反量化为 BF16；
- 权重名 model.language_model.X -> model.X；丢弃 model.visual.* 与 mtp.*；
- 输出 config 取 text_config（model_type=qwen3_5_text, architectures=[Qwen3_5ForCausalLM]）；
- 复制 tokenizer 相关文件。

用法: python scripts/convert_fp8_to_bf16.py [--src ...] [--dst ...]
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK = 128


def dequant_block_fp8(w: torch.Tensor, scale_inv: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """W[i,j] = W_fp8[i,j] * scale_inv[i//block, j//block]，含边缘块处理。"""
    r, c = w.shape
    br, bc = scale_inv.shape
    assert br * block >= r and bc * block >= c, f"scale shape {scale_inv.shape} vs weight {w.shape}"
    wf = w.to(torch.float32)
    pr, pc = br * block, bc * block
    if (r, c) != (pr, pc):
        padded = torch.zeros(pr, pc, dtype=torch.float32)
        padded[:r, :c] = wf
        wf = padded
    wf = wf.view(br, block, bc, block) * scale_inv.to(torch.float32)[:, None, :, None]
    return wf.reshape(pr, pc)[:r, :c].to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "models/Qwen3.5-4B-FP8"))
    ap.add_argument("--dst", default="models_local/qwen35-4b-bf16-text")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shard_cache: dict[str, dict[str, torch.Tensor]] = {}

    def load_tensor(name: str) -> torch.Tensor:
        shard = weight_map[name]
        if shard not in shard_cache:
            shard_cache.clear()  # 控制内存：一次只驻留一个分片
            tensors = {}
            with safe_open(str(src / shard), framework="pt") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
            shard_cache[shard] = tensors
        return shard_cache[shard][name]

    out: dict[str, torch.Tensor] = {}
    n_fp8 = n_copy = n_drop = 0
    for name in sorted(weight_map):
        if name.endswith(".weight_scale_inv"):
            continue
        if name.startswith("model.visual.") or name.startswith("mtp."):
            n_drop += 1
            continue
        assert name.startswith("model.language_model."), name
        new_name = "model." + name[len("model.language_model."):]
        w = load_tensor(name)
        scale_name = name[: -len(".weight")] + ".weight_scale_inv"
        if scale_name in weight_map:
            scale = load_tensor(scale_name)
            assert w.dtype == torch.float8_e4m3fn, (name, w.dtype)
            out[new_name] = dequant_block_fp8(w, scale)
            n_fp8 += 1
        else:
            # 未量化张量（norm/conv/A_log/dt_bias/embedding 等）原样保留 dtype
            out[new_name] = w
            n_copy += 1

    # tie_word_embeddings=true：lm_head 与 embed_tokens 共享，无需单独存
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
    print(f"dequantized fp8 tensors: {n_fp8}, copied as-is: {n_copy}, dropped (visual/mtp): {n_drop}")

    # 纯文本 config
    cfg = json.loads((src / "config.json").read_text())
    text_cfg = cfg["text_config"]
    text_cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    text_cfg.pop("quantization_config", None)
    # transformers v5 使用 dtype 字段（旧版为 torch_dtype），两者都写以兼容
    text_cfg["torch_dtype"] = "bfloat16"
    text_cfg["dtype"] = "bfloat16"
    (dst / "config.json").write_text(json.dumps(text_cfg, indent=2, ensure_ascii=False))

    # tokenizer 文件
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "chat_template.jinja", "generation_config.json"]:
        p = src / f
        if p.exists():
            shutil.copy2(p, dst / f)
    print("done ->", dst)


if __name__ == "__main__":
    main()
