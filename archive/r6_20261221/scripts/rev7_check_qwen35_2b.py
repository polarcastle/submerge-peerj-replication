#!/usr/bin/env python
"""Verify Qwen3.5-2B text configuration, tokenizer and local BF16 weight files."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.vllm_latent_cache import full_attention_layers_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models_local/qwen35-2b")
    parser.add_argument("--out", default="results_rev7/env/model_config_2b_check.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite 2B model check: {out}")
    model = Path(args.model)
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    text_config = config.get("text_config", config)
    expected = {
        "num_hidden_layers": 24, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 256,
    }
    for key, value in expected.items():
        if text_config.get(key) != value:
            raise ValueError(f"2B model configuration mismatch: {key}={text_config.get(key)}")
    layers = full_attention_layers_from_config(model)
    if layers != [3, 7, 11, 15, 19, 23] \
            or text_config["layer_types"].count("full_attention") != 6 \
            or text_config["rope_parameters"]["partial_rotary_factor"] != 0.25:
        raise ValueError("unexpected 2B full-attention or rotary configuration")
    weight_files = sorted(model.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError("2B safetensors weights are not fully downloaded")
    from safetensors import safe_open
    dtypes = set()
    for path in weight_files:
        with safe_open(path, framework="pt") as handle:
            dtypes.update(str(handle.get_slice(name).get_dtype()) for name in handle.keys())
    if not any("BF16" in dtype for dtype in dtypes):
        raise ValueError(f"2B weights do not contain BF16 tensors: {dtypes}")
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    document = ("The city reservoir stores water for the town. "
                "The report describes rainfall, pipes, treatment, and annual usage. ") * 8
    prompt = (f"Summarize the report in one sentence.\n\nReport:\n{document}\n\n"
              "Question 0: What is the main topic?")
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True)
    if hasattr(token_ids, "input_ids"):
        token_ids = token_ids.input_ids
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], (list, tuple)):
        token_ids = token_ids[0]
    if len(token_ids) != 212:
        raise ValueError(f"unexpected 2B prompt length: {len(token_ids)}")
    result = {
        "status": "model_config_2b_check_pass",
        "model": str(model),
        "source": "Qwen/Qwen3.5-2B",
        "download_endpoint": "https://hf-mirror.com",
        "num_hidden_layers": text_config["num_hidden_layers"],
        "full_attention_layers": layers,
        "num_attention_heads": text_config["num_attention_heads"],
        "num_key_value_heads": text_config["num_key_value_heads"],
        "head_dim": text_config["head_dim"],
        "partial_rotary_factor": text_config["rope_parameters"]["partial_rotary_factor"],
        "kv_bytes_per_token": len(layers) * 2 * text_config["num_key_value_heads"]
            * text_config["head_dim"] * 2,
        "weight_files": [path.name for path in weight_files],
        "weight_bytes_total": sum(path.stat().st_size for path in weight_files),
        "weight_dtypes": sorted(dtypes),
        "prompt_tokens_with_thinking_disabled": len(token_ids),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "tokenizer_config_sha256": hashlib.sha256((model / "tokenizer_config.json").read_bytes()).hexdigest(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
