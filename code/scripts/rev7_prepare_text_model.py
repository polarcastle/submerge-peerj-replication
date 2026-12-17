#!/usr/bin/env python
"""Prepare a text-only BF16 Qwen3.5 model without changing the original weights."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetensors import safe_open
from safetensors.torch import save_file

from submerge.eval.vllm_latent_cache import full_attention_layers_from_config

_DROP_PREFIXES = ("model.visual.", "visual.", "mtp.")


def prepare_text_model(src: Path, dst: Path, manifest_path: Path) -> dict:
    if (dst / "config.json").exists() or list(dst.glob("*.safetensors")):
        raise FileExistsError(f"refuse to overwrite an existing text model: {dst}")
    if manifest_path.exists():
        raise FileExistsError(f"refuse to overwrite text-model manifest: {manifest_path}")
    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        weight_map = {name: "model.safetensors" for name in safe_open(
            src / "model.safetensors", framework="pt").keys()}
    kept = {name: shard for name, shard in weight_map.items()
            if not name.startswith(_DROP_PREFIXES)}
    dropped = sorted(set(weight_map) - set(kept))
    if not kept or not dropped:
        raise ValueError("text-only conversion requires both text and non-text source keys")
    tensors = {}
    for shard in sorted(set(kept.values())):
        with safe_open(src / shard, framework="pt") as handle:
            for name, filename in kept.items():
                if filename == shard:
                    tensors[name] = handle.get_tensor(name)
    dst.mkdir(parents=True, exist_ok=True)
    weight_path = dst / "model.safetensors"
    save_file(tensors, str(weight_path), metadata={"format": "pt"})
    config = json.loads((src / "config.json").read_text())
    text_config = config.get("text_config", config)
    text_config["architectures"] = ["Qwen3_5ForCausalLM"]
    text_config["model_type"] = "qwen3_5_text"
    text_config["dtype"] = "bfloat16"
    text_config["torch_dtype"] = "bfloat16"
    text_config.pop("quantization_config", None)
    (dst / "config.json").write_text(json.dumps(text_config, ensure_ascii=False, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                 "chat_template.jinja", "generation_config.json", "LICENSE", "README.md"):
        source = src / name
        if source.is_file():
            shutil.copy2(source, dst / name)
    new_index = {"metadata": {"total_size": weight_path.stat().st_size},
                 "weight_map": {name: weight_path.name for name in kept}}
    (dst / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2) + "\n")
    manifest = {
        "status": "text_only_bf16_model_prepared",
        "source": str(src),
        "destination": str(dst),
        "dropped_prefixes": list(_DROP_PREFIXES),
        "n_kept_tensors": len(kept),
        "n_dropped_tensors": len(dropped),
        "weight_bytes_total": weight_path.stat().st_size,
        "weight_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
        "source_config_sha256": hashlib.sha256((src / "config.json").read_bytes()).hexdigest(),
        "filtered_config_sha256": hashlib.sha256((dst / "config.json").read_bytes()).hexdigest(),
        "full_attention_layers": full_attention_layers_from_config(dst),
        "original_unchanged": True,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="models_local/qwen35-2b")
    parser.add_argument("--dst", default="models_local/qwen35-2b-text")
    parser.add_argument("--manifest", default="results_rev7/env/model_text_filter_2b.json")
    args = parser.parse_args()
    result = prepare_text_model(Path(args.src), Path(args.dst), Path(args.manifest))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
