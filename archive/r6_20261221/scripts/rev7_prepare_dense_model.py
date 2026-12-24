#!/usr/bin/env python
"""Verify a downloaded dense instruction model before any GPU experiment."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _tensor_dtypes(path: Path) -> list[str]:
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        if header_size <= 0 or header_size > 100_000_000:
            raise ValueError(f"invalid safetensors header: {path}")
        header = json.loads(handle.read(header_size))
    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    if not tensors:
        raise ValueError(f"safetensors contains no tensors: {path}")
    return sorted({value["dtype"] for value in tensors.values()})


def prepare_model(model: Path, protocol: dict) -> dict:
    config = json.loads((model / "config.json").read_text())
    config = config.get("text_config", config)
    for key in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads"):
        if config.get(key) != protocol[key]:
            raise ValueError(f"model configuration differs for {key}: {config.get(key)}")
    if config.get("architectures") != [protocol["architecture"]]:
        raise ValueError(f"unsupported model architecture: {config.get('architectures')}")
    if config.get("torch_dtype") != protocol["dtype"]:
        raise ValueError(f"model dtype differs: {config.get('torch_dtype')}")
    if config.get("use_sliding_window", False) or "layer_types" in config:
        raise ValueError("this protocol requires dense non-sliding full-attention layers")
    hidden_size = config["hidden_size"]
    if hidden_size % config["num_attention_heads"] \
            or hidden_size // config["num_attention_heads"] != protocol["head_dim"]:
        raise ValueError("model head_dim differs from the frozen protocol")
    weight_files = []
    for name, expected in protocol["expected_weight_files"].items():
        path = model / name
        if not path.is_file() or path.stat().st_size != expected["size"]:
            raise ValueError(f"missing or wrong-sized weight file: {name}")
        digest = _sha256(path)
        if digest != expected["sha256"]:
            raise ValueError(f"weight SHA-256 mismatch: {name}: {digest}")
        dtypes = _tensor_dtypes(path)
        if dtypes != ["BF16"]:
            raise ValueError(f"non-BF16 tensors in {name}: {dtypes}")
        weight_files.append({"name": name, "size": expected["size"],
                             "sha256": digest, "dtypes": dtypes})
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (model / name).is_file():
            raise ValueError(f"missing tokenizer file: {name}")
    return {
        "status": "dense_model_preparation_pass", "model": str(model),
        "source_repo": protocol["source_repo"], "source_revision": protocol["source_revision"],
        "model_role": protocol["model_role"],
        "full_attention_layers": list(range(config["num_hidden_layers"])),
        "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"], "head_dim": protocol["head_dim"],
        "dtype": protocol["dtype"], "weight_files": weight_files,
        "weight_sha256_verified": True,
        "config_sha256": _sha256(model / "config.json"),
        "tokenizer_config_sha256": _sha256(model / "tokenizer_config.json"),
        "task_quality_evaluated": False, "production_performance_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite model preparation: {out}")
    protocol = json.loads(Path(args.protocol).read_text())
    result = prepare_model(Path(args.model), protocol)
    result["protocol_sha256"] = _sha256(Path(args.protocol))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "model", "source_revision", "full_attention_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "weight_sha256_verified")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
