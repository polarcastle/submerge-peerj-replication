#!/usr/bin/env python
"""Read-only audit of the historical Qwen3.5 FP8-to-BF16 text conversion."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from safetensors import safe_open

from scripts.convert_fp8_to_bf16 import dequant_block_fp8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_text_config(config: dict) -> dict:
    config = config.get("text_config", config)
    expected = {"num_hidden_layers": 32, "num_attention_heads": 16,
                "num_key_value_heads": 4, "head_dim": 256}
    actual = {name: config.get(name) for name in expected}
    rope = config.get("rope_parameters", None) or config.get("rope_scaling", None) or {}
    partial = rope.get("partial_rotary_factor", config.get("partial_rotary_factor"))
    actual["partial_rotary_factor"] = partial
    if actual != {**expected, "partial_rotary_factor": 0.25} \
            or config.get("architectures") != ["Qwen3_5ForCausalLM"] \
            or "quantization_config" in config:
        raise ValueError("converted text-model configuration mismatch")
    return actual


def audit_conversion(source: Path, destination: Path, sample_count: int = 8) -> dict:
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    target_path = destination / "model.safetensors"
    expected_names = {"model." + name[len("model.language_model."):]
                      for name in weight_map if name.startswith("model.language_model.")
                      and not name.endswith(".weight_scale_inv")}
    with safe_open(str(target_path), framework="pt") as handle:
        actual_names = set(handle.keys())
    if actual_names != expected_names:
        raise ValueError("converted tensor-name set differs from the source text scope")
    quantized = sorted(name for name in weight_map
                       if name[:-len(".weight")] + ".weight_scale_inv" in weight_map)
    if sample_count < 1 or sample_count > len(quantized):
        raise ValueError("invalid conversion sample count")
    selected = [quantized[min(len(quantized) - 1, i * len(quantized) // sample_count)]
                for i in range(sample_count)]
    checks = []
    for position, name in enumerate(selected):
        with safe_open(str(source / weight_map[name]), framework="pt") as handle:
            weight = handle.get_tensor(name)
            scale_name = name[:-len(".weight")] + ".weight_scale_inv"
            scale_name = name[:-len(".weight")] + ".weight_scale_inv"
        with safe_open(str(source / weight_map[scale_name]), framework="pt") as handle:
            scale = handle.get_tensor(scale_name)
        with safe_open(str(target_path), framework="pt") as handle:
            actual = handle.get_tensor("model." + name[len("model.language_model."):])
        expected = dequant_block_fp8(weight, scale)
        if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
            raise ValueError(f"converted tensor shape or dtype mismatch: {name}")
        equal = torch.equal(actual, expected)
        checks.append({"position": position, "source_tensor": name,
                       "shape": list(actual.shape), "dtype": str(actual.dtype),
                       "torch_equal": equal,
                       "max_absolute_difference": float((actual.float() - expected.float()).abs().max())})
    config = json.loads((destination / "config.json").read_text())
    actual_config = validate_text_config(config)
    return {
        "status": "model_conversion_audit_pass" if all(row["torch_equal"] for row in checks)
            else "model_conversion_audit_fail",
        "source": str(source), "destination": str(destination),
        "source_index_sha256": sha256(index_path),
        "converted_model_sha256": sha256(target_path),
        "source_weight_map_entries": len(weight_map),
        "converted_text_tensors": len(actual_names),
        "quantized_tensors": len(quantized),
        "deterministic_sample_positions": [row["position"] for row in checks],
        "sampled_tensor_checks": checks,
        "config": actual_config,
        "conversion_script_sha256": sha256(ROOT / "scripts/convert_fp8_to_bf16.py"),
        "source_files_modified": False,
        "official_bf16_checkpoint_comparison": "unavailable in the frozen environment; no FP8/BF16 output-equivalence claim",
        "cross_model_generalization_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--sample_count", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refuse to overwrite model-conversion audit")
    result = audit_conversion(Path(args.source), Path(args.destination), args.sample_count)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "model_conversion_audit_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
