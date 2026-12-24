#!/usr/bin/env python
"""Compare local KIVI-style quantization with the official public tensor implementation."""
import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

import torch

from submerge.baselines.kivi import dequantize_grouped, quantize_grouped

OFFICIAL_COMMIT = "876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference_repo", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    repository = Path(args.reference_repo)
    commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    if commit != OFFICIAL_COMMIT:
        raise ValueError(f"official KIVI commit differs: {commit}")
    if "MIT License" not in (repository / "LICENSE").read_text():
        raise ValueError("official KIVI license was not confirmed as MIT")
    path = repository / "models/utils_quant.py"
    spec = importlib.util.spec_from_file_location("kivi_official_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(42)
    key = torch.randn(1, 8, 16, dtype=torch.float32)
    value = torch.randn(1, 8, 16, dtype=torch.float32)
    official_key = module.AsymGroupedQuantizerByChannel.apply(key.clone(), None, 2, 8)
    official_value = module.AsymGroupedQuantizer.apply(value.clone(), None, 2, 4)
    local_key = dequantize_grouped(quantize_grouped(key, axis=1, group_size=8, bits=2))
    local_value = dequantize_grouped(quantize_grouped(value, axis=2, group_size=4, bits=2))
    rows = []
    for name, official, local, packed in (
            ("key_per_channel", official_key, local_key, quantize_grouped(key, axis=1, group_size=8, bits=2)),
            ("value_per_token", official_value, local_value, quantize_grouped(value, axis=2, group_size=4, bits=2))):
        difference = (official - local).abs()
        rows.append({"tensor": name, "shape": list(key.shape), "bits": 2,
                     "max_abs_difference": difference.max().item(),
                     "mean_abs_difference": difference.mean().item(),
                     "finite": torch.isfinite(difference).all().item(),
                     "local_packed_bytes": packed.num_bytes(),
                     "local_parameter_dtype": str(packed.scales.dtype),
                     "difference_source": "local scale/zero and reconstructed output follow the BF16 storage protocol"})
    result = {"status": "kivi_reference_comparison_complete",
              "official_repository": "https://github.com/jy-yuan/KIVI",
              "official_commit": commit, "official_license": "MIT", "rows": rows,
              "scope": "CPU tensor-level numerical comparison; not official Qwen3.5 compatibility, kernel equivalence or performance evidence"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
