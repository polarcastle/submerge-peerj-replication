#!/usr/bin/env python
"""Compare retained and latent-backed tensor captures without assuming a cause."""
import argparse
import json
import re
from pathlib import Path

import torch


def _difference(a, b):
    if a is None or b is None:
        return {"present": a is not None and b is not None}
    if a.shape != b.shape:
        return {"present": True, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    absolute = (a.float() - b.float()).abs().max().item() if a.numel() else 0.0
    relative = ((a.float() - b.float()).norm()
                / b.float().norm().clamp_min(1e-12)).item() if a.numel() else 0.0
    return {"present": True, "exact": torch.equal(a, b),
            "max_absolute": absolute, "relative": relative}


def _capture_key(path: Path):
    match = re.fullmatch(r"layer_(\d+)_block_(\d+)_generation_(\d+)(?:_step_(\d+))?.*\.pt", path.name)
    if match is None:
        raise ValueError(f"unrecognized pool tensor capture: {path.name}")
    layer, block, generation, step = match.groups()
    return int(layer), int(block), int(generation), int(step or 127)


def _capture_map(directory: Path):
    grouped = {}
    for path in directory.glob("layer_*_block_*_generation_*.pt"):
        grouped.setdefault(_capture_key(path), []).append(path)
    result = {}
    for key, paths in grouped.items():
        def observed_prefill(path):
            match = re.search(r"_observed_prefill_(\d+)", path.name)
            return int(match.group(1)) if match else 1
        result[key] = min(paths, key=lambda path: (observed_prefill(path), path.name))
    return result


def compare_dirs(retained: Path, pooled: Path, *, allow_released_reference: bool = False) -> dict:
    records = []
    pooled_captures = _capture_map(pooled)
    for source in sorted(retained.glob("layer_*_block_*_generation_*.pt"), key=_capture_key):
        other = pooled_captures.get(_capture_key(source))
        if other is None:
            raise FileNotFoundError(f"missing pooled tensor capture for {source.name}")
        a = torch.load(source, map_location="cpu", weights_only=True)
        b = torch.load(other, map_location="cpu", weights_only=True)
        if allow_released_reference and (b["reference_k"] is not None or b["reference_v"] is not None):
            raise ValueError("pooled dense references were not released")
        fields = ("reference_k", "reference_v", "key_basis", "value_basis", "latent_k", "latent_v")
        records.append({
            "file": source.name,
            "pooled_file": other.name,
            **{name: _difference(a[name], b[name]) if not allow_released_reference
               or not name.startswith("reference_") else {
                   "present": a[name] is not None, "pooled_released": b[name] is None,
                   "comparison_excluded": True}
               for name in fields}
        })
    if not records:
        raise ValueError("no tensor captures found")
    max_relative = max(field.get("relative", 0.0) for row in records for field in row.values()
                       if isinstance(field, dict))
    exact = all(field.get("exact", False) for row in records for field in row.values()
                if isinstance(field, dict) and not field.get("comparison_excluded", False))
    return {
        "status": "pool_tensor_consistency_pass" if exact else "pool_tensor_difference_detected",
        "n_captures": len(records),
        "max_relative_difference": max_relative,
        "dense_reference_released": allow_released_reference,
        "records": records,
        "scope": "pooled dense references released; bases and latent K/V compared, token outputs required separately"
            if allow_released_reference else
            "retained and pooled captures with dense references retained; not task-quality certification",
        "physical_memory_saving_claimed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retained", required=True)
    parser.add_argument("--pooled", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow_released_reference", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite tensor comparison: {out}")
    result = compare_dirs(Path(args.retained), Path(args.pooled),
                          allow_released_reference=args.allow_released_reference)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
