#!/usr/bin/env python
"""Audit every native/compressed validation step from the single-request smoke."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.vllm_latent_cache import full_attention_layers_from_config
from submerge.constants import FULL_ATTN_LAYERS


def consistency_audit(summary: dict, full_attention_layers=None) -> dict:
    expected_layers = set(FULL_ATTN_LAYERS if full_attention_layers is None else full_attention_layers)
    if summary.get("status") != "submerge_active_smoke_pass":
        raise ValueError("active smoke has not passed")
    records = summary.get("shadow_records", [])
    if {row["layer"]["layer_idx"] for row in records} != expected_layers:
        raise ValueError("active smoke does not contain exactly the full-attention layers")
    steps = []
    for record in records:
        layer = record["layer"]
        if not record.get("production_compression_enabled") \
                or not record.get("attention_uses_compressed_reconstruction") \
                or not record.get("native_paged_attention_bypassed") \
                or not record.get("reference_storage_not_freed") \
                or record.get("active_merge_enabled"):
            raise ValueError(f"invalid active protocol for layer {layer['layer_idx']}")
        history = layer.get("validation_history", [])
        if layer.get("prefill_count") != 1:
            raise ValueError(f"unexpected request boundary for layer {layer['layer_idx']}")
        if len(history) != layer["decode_steps"] + 1:
            raise ValueError(f"incomplete validation history for layer {layer['layer_idx']}")
        if layer["tokens"] != history[0]["cached_tokens"] + layer["decode_steps"]:
            raise ValueError(f"inconsistent request token count for layer {layer['layer_idx']}")
        for index, step in enumerate(history):
            if step["decode_step"] != index:
                raise ValueError(f"non-consecutive decode history for layer {layer['layer_idx']}")
            for field in ("dense_path_relative_error", "active_relative_error",
                          "rope_key_relative_error", "native_value_relative_error"):
                if not math.isfinite(step[field]) or step[field] < 0:
                    raise ValueError(f"invalid {field} for layer {layer['layer_idx']}")
            steps.append(step)
    dense = max(step["dense_path_relative_error"] for step in steps)
    rope = max(step["rope_key_relative_error"] for step in steps)
    native_value = max(step["native_value_relative_error"] for step in steps)
    if dense > 0.02 or rope > 1e-6 or native_value > 1e-6:
        raise ValueError(f"native consistency failed: dense={dense}, rope={rope}, value={native_value}")
    compressed = sum(row["layer"]["compressed_bytes"] for row in records)
    reference = sum(row["layer"]["dense_reference_bytes"] for row in records)
    return {
        "status": "single_request_native_consistency_pass",
        "n_layers": len(records),
        "n_validation_steps": len(steps),
        "dense_native_tolerance": 0.02,
        "rope_and_value_tolerance": 1e-6,
        "max_dense_path_relative_error": dense,
        "max_rope_key_relative_error": rope,
        "max_native_value_relative_error": native_value,
        "final_active_relative_error_by_layer": {
            str(row["layer"]["layer_idx"]): row["layer"]["active_relative_error"]
            for row in records
        },
        "logical_compressed_bytes": compressed,
        "dense_reference_bytes": reference,
        "logical_compressed_over_dense": compressed / reference,
        "dense_reference_retained": True,
        "active_merge_enabled": False,
        "memory_saving_claim_allowed": False,
        "task_quality_claim_allowed": False,
        "production_performance_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results_rev7/e15_submerge_active/summary.json")
    parser.add_argument("--out", default="results_rev7/e15_submerge_active/consistency_audit.json")
    args = parser.parse_args()
    source = Path(args.summary)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing audit: {out}")
    raw = source.read_bytes()
    summary = json.loads(raw)
    model = summary.get("model")
    layers = full_attention_layers_from_config(model) \
        if model and (ROOT / model / "config.json").is_file() else None
    result = consistency_audit(summary, full_attention_layers=layers)
    result["source_summary"] = str(source)
    result["source_summary_sha256"] = hashlib.sha256(raw).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
