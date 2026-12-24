#!/usr/bin/env python
"""Audit the actual vLLM cache interface without claiming physical memory savings."""
import argparse
import dataclasses
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import CONFIGS, FULL_ATTN_LAYERS, MODEL_PATH


def audit_interface(model: str, block_size: int) -> dict:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    import torch
    import vllm
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.kv_cache_interface import AttentionSpec

    config = json.loads((Path(model) / "config.json").read_text())
    text_config = config.get("text_config", config)
    head_dim = text_config["head_dim"]
    num_kv_heads = text_config["num_key_value_heads"]
    if text_config["layer_types"].count("full_attention") != len(FULL_ATTN_LAYERS):
        raise ValueError("model full-attention layer count differs from the frozen model contract")
    r_k = CONFIGS["B"]["rK"]
    r_v = CONFIGS["B"]["rV"]
    dense = AttentionSpec(block_size=block_size, dcp_sharded=False,
                          num_kv_heads=num_kv_heads, head_size=head_dim,
                          dtype=torch.bfloat16)
    latent = dataclasses.replace(dense, head_size=r_k, head_size_v=r_v)
    ratio = latent.page_size_bytes / dense.page_size_bytes
    if dense.num_states != latent.num_states or latent.tokens_per_state != 1:
        raise ValueError("compressed spec must preserve token coverage")
    expected_ratio = (r_k + r_v) / (2 * head_dim)
    if ratio != expected_ratio:
        raise ValueError("compressed spec ratio differs from latent rank accounting")
    engine_fields = {field.name for field in dataclasses.fields(EngineArgs)}
    required_controls = {"gpu_memory_utilization", "kv_cache_memory_bytes"}
    if not required_controls <= engine_fields:
        raise ValueError("required explicit KV memory controls are unavailable")
    config_source = inspect.getsource(Attention.get_kv_cache_config)
    binding_source = inspect.getsource(Attention.bind_kv_cache)
    if "AttentionSpec(" not in config_source or "self.kv_cache = kv_cache" not in binding_source:
        raise ValueError("native dense config/binding assumptions are not confirmed")
    model_source = (ROOT / "submerge/eval/vllm_submerge_model.py").read_text()
    overrides = {
        "get_kv_cache_config": "get_kv_cache_config" in model_source,
        "bind_kv_cache": "bind_kv_cache" in model_source,
    }
    if any(overrides.values()):
        binding_description = "custom latent config/binding; see cache_views.jsonl"
        current_findings = [
            "SubMerge overrides native cache configuration or binding; inspect actual cache views.",
            "The legacy unmodified dense-pool description is superseded for latent-pool runs.",
        ]
    else:
        binding_description = "self.kv_cache = kv_cache"
        current_findings = [
            "Current SubMerge patches attention execution but not native cache configuration or binding.",
            "Native vLLM therefore continues to construct and reserve dense K/V cache storage.",
        ]
    basis_bytes = num_kv_heads * head_dim * (r_k + r_v) * 2
    return {
        "status": "interface_audit_pass_no_physical_saving_claimed",
        "model": model,
        "vllm": vllm.__version__,
        "attention_class": f"{Attention.__module__}.{Attention.__name__}",
        "native_cache_config_override_present": overrides["get_kv_cache_config"],
        "native_cache_binding_override_present": overrides["bind_kv_cache"],
        "native_cache_override_requires_view_audit": any(overrides.values()),
        "native_binding": binding_description,
        "engine_memory_controls": sorted(required_controls),
        "spec_comparison": {
            "block_size": block_size,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "rank_k": r_k,
            "rank_v": r_v,
            "dtype": "bf16",
            "tokens_per_state": latent.tokens_per_state,
            "dense_num_states": dense.num_states,
            "latent_num_states": latent.num_states,
            "dense_page_size_bytes": dense.page_size_bytes,
            "latent_page_size_bytes": latent.page_size_bytes,
            "latent_over_dense_page_bytes": ratio,
            "per_request_key_value_basis_bytes_per_layer_excluded": basis_bytes,
            "cohort_master_and_correction_storage_excluded": True,
        },
        "findings": current_findings + [
            "A smaller AttentionSpec can describe latent K/V pages while preserving token coverage.",
            "Changing page_size_bytes alone is not a backing-store implementation or a physical saving.",
            "Releasing Python dense references alone cannot release the native reserved KV pool.",
            "Whole-card peaks at fixed gpu_memory_utilization do not prove method-attributable savings.",
        ],
        "required_next_gates": [
            "Bind latent K/V and per-request bases to an explicit physical backing layout.",
            "Verify scheduler token coverage, block reuse and request isolation under compressed specs.",
            "Measure process allocated/reserved and whole-card memory against the same native pool budget.",
            "Check output quality, isolation and no-OOM behavior after native dense references are released.",
            "Evaluate cohort basis/correction storage separately from per-token latent page compression.",
        ],
        "source_sha256": {
            "submerge/eval/vllm_submerge_model.py": hashlib.sha256(model_source.encode()).hexdigest(),
            "Attention.get_kv_cache_config": hashlib.sha256(config_source.encode()).hexdigest(),
            "Attention.bind_kv_cache": hashlib.sha256(binding_source.encode()).hexdigest(),
        },
        "cuda_allocation_probe_executed": False,
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--out", default="results_rev7/e15_submerge_cache_interface/interface_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing interface audit: {out}")
    result = audit_interface(args.model, args.block_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
