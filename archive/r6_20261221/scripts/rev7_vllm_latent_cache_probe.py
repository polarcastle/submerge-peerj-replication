#!/usr/bin/env python
"""Validate latent config construction and raw-cache binding without a GPU allocation."""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import CONFIGS, FULL_ATTN_LAYERS, MODEL_PATH
from submerge.eval.vllm_latent_cache import bind_latent_backing, compressed_layer_config
from submerge.eval.vllm_request_state import RequestStateStore


def main() -> None:
    import argparse
    import torch
    import vllm
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.kv_cache_interface import AttentionSpec

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--out", default="results_rev7/e15_submerge_latent_binding/config_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite latent config audit: {out}")
    model_config = json.loads((Path(args.model) / "config.json").read_text())
    text_config = model_config.get("text_config", model_config)
    if text_config.get("head_dim") != 256 or text_config.get("num_key_value_heads") != 4 \
            or text_config.get("layer_types", []).count("full_attention") != len(FULL_ATTN_LAYERS):
        raise ValueError("latent cache probe requires the frozen Qwen3.5-4B configuration")
    r_k = CONFIGS["B"]["rK"]
    r_v = CONFIGS["B"]["rV"]
    dense_spec = AttentionSpec(block_size=16, dcp_sharded=False, num_kv_heads=4,
                               head_size=256, dtype=torch.bfloat16)
    manager = Attention.get_kv_cache_config.__globals__["FullAttentionManager"]
    native_config = manager.layer_config(dense_spec)
    latent_config = compressed_layer_config(native_config, r_k, r_v)
    if not latent_config.spec.has_layer_views or latent_config.spec.num_states != dense_spec.num_states:
        raise ValueError("latent config changed view or token-count semantics")
    store = RequestStateStore(3, 4, 256, rK=r_k, rV=r_v)
    attention = SimpleNamespace(_submerge_latent_spec=latent_config.spec,
                                _submerge_state_store=store)
    raw = torch.empty(4 * latent_config.spec.page_size_bytes, dtype=torch.uint8)
    backing = bind_latent_backing(attention, raw)
    state = store.begin_prefill(
        1, [1, 2, 3], torch.randn(3, 4, 256, dtype=torch.bfloat16),
        torch.randn(3, 4, 256, dtype=torch.bfloat16), torch.arange(3).repeat(3, 1),
        block_ids=(1,))
    if backing.k_cache.data_ptr() != raw.data_ptr() or state.compressor.reconstruct()[0].shape != (4, 3, 256):
        raise ValueError("raw latent binding or short-rank reconstruction failed")
    sources = ["submerge/eval/vllm_latent_cache.py", "submerge/eval/latent_backing.py",
               "submerge/compress/svd_compressor.py", "submerge/eval/vllm_submerge_model.py"]
    result = {
        "status": "latent_config_and_synthetic_binding_pass",
        "vllm": vllm.__version__,
        "native_manager": manager.__name__,
        "dense_page_size_bytes": dense_spec.page_size_bytes,
        "latent_page_size_bytes": latent_config.spec.page_size_bytes,
        "latent_over_dense_page_bytes": latent_config.spec.page_size_bytes / dense_spec.page_size_bytes,
        "has_layer_views": latent_config.spec.has_layer_views,
        "dense_num_states": dense_spec.num_states,
        "latent_num_states": latent_config.spec.num_states,
        "raw_backing_shared": True,
        "short_actual_rank_preserved": True,
        "reference_storage_not_freed": state.reference_retained,
        "cohort_supported": False,
        "engine_pool_binding_evaluated": False,
        "cuda_allocation_probe_executed": False,
        "physical_memory_saving_claimed": False,
        "source_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                          for path in sources},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
