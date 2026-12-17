import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.rev7_prepare_text_model import prepare_text_model
from submerge.eval.vllm_latent_cache import full_attention_layers_from_config


def test_prepare_text_model_drops_visual_and_keeps_text_values(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    text = torch.randn(2, 3, dtype=torch.bfloat16)
    visual = torch.randn(2, 3, dtype=torch.bfloat16)
    save_file({"model.layers.0.self_attn.qkv_proj.weight": text,
               "model.visual.encoder.weight": visual,
               "mtp.future.weight": visual.clone()}, str(src / "model.safetensors"),
              metadata={"format": "pt"})
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in (
            "model.layers.0.self_attn.qkv_proj.weight", "model.visual.encoder.weight",
            "mtp.future.weight")}}))
    (src / "config.json").write_text(json.dumps({"text_config": {
        "model_type": "qwen3_5_text", "layer_types": ["linear_attention", "full_attention"],
        "rope_parameters": {"partial_rotary_factor": 0.25}}}))
    dst = tmp_path / "text"
    manifest = prepare_text_model(src, dst, tmp_path / "manifest.json")
    with safe_open(dst / "model.safetensors", framework="pt") as handle:
        assert list(handle.keys()) == ["model.layers.0.self_attn.qkv_proj.weight"]
        torch.testing.assert_close(handle.get_tensor("model.layers.0.self_attn.qkv_proj.weight"), text)
    assert manifest["n_kept_tensors"] == 1
    assert manifest["n_dropped_tensors"] == 2
    assert manifest["original_unchanged"] is True
    assert full_attention_layers_from_config(dst) == [1]
    with safe_open(src / "model.safetensors", framework="pt") as handle:
        assert len(handle.keys()) == 3
