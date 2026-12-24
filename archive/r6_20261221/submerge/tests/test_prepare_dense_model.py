import hashlib
import json
import struct

import pytest

from scripts.rev7_prepare_dense_model import prepare_model


def _model(tmp_path):
    header = json.dumps({"weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    payload = struct.pack("<Q", len(header)) + header + b"\x00\x00"
    (tmp_path / "model.safetensors").write_bytes(payload)
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Qwen2ForCausalLM"], "torch_dtype": "bfloat16",
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "hidden_size": 512, "use_sliding_window": False}))
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    return {"source_repo": "source/model", "source_revision": "revision",
            "model_role": "instruction-tuned", "architecture": "Qwen2ForCausalLM",
            "dtype": "bfloat16", "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 128,
            "expected_weight_files": {"model.safetensors": {
                "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}}


def test_prepare_model_verifies_config_weights_and_bf16(tmp_path):
    result = prepare_model(tmp_path, _model(tmp_path))
    assert result["status"] == "dense_model_preparation_pass"
    assert result["full_attention_layers"] == [0, 1]
    assert result["weight_files"][0]["dtypes"] == ["BF16"]
    assert result["weight_sha256_verified"] is True


def test_prepare_model_rejects_weight_or_architecture_mismatch(tmp_path):
    protocol = _model(tmp_path)
    protocol["expected_weight_files"]["model.safetensors"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_model(tmp_path, protocol)
    protocol = _model(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["layer_types"] = ["full_attention"] * 2
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="dense non-sliding"):
        prepare_model(tmp_path, protocol)
