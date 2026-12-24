import torch

from scripts.convert_fp8_to_bf16 import dequant_block_fp8


def test_fp8_block_dequantization_matches_direct_edge_block_formula():
    weight = torch.tensor([[0.5, 1.0, -1.5], [2.0, -2.5, 3.0], [1.5, 0.25, -0.5]],
                          dtype=torch.float8_e4m3fn)
    scales = torch.tensor([[0.5, 2.0], [1.5, 0.25]], dtype=torch.float32)
    actual = dequant_block_fp8(weight, scales, block=2)
    expected = torch.empty(3, 3)
    for row in range(3):
        for column in range(3):
            expected[row, column] = weight[row, column].float() * scales[row // 2, column // 2]
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected.to(torch.bfloat16))


def test_conversion_config_reads_nested_rope_and_rejects_quantization():
    import pytest
    from scripts.rev7_model_conversion_audit import validate_text_config
    config = {"num_hidden_layers": 32, "num_attention_heads": 16,
              "num_key_value_heads": 4, "head_dim": 256,
              "rope_parameters": {"partial_rotary_factor": 0.25},
              "architectures": ["Qwen3_5ForCausalLM"]}
    assert validate_text_config(config)["partial_rotary_factor"] == 0.25
    nested = dict(config)
    nested["text_config"] = dict(config)
    assert validate_text_config(nested)["head_dim"] == 256
    with pytest.raises(ValueError):
        validate_text_config({**config, "quantization_config": {"dtype": "fp8"}})
