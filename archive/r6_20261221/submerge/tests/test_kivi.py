import pytest
import torch
from transformers import PreTrainedConfig

from submerge.baselines.kivi import (KIVICompressor, dequantize_grouped, pack_codes,
                                     quantize_grouped, unpack_codes)
from submerge.cache.submerge_cache import CompressedKVLayer, SubMergeCache


@pytest.fixture(autouse=True)
def _preserve_torch_rng():
    with torch.random.fork_rng():
        yield


def _naive_grouped(x, axis, group_size, bits):
    moved = x.float().movedim(axis, -1)
    output = torch.empty_like(moved)
    for start in range(0, moved.shape[-1], group_size):
        group = moved[..., start:start + group_size]
        minimum = group.min(dim=-1, keepdim=True).values
        maximum = group.max(dim=-1, keepdim=True).values
        scale = (maximum - minimum) / (2 ** bits - 1)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.round((group - minimum) / scale).clamp(0, 2 ** bits - 1)
        output[..., start:start + group_size] = q * scale.bfloat16().float() + minimum.bfloat16().float()
    return output.movedim(-1, axis).to(x.dtype)


@pytest.mark.parametrize("bits", [2, 4])
def test_pack_unpack_with_tail(bits):
    values = torch.arange(19, dtype=torch.uint8) % (2 ** bits)
    codes = pack_codes(values, bits)
    assert codes.dtype == torch.uint8
    assert codes.numel() == (values.numel() * bits + 7) // 8
    assert torch.equal(unpack_codes(codes, bits, values.numel()), values)


@pytest.mark.parametrize("axis", [1, 2])
def test_grouped_quantization_matches_naive_reference(axis):
    torch.manual_seed(42)
    x = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    value = quantize_grouped(x, axis=axis, group_size=4, bits=2)
    actual = dequantize_grouped(value)
    expected = _naive_grouped(x, axis, 4, 2)
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert torch.equal(actual, expected)
    expected_lead = (2, 8, 2) if axis == 1 else (2, 5, 2)
    assert tuple(value.scales.shape) == expected_lead
    expected_codes = 32 if axis == 1 else 20
    assert value.codes.numel() == expected_codes
    n_parameters = 2 * 8 * 2 if axis == 1 else 2 * 5 * 2
    assert value.num_bytes() == expected_codes + 2 * n_parameters * 2


def test_constant_groups_and_invalid_configuration():
    x = torch.full((1, 5, 8), 3.14, dtype=torch.bfloat16)
    value = quantize_grouped(x, axis=1, group_size=4, bits=2)
    assert torch.isfinite(dequantize_grouped(value).float()).all()
    assert torch.equal(dequantize_grouped(value), x)
    with pytest.raises(ValueError, match="multiple"):
        KIVICompressor(0, 2, 8, residual_length=6, group_size=4)


def test_compressor_prefill_decode_and_actual_bytes():
    torch.manual_seed(7)
    H, T, d = 2, 70, 16
    K = torch.randn(H, T, d, dtype=torch.bfloat16)
    V = torch.randn(H, T, d, dtype=torch.bfloat16)
    comp = KIVICompressor(3, H, d, bits=2, group_size=4, residual_length=8)
    comp.compress_prefill(K, V)
    assert comp.n_tokens == T
    assert comp.key_blocks[0].original_length == 64
    assert comp.value_blocks[0].original_shape[1] == 62
    K_rec, V_rec = comp.reconstruct()
    assert K_rec.shape == V_rec.shape == (H, T, d)
    assert torch.equal(K_rec[:, -6:], K[:, -6:])
    assert torch.equal(V_rec[:, -8:], V[:, -8:])
    initial_bytes = comp.num_bytes()
    assert initial_bytes == sum(comp.bytes_breakdown().values())
    assert initial_bytes < (K.numel() + V.numel()) * K.element_size()
    k_new = torch.randn(H, 10, d, dtype=torch.bfloat16)
    v_new = torch.randn(H, 10, d, dtype=torch.bfloat16)
    comp.update_decode(k_new, v_new)
    K_rec, V_rec = comp.reconstruct()
    assert comp.n_tokens == 80
    assert [block.original_length for block in comp.key_blocks] == [64, 8, 8]
    assert sum(block.original_shape[1] for block in comp.value_blocks) == 72
    assert comp.recent_k.shape[1] == 0 and comp.recent_v.shape[1] == 8
    assert K_rec.shape == V_rec.shape == (H, 80, d)
    assert torch.equal(V_rec[:, -8:], v_new[:, -8:])
    assert comp.num_bytes() == sum(comp.bytes_breakdown().values())


def test_kivi_cache_layer_uses_common_pre_rope_interface():
    config = PreTrainedConfig(num_key_value_heads=2, head_dim=16, num_hidden_layers=1)
    config.layer_types = ["full_attention"]
    cache = SubMergeCache(config, [0], mode="kivi", kivi_group_size=4,
                          kivi_residual_length=8, kivi_bits=2)
    layer = cache.layers[0]
    assert isinstance(layer, CompressedKVLayer)
    K = torch.randn(1, 2, 12, 16, dtype=torch.bfloat16)
    V = torch.randn(1, 2, 12, 16, dtype=torch.bfloat16)
    layer.update(K, V)
    layer.update(K[:, :, :1], V[:, :, :1])
    K_rec, V_rec = layer.reconstruct()
    assert K_rec.shape == V_rec.shape == (1, 2, 13, 16)
    assert cache.get_seq_length() == 13
    assert cache.num_bytes() == layer.num_bytes() > 0
    assert cache.kv_equiv_bytes_per_token() == cache.num_bytes() / 13
