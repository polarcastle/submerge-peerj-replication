import pytest
import torch

from submerge.compress.svd_compressor import SVDCompressor
from submerge.eval.latent_backing import LatentBacking


@pytest.fixture(autouse=True)
def _preserve_torch_rng():
    state = torch.get_rng_state()
    yield
    torch.set_rng_state(state)


def _pooled(block_ids, *, rank_k=4, rank_v=6, block_size=4):
    backing = LatentBacking(torch.empty(8 * block_size * 2 * (rank_k + rank_v) * 2,
                                        dtype=torch.uint8),
                            block_size=block_size, num_heads=2, rank_k=rank_k, rank_v=rank_v)
    return backing.writer(block_ids), backing


def test_pooled_latents_match_standard_compressor_with_scattered_blocks():
    torch.manual_seed(7)
    key = torch.randn(2, 10, 8, dtype=torch.bfloat16)
    value = torch.randn(2, 10, 8, dtype=torch.bfloat16)
    reference = SVDCompressor(3, 2, 8, 4, 6)
    reference.compress_prefill(key, value)
    store, backing = _pooled([5, 1, 7, 3])
    pooled = SVDCompressor(3, 2, 8, 4, 6, latent_store=store)
    pooled.compress_prefill(key, value)
    for _ in range(3):
        new_key = torch.randn(2, 1, 8, dtype=torch.bfloat16)
        new_value = torch.randn(2, 1, 8, dtype=torch.bfloat16)
        reference.update_decode(new_key, new_value)
        pooled.update_decode(new_key, new_value)
    reference_k, reference_v = reference.reconstruct()
    pooled_k, pooled_v = pooled.reconstruct()
    torch.testing.assert_close(pooled_k, reference_k, rtol=0, atol=0)
    torch.testing.assert_close(pooled_v, reference_v, rtol=0, atol=0)
    assert pooled.Z_K is None and pooled.Z_V is None
    assert pooled.num_bytes() == reference.num_bytes()
    assert store.logical_bytes() < backing.logical_view_bytes
    assert backing.k_cache.data_ptr() != backing.v_cache.data_ptr()


def test_pooled_latents_allow_block_table_growth_and_reject_invalid_blocks():
    store, _ = _pooled([3], block_size=2)
    compressor = SVDCompressor(3, 2, 8, 4, 6, latent_store=store)
    compressor.compress_prefill(torch.randn(2, 2, 8, dtype=torch.bfloat16),
                                torch.randn(2, 2, 8, dtype=torch.bfloat16))
    store.set_block_ids([3, 6])
    compressor.update_decode(torch.randn(2, 1, 8, dtype=torch.bfloat16),
                             torch.randn(2, 1, 8, dtype=torch.bfloat16))
    compressor.update_decode(torch.randn(2, 1, 8, dtype=torch.bfloat16),
                             torch.randn(2, 1, 8, dtype=torch.bfloat16))
    assert compressor.reconstruct()[0].shape == (2, 4, 8)
    with pytest.raises(ValueError, match="does not cover"):
        compressor.update_decode(torch.randn(2, 1, 8, dtype=torch.bfloat16),
                                 torch.randn(2, 1, 8, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="outside"):
        store.set_block_ids([8])
    with pytest.raises(RuntimeError, match="overwrite"):
        store.write_prefill(torch.randn(2, 1, 4, dtype=torch.bfloat16),
                            torch.randn(2, 1, 6, dtype=torch.bfloat16))


def test_pooled_latent_backing_rejects_unsupported_modes():
    raw = torch.empty(4 * 2 * 2 * 10 * 2, dtype=torch.uint8)
    backing = LatentBacking(raw, block_size=4, num_heads=2, rank_k=4, rank_v=6)
    assert backing.k_cache.data_ptr() == raw.data_ptr()
    assert backing.v_cache.data_ptr() == raw.data_ptr() + 4 * 2 * 2 * 4 * 2
    with pytest.raises(NotImplementedError, match="quantized"):
        SVDCompressor(3, 2, 8, 4, 6, quant_bits=8,
                      latent_store=backing.writer([0]))
    with pytest.raises(ValueError, match="smaller than one"):
        LatentBacking(torch.empty(2, dtype=torch.uint8), block_size=4,
                      num_heads=2, rank_k=4, rank_v=6)


def test_native_cache_view_supports_strided_kv_layout():
    view = torch.zeros(4, 4, 2, 10, dtype=torch.bfloat16).transpose(1, 2)
    assert not view.is_contiguous()
    backing = LatentBacking(view, block_size=4, num_heads=2, rank_k=4, rank_v=6)
    store = backing.writer([3, 1])
    key = torch.randn(2, 6, 4, dtype=torch.bfloat16)
    value = torch.randn(2, 6, 6, dtype=torch.bfloat16)
    store.write_prefill(key, value)
    actual_k, actual_v = store.reconstruct()
    torch.testing.assert_close(actual_k, key, rtol=0, atol=0)
    torch.testing.assert_close(actual_v, value, rtol=0, atol=0)
    assert store.logical_bytes() == 6 * 2 * (4 + 6) * 2
    assert backing.k_cache.data_ptr() != backing.v_cache.data_ptr()
