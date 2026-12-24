import json

import torch

from submerge.eval.latent_backing import LatentBacking
from submerge.eval.pd_compressed_state import (bundle_producer_layers,
    compare_latent_directories, decode_state, encode_state, install_consumer_payload,
    read_consumer_layer, write_latent_layer, write_producer_layer)
from submerge.eval.vllm_request_state import RequestStateStore


def test_compressed_payload_round_trip_and_tamper_detection(tmp_path):
    metadata = {"prompt_token_ids": [2, 3, 4], "prompt_tokens": 3}
    tensors = {"key_basis": torch.randn(4, 8, 3).bfloat16(),
               "delta_factor": torch.randn(5, 2).float(),
               "residual_rows": torch.tensor([0, 7, 9], dtype=torch.int32)}
    payload = encode_state(metadata, tensors)
    decoded, restored = decode_state(payload)
    assert decoded["prompt_tokens"] == 3
    assert torch.equal(restored["key_basis"], tensors["key_basis"])
    assert torch.equal(restored["delta_factor"], tensors["delta_factor"])
    assert restored["residual_rows"].dtype == torch.int32
    assert torch.equal(restored["residual_rows"], tensors["residual_rows"])
    damaged = bytearray(payload)
    damaged[-1] ^= 1
    try:
        decode_state(bytes(damaged))
    except ValueError as exc:
        assert "integrity" in str(exc)
    else:
        raise AssertionError("tampered payload was accepted")


def test_remote_latent_state_recovers_without_dense_reference(tmp_path, monkeypatch):
    torch.manual_seed(7)
    heads, dim, tokens = 2, 8, 3
    producer_backing = LatentBacking(torch.empty(2, heads, 4, 5, dtype=torch.bfloat16),
        block_size=4, num_heads=heads, rank_k=2, rank_v=3)
    producer = RequestStateStore(0, heads, dim, rK=2, rV=3,
        latent_backing=producer_backing, retain_reference=False)
    key = torch.randn(tokens, heads, dim).bfloat16()
    value = torch.randn(tokens, heads, dim).bfloat16()
    positions = torch.arange(tokens)
    state = producer.begin_prefill(0, [11, 12, 13], key, value, positions, block_ids=[0])
    state.prompt_token_ids = (11, 12, 13, 14)
    write_producer_layer(str(tmp_path / "export"), 0, state.prompt_token_ids,
                         state.compressor)
    write_latent_layer(str(tmp_path / "producer_latent"), 0, [11, 12, 13], state.compressor)
    payload = bundle_producer_layers(str(tmp_path / "export"))
    bundle_header, _ = decode_state(payload)
    assert bundle_header["trailing_tokens_on_consumer"] == 1
    assert bundle_header["prompt_token_ids"] == [11, 12, 13]
    destination = tmp_path / "consumer" / "state.pdstate"
    receipt = install_consumer_payload(str(destination), payload)
    assert receipt["payload_bytes"] == len(payload)
    consumer_backing = LatentBacking(torch.empty(2, heads, 4, 5, dtype=torch.bfloat16),
        block_size=4, num_heads=heads, rank_k=2, rank_v=3)
    consumer_backing.k_cache.copy_(producer_backing.k_cache)
    consumer_backing.v_cache.copy_(producer_backing.v_cache)
    consumer = RequestStateStore(0, heads, dim, rK=2, rV=3,
        latent_backing=consumer_backing, retain_reference=False)
    monkeypatch.setenv("SUBMERGE_PD_IMPORT_FILE", str(destination))
    monkeypatch.setenv("SUBMERGE_PD_POSITION_ROWS", "3")
    imported = consumer.begin_remote_decode(0, torch.tensor([[3], [3], [3]]), block_ids=[0])
    assert imported.prefill_index == 0
    assert consumer.prefill_count == 0
    assert not imported.reference_retained
    expected_k, expected_v = state.compressor.reconstruct()
    actual_k, actual_v = imported.compressor.reconstruct()
    assert torch.equal(actual_k, expected_k)
    assert torch.equal(actual_v, expected_v)
    write_latent_layer(str(tmp_path / "consumer_latent"), 0, [11, 12, 13],
                       imported.compressor)
    assert compare_latent_directories(str(tmp_path / "producer_latent"),
        str(tmp_path / "consumer_latent"))["status"] == "latent_transfer_exact"
    consumer.append_decode(0, key[:1], value[:1], torch.tensor([[3]]), block_ids=[0])
    assert imported.rope_positions.shape == (3, 4)
    header, imported_tensors = read_consumer_layer(str(destination), 0, "cpu")
    assert header["prompt_tokens"] == tokens
    assert torch.equal(imported_tensors["key_basis"], state.compressor.key_basis.cpu())


def test_packed_cohort_release_requires_explicit_cohort_protocol(monkeypatch):
    from submerge.eval.vllm_latent_cache import validate_pooled_protocol
    monkeypatch.setenv("SUBMERGE_PD_PACKED_COHORT", "1")
    monkeypatch.setenv("SUBMERGE_RELEASE_DENSE_REFERENCES", "1")
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_COHORT_ENABLE", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "0")
    monkeypatch.setenv("SUBMERGE_LATENT_POOL", "0")
    validate_pooled_protocol()
    monkeypatch.setenv("SUBMERGE_COHORT_ENABLE", "0")
    try:
        validate_pooled_protocol()
    except RuntimeError as exc:
        assert "packed cohort" in str(exc)
    else:
        raise AssertionError("packed cohort without cohort mode was accepted")


def test_conditional_qwen35_checkpoint_selects_matching_wrapper(tmp_path):
    from submerge.eval.vllm_submerge_model import submerge_architecture
    (tmp_path / "config.json").write_text(json.dumps(
        {"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    assert submerge_architecture(str(tmp_path)) == "SubmergeQwen3_5ForConditionalGeneration"
    (tmp_path / "config.json").write_text(json.dumps(
        {"architectures": ["Qwen3_5ForCausalLM"]}))
    assert submerge_architecture(str(tmp_path)) == "SubmergeQwen3_5ForCausalLM"
