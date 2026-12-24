from types import SimpleNamespace
import json
import sys

import pytest
import torch

from submerge.eval.vllm_latent_cache import (bind_latent_backing, full_attention_layers_from_config,
                                             install_physical_cache_audit,
                                             record_cache_layout, record_cache_view,
                                             record_hybrid_cache_view, validate_pooled_protocol,
                                             _PHYSICAL_POOLS)
from submerge.eval.vllm_request_state import RequestStateStore


def test_latent_binding_shares_raw_pool_with_request_state():
    spec = SimpleNamespace(block_size=4, num_kv_heads=2, head_size=4,
                           head_size_v=6, dtype=torch.bfloat16)
    store = RequestStateStore(3, 2, 8, rK=4, rV=6)
    attention = SimpleNamespace(_submerge_latent_spec=spec,
                                _submerge_state_store=store)
    raw = torch.empty(8 * 4 * 2 * (4 + 6) * 2, dtype=torch.uint8)
    backing = bind_latent_backing(attention, raw)
    assert backing.k_cache.data_ptr() == raw.data_ptr()
    assert attention.kv_cache is raw
    assert store.latent_backing is backing
    state = store.begin_prefill(
        5, [1, 2, 3], torch.randn(3, 2, 8, dtype=torch.bfloat16),
        torch.randn(3, 2, 8, dtype=torch.bfloat16), torch.arange(3).repeat(3, 1),
        block_ids=(5, 1))
    assert state.compressor.latent_store is not None
    assert state.compressor.Z_K is None and state.compressor.Z_V is None
    assert state.compressor.reconstruct()[0].shape == (2, 3, 8)
    store.append_decode(5, torch.randn(1, 2, 8, dtype=torch.bfloat16),
                        torch.randn(1, 2, 8, dtype=torch.bfloat16),
                        torch.full((3, 1), 3), block_ids=(5, 1))
    assert state.compressor.reconstruct()[0].shape == (2, 4, 8)


def test_latent_binding_requires_a_configured_spec():
    with pytest.raises(RuntimeError, match="not installed"):
        bind_latent_backing(SimpleNamespace(), torch.empty(128, dtype=torch.uint8))


def test_latent_pool_rejects_native_validation_and_cohort(monkeypatch):
    monkeypatch.setenv("SUBMERGE_LATENT_POOL", "1")
    monkeypatch.setenv("SUBMERGE_ACTIVE", "1")
    monkeypatch.setenv("SUBMERGE_MULTI_INDEPENDENT", "1")
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "1")
    with pytest.raises(RuntimeError, match="forbids native"):
        validate_pooled_protocol()
    monkeypatch.setenv("SUBMERGE_VALIDATE_NATIVE", "0")
    monkeypatch.setenv("SUBMERGE_COHORT_ENABLE", "1")
    with pytest.raises(NotImplementedError, match="cohort"):
        validate_pooled_protocol()
    monkeypatch.delenv("SUBMERGE_LATENT_POOL")
    validate_pooled_protocol()


def test_released_reference_store_supports_decode_without_dense_history():
    store = RequestStateStore(3, 2, 8, rK=4, rV=6, retain_reference=False)
    state = store.begin_prefill(4, [1, 2, 3], torch.randn(3, 2, 8, dtype=torch.bfloat16),
                                torch.randn(3, 2, 8, dtype=torch.bfloat16),
                                torch.arange(3).repeat(3, 1))
    store.append_decode(4, torch.randn(1, 2, 8, dtype=torch.bfloat16),
                        torch.randn(1, 2, 8, dtype=torch.bfloat16),
                        torch.full((3, 1), 3))
    assert state.reference_k is None and state.reference_v is None
    assert state.compressor.reconstruct()[0].shape == (2, 4, 8)
    record = store.manifest()[0]
    assert record["dense_reference_bytes"] == 0
    assert record["reference_storage_not_freed"] is False


def test_hybrid_cache_audit_records_actual_strided_addresses(tmp_path, monkeypatch):
    output = tmp_path / "hybrid.jsonl"
    monkeypatch.setenv("SUBMERGE_HYBRID_CACHE_AUDIT", str(output))
    raw = torch.zeros(8 * 4 * 2 * 32, dtype=torch.uint8).view(8, 4, 2, 32)
    state = raw[:, 0, :, :]
    record_hybrid_cache_view(1, raw, (state,))
    record = json.loads(output.read_text())
    assert record["layer_kind"] == "linear_attention"
    assert record["raw"]["storage_bytes"] == raw.untyped_storage().nbytes()
    assert record["states"][0]["data_ptr"] == state.data_ptr()
    assert record["states"][0]["span_bytes"] == 7 * 256 + 32 + 31 + 1
    assert record["states"][0]["logical_bytes"] == state.numel() * state.element_size()


def test_cache_layout_audit_flattens_worker_groups(tmp_path, monkeypatch):
    output = tmp_path / "layout.jsonl"
    monkeypatch.setenv("SUBMERGE_HYBRID_CACHE_AUDIT", str(output))
    record_cache_layout("config", [[SimpleNamespace(kernel_block_size=320)],
                                 SimpleNamespace(kernel_block_size=None)])
    record = json.loads(output.read_text())
    assert record["kernel_block_sizes"] == [320, None]


def test_model_specific_full_attention_layer_discovery(tmp_path):
    cases = {
        "qwen35-2b": (24, [3, 7, 11, 15, 19, 23]),
        "qwen35-4b": (32, [3, 7, 11, 15, 19, 23, 27, 31]),
    }
    for name, (num_layers, expected) in cases.items():
        layer_types = ["linear_attention"] * num_layers
        for index in expected:
            layer_types[index] = "full_attention"
        model = tmp_path / name
        model.mkdir()
        (model / "config.json").write_text(json.dumps({
            "text_config": {
                "num_hidden_layers": num_layers,
                "layer_types": layer_types,
            }
        }))
        assert full_attention_layers_from_config(model) == expected


def test_cache_view_records_virtual_storage_and_pointer(tmp_path, monkeypatch):
    output = tmp_path / "cache.jsonl"
    monkeypatch.setenv("SUBMERGE_CACHE_VIEW_AUDIT", str(output))
    raw = torch.zeros(2, 2, 4, 256, dtype=torch.bfloat16)
    attention = SimpleNamespace(_submerge_state_store=SimpleNamespace(layer_idx=3))
    record_cache_view(attention, raw)
    record = json.loads(output.read_text())["raw"]
    assert record["untyped_storage_bytes"] == raw.untyped_storage().nbytes()
    assert record["untyped_storage_data_ptr"] == raw.untyped_storage().data_ptr()
    assert record["untyped_storage_bytes"] >= record["strided_span_bytes"]


def test_physical_cache_commit_hook_records_actual_mapping(tmp_path, monkeypatch):
    _PHYSICAL_POOLS.clear()

    class Pool:
        def __init__(self):
            self.capacity_blocks = 8
            self.num_committed_blocks = 0
            self.size = 1024
            self.segment_strides = [128, 128]
            self.bytes_per_block = 128
            self.buffer = SimpleNamespace(capacity_bytes=1024, physical_bytes=256,
                                          num_physical_chunks=2)

        def allocate(self, size):
            return "view"

        @property
        def physical_bytes(self):
            return self.buffer.physical_bytes

        def commit(self, num_blocks, defragment=False, shrink=False):
            self.num_committed_blocks = num_blocks

    monkeypatch.setitem(sys.modules, "vllm.v1.worker.extensible_kv_cache",
                        SimpleNamespace(ExtensibleKVCache=Pool))
    output = tmp_path / "physical.jsonl"
    monkeypatch.setenv("SUBMERGE_PHYSICAL_CACHE_AUDIT", str(output))
    install_physical_cache_audit()
    pool = Pool()
    assert pool.allocate(1024) == "view"
    pool.commit(4)
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["event"] == "after_allocate"
    assert records[1]["event"] == "after_commit" and records[1]["requested_blocks"] == 4
    assert records[1]["pool_id"] == id(pool)
    assert records[1]["capacity_blocks"] == 8 and records[1]["num_committed_blocks"] == 4
    assert records[1]["physical_bytes"] == 256 and records[1]["virtual_capacity_bytes"] == 1024
    assert "physically mapped bytes" in records[1]["scope"]
    _PHYSICAL_POOLS.clear()
