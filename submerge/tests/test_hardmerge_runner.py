"""rev7 请求级特征缓存的纯 CPU 测试。"""
import json

import pytest
import torch

from submerge.compress.svd_compressor import right_singular_basis
from types import SimpleNamespace

from submerge.eval.hardmerge_runner import (RequestFeatureStore, aligned_key_cosine,
                                            as_compressed_request, basis_and_spectrum,
                                            common_prefix_tokens, load_hardmerge, prompt_sha256)


@pytest.fixture(autouse=True)
def _preserve_global_torch_rng():
    with torch.random.fork_rng():
        yield


def _feature(input_ids, raw=None):
    return {"input_ids": torch.tensor([input_ids], dtype=torch.int32),
            "input_length": len(input_ids), "raw_keys": raw or {}}


def test_batched_basis_has_feature_by_rank_orientation():
    torch.manual_seed(88)
    K = torch.randn(2, 50, 16)
    moment = K.transpose(1, 2) @ K
    basis, singular_values = basis_and_spectrum(moment, 5)
    assert basis.shape == (2, 16, 5)
    assert singular_values.shape == (2, 16)
    for h in range(2):
        ref, ref_values = right_singular_basis(K[h], 5)
        overlap = ref.T @ basis[h]
        assert torch.allclose(overlap.abs().diag(), torch.ones(5), atol=1e-4)
        assert torch.allclose(singular_values[h], ref_values.sqrt(), atol=1e-4)


def test_memory_only_raw_key_mode_and_validation(tmp_path):
    class Config:
        layer_types = ["linear_attention", "full_attention"]
        full_attention_interval = 2
        num_hidden_layers = 2

        def to_dict(self):
            return {"layer_types": self.layer_types}

    model = SimpleNamespace(config=Config())
    store = RequestFeatureStore(model, None, tmp_path, keep_raw_keys=True,
                                persist_raw_keys=False)
    assert store.keep_raw_keys and not store.persist_raw_keys
    assert store.layers == [1]
    no_raw_store = RequestFeatureStore(model, None, tmp_path / "no_raw", keep_raw_keys=False)
    with pytest.raises(ValueError, match="require_raw"):
        no_raw_store.extract([], require_raw=True)
    with pytest.raises(ValueError, match="persist_raw_keys"):
        RequestFeatureStore(model, None, tmp_path / "bad", keep_raw_keys=False,
                            persist_raw_keys=True)


def test_common_prefix_tokens():
    a = _feature([1, 2, 3, 4])
    b = _feature([1, 2, 9])
    assert common_prefix_tokens(a, b) == 2
    assert common_prefix_tokens(a, _feature([1, 2, 3, 4])) == 4
    assert common_prefix_tokens(a, _feature([7])) == 0


def test_aligned_key_cosine_matches_manual_value():
    a_raw = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
    b_raw = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    a, b = _feature([1, 2], {3: a_raw}), _feature([1, 2], {3: b_raw})
    assert aligned_key_cosine(a, b, [3]) == 0.5
    assert aligned_key_cosine(_feature([1]), b, [3]) is None


def test_feature_to_compressed_request_and_dataset_loader(tmp_path):
    request = {"request_id": "r", "prompt_text": "abc"}
    feature = {"input_length": 2, "layers": {3: {
        "key_basis": torch.eye(4, 2).unsqueeze(0),
        "singular_values": torch.tensor([[2.0, 1.0, 0.0, 0.0]])}}}
    req = as_compressed_request(request, feature)
    assert req.req_id == "r" and req.compressors[3].num_kv_heads == 1
    assert req.n_tokens == 2
    (tmp_path / "requests.jsonl").write_text(json.dumps(request) + "\n")
    (tmp_path / "pairs.jsonl").write_text(json.dumps({"pair_id": "p"}) + "\n")
    requests, pairs = load_hardmerge(tmp_path)
    assert requests["r"]["prompt_text"] == "abc" and pairs[0]["pair_id"] == "p"
    assert prompt_sha256("abc") == prompt_sha256("abc")
    assert prompt_sha256("abc") != prompt_sha256("abd")
