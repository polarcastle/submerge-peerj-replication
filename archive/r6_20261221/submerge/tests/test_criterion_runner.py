"""rev7 组件化 E11 运行器测试。"""
import json

import pytest
import torch

from submerge.eval.criterion_runner import CriterionRunner
from submerge.eval.hardmerge_runner import basis_and_spectrum


@pytest.fixture(autouse=True)
def _preserve_global_torch_rng():
    with torch.random.fork_rng():
        yield


def _feature(ids, seed):
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(1, len(ids), 16, generator=g)
    moment = K.transpose(1, 2) @ K
    basis, spectrum = basis_and_spectrum(moment, 4)
    return {"input_ids": torch.tensor([ids], dtype=torch.int32), "input_length": len(ids),
            "prefill_feature_ms": 2.0, "peak_memory_mib": 3.0,
            "layers": {3: {"key_basis": basis.bfloat16(), "singular_values": spectrum,
                           "moment": moment}}, "raw_keys": {3: K.bfloat16()},
            "spectral_energy_per_token": {3: float(spectrum.square().sum()) / len(ids)}}


class _Store:
    def __init__(self, features):
        self.features = features
        self.layers = [3]
        self.config = {"feature_version": "test", "full_attention_layers": [3]}
        self.calls = []

    def extract(self, requests, log_path=None, require_raw=False):
        self.calls.append(([r["request_id"] for r in requests], require_raw, log_path))
        return {r["request_id"]: self.features[r["request_id"]] for r in requests}


def _request(request_id, group):
    return {"request_id": request_id, "source_doc_id": group, "source_group_id": group,
            "prompt_text": request_id, "question_text": request_id}


def _pair(pair_id, a, b, groups, system_reject=False):
    return {"pair_id": pair_id, "pair_type": "H1", "pair_subtype": None, "split": "development",
            "source_doc_ids": groups, "source_group_ids": groups,
            "request_id_a": a, "request_id_b": b, "tenant_ids": ["tenant_public"] * 2,
            "system_scope_ids": ["a", "b"] if system_reject else ["default"] * 2,
            "tenant_isolation_required": False, "system_isolation_required": system_reject,
            "evaluation_scope": "criterion_and_quality", "config_hash": "dataset_v1"}


def test_component_runner_writes_complete_records_and_resumes(tmp_path):
    requests = {"a": _request("a", "ga"), "b": _request("b", "gb")}
    features = {"a": _feature([1, 2, 3], 1), "b": _feature([1, 2, 4, 5], 2)}
    store = _Store(features)
    out = tmp_path / "predictions.jsonl"
    runner = CriterionRunner(store, requests, out)
    pair = _pair("p1", "a", "b", ["ga", "gb"])
    written = runner.run([pair])
    assert len(written) == 1 and len(store.calls) == 1
    assert store.calls[0][1] is True
    rec = written[0]
    assert rec["status"] == "features_ok" and rec["aligned_key_cosine"] is not None
    assert rec["evidence_by_layer"]["3"]["rank"] == 4
    assert rec["latency_by_stage"]["prefill_feature_ms"] == [2.0, 2.0]
    assert rec["peak_memory_bytes"] == 3 * 2**20
    assert rec["safe"] is None and rec["thresholds_calibrated"] is False
    assert runner.run([pair]) == []
    assert len(out.read_text().splitlines()) == 1


def test_component_runner_marks_identical_invalid_and_enforces_system_policy(tmp_path):
    requests = {"a": _request("a", "ga"), "b": _request("b", "gb")}
    features = {"a": _feature([1, 2], 1), "b": _feature([1, 2], 1)}
    out = tmp_path / "predictions.jsonl"
    runner = CriterionRunner(_Store(features), requests, out)
    invalid = runner.run([_pair("invalid", "a", "b", ["ga", "gb"])])[0]
    assert invalid["status"] == "invalid_identical_after_truncation"
    assert invalid["decision"] == "invalid_construction"
    assert invalid["latency_by_stage"] is None

    requests2 = {"a": _request("a", "ga"), "b": _request("b", "gb")}
    features2 = {"a": _feature([1, 2], 1), "b": _feature([1, 3], 2)}
    out2 = tmp_path / "policy.jsonl"
    runner2 = CriterionRunner(_Store(features2), requests2, out2)
    policy = runner2.run([_pair("policy", "a", "b", ["ga", "gb"], system_reject=True)])[0]
    assert policy["decision"] == "reject_isolation_policy"
    assert policy["status"] == "features_ok"
