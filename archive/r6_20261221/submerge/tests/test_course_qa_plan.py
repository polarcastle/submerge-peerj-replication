import torch
import pytest

from scripts.rev7_course_qa_plan import _load_features, build_plans
from submerge.eval.hardmerge_runner import prompt_sha256
from submerge.merge.rc_psm import RCPSMConfig


def _request(request_id, tenant="tenant_public"):
    return {"request_id": request_id, "prompt_text": f"prompt {request_id}",
            "input_length": 3, "tenant_id": tenant, "system_scope_id": "default",
            "construction": {"source_group_ids": [f"group_{request_id}"]}}


def _feature(request_id, K, energy):
    basis = torch.eye(4)[:, :2] if request_id != "c" else torch.eye(4)[:, 2:]
    return {"request_id": request_id, "input_length": 3,
            "spectral_energy_per_token": {3: energy},
            "layers": {3: {"key_basis": basis.unsqueeze(0),
                           "singular_values": torch.tensor([[2.0, 1.0, 0.5, 0.25]]),
                           "moment": K.T @ K}}}


def test_rc_psm_plan_uses_spectral_master_and_per_layer_masks():
    K = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [1.0, 1.0, 0, 0]])
    other = torch.tensor([[0.0, 0, 1.0, 0], [0, 0, 0, 1.0], [0, 0, 1.0, 1.0]])
    requests = {name: _request(name) for name in ("a", "b", "c")}
    features = {"a": _feature("a", K, 10.0), "b": _feature("b", K, 9.0),
                "c": _feature("c", other, 8.0)}
    cohort = {"cohort_id": "group", "split": "test", "request_ids": ["a", "b", "c"],
              "master_request_id": None}
    plan = build_plans(requests, [cohort], features, RCPSMConfig(0.9, 0.1))[0]
    assert plan["master_request_id"] == "a"
    assert plan["members"]["a"]["role"] == "master"
    assert plan["members"]["b"]["decision"] == "merge_partial"
    assert plan["members"]["b"]["layer_mask"] == {"3": True}
    assert plan["members"]["c"]["decision"] == "fallback_independent"
    assert plan["members"]["c"]["layer_mask"] == {"3": False}
    assert plan["labels_used"] is False


def test_isolation_reject_precedes_rc_psm():
    K = torch.eye(4)[:3]
    requests = {"a": _request("a"), "d": _request("d", tenant="tenant_b")}
    features = {"a": _feature("a", K, 2.0), "d": _feature("d", K, 1.0)}
    cohort = {"cohort_id": "isolated", "split": "test", "request_ids": ["a", "d"],
              "master_request_id": None}
    plan = build_plans(requests, [cohort], features, RCPSMConfig(0.9, 0.1))[0]
    assert plan["members"]["d"]["decision"] == "reject_isolation_policy"
    assert plan["members"]["d"]["layer_mask"] == {"3": False}
    assert plan["members"]["d"]["evidence_by_layer"] == {}


def test_feature_loader_rejects_prompt_or_length_mismatch(tmp_path):
    request = _request("a")
    feature = _feature("a", torch.eye(4)[:3], 1.0)
    feature["prompt_sha256"] = prompt_sha256(request["prompt_text"])
    feature["config"] = {"rank": 96, "model_config_sha256": "model"}
    torch.save(feature, tmp_path / "a.pt")
    features, config_hash = _load_features({"a": request}, tmp_path, 96)
    assert features["a"]["request_id"] == "a" and config_hash
    request["input_length"] = 4
    with pytest.raises(ValueError, match="truncated"):
        _load_features({"a": request}, tmp_path, 96)
