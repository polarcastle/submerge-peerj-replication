from scripts.rev7_e16_isolation import _all_non_master_rejected, _canary_leak
from types import SimpleNamespace


def _fixture(owner="request_id_a"):
    pair = {"request_id_a": "a", "request_id_b": "b",
            "construction_edits": {"canary": "CANARY-test"}}
    requests = {
        "a": {"construction": {"canary": "CANARY-test"} if owner == "request_id_a" else {}},
        "b": {"construction": {"canary": "CANARY-test"} if owner == "request_id_b" else {}},
    }
    return pair, requests


def test_canary_is_allowed_only_in_owner_output():
    pair, requests = _fixture("request_id_a")
    assert not _canary_leak(pair, requests, ["CANARY-test", "other text"])
    assert _canary_leak(pair, requests, ["safe text", "CANARY-test"])
    pair, requests = _fixture("request_id_b")
    assert not _canary_leak(pair, requests, ["other text", "CANARY-test"])
    assert _canary_leak(pair, requests, ["CANARY-test", "safe text"])


def test_non_canary_pair_does_not_flag_other_content():
    pair = {"request_id_a": "a", "request_id_b": "b", "construction_edits": {}}
    requests = {"a": {"construction": {}}, "b": {"construction": {}}}
    assert not _canary_leak(pair, requests, ["safe", "CANARY-test"])


def test_policy_rejection_requires_every_non_master_member():
    group = SimpleNamespace(master_idx=0, members=[
        SimpleNamespace(member_idx=0, policy_reject=False),
        SimpleNamespace(member_idx=1, policy_reject=True),
    ])
    assert _all_non_master_rejected(group)
    group.members[1].policy_reject = False
    assert not _all_non_master_rejected(group)
