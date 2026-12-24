import json

import pytest

from submerge.eval.serving_workload import chat_token_ids, hardmerge_serving_requests


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert messages[0]["role"] == "user"
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["enable_thinking"] is False
        text = messages[0]["content"]
        return {"input_ids": [[1, 2] + [ord(c) for c in text] + [3]]}


def test_chat_token_ids_matches_head_tail_truncation():
    assert chat_token_ids(FakeTokenizer(), "abcdef", 6) == [1, 2, 97, 101, 102, 3]
    assert chat_token_ids(FakeTokenizer(), "ab") == [1, 2, 97, 98, 3]
    with pytest.raises(ValueError, match="at least 2"):
        chat_token_ids(FakeTokenizer(), "ab", 1)


def _write_dataset(tmp_path):
    requests = [
        {"request_id": "a", "source_group_id": "doc1", "prompt_text": "abcdef",
         "tenant_id": "t1", "system_scope_id": "s1"},
        {"request_id": "b", "source_group_id": "doc1", "prompt_text": "abcdef",
         "tenant_id": "t1", "system_scope_id": "s1"},
        {"request_id": "c", "source_group_id": "doc2", "prompt_text": "secret",
         "tenant_id": "t2", "system_scope_id": "s2"},
    ]
    pairs = [
        {"pair_id": "dev_h1", "split": "development", "pair_type": "H1",
         "request_id_a": "a", "request_id_b": "b",
         "tenant_isolation_required": False, "system_isolation_required": False},
        {"pair_id": "dev_h9", "split": "development", "pair_type": "H9",
         "request_id_a": "a", "request_id_b": "c",
         "tenant_isolation_required": True, "system_isolation_required": True},
    ]
    for name, rows in (("requests", requests), ("pairs", pairs)):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))


def test_hardmerge_requests_are_reproducible_and_exclude_isolation_pairs(tmp_path):
    _write_dataset(tmp_path)
    rows = hardmerge_serving_requests(tmp_path, FakeTokenizer(), n_requests=3,
                                      max_input_tokens=6, max_total_tokens=6)
    assert [row["request_id"] for row in rows] == ["a", "b", "a"]
    assert all(row["pair_id"] == "dev_h1" for row in rows)
    assert all(row["prompt_token_ids"] == [1, 2, 97, 101, 102, 3] for row in rows)
    assert len({row["prompt_sha256"] for row in rows}) == 1
    repeated = hardmerge_serving_requests(tmp_path, FakeTokenizer(), n_requests=3,
                                          max_input_tokens=6, max_total_tokens=6)
    assert rows == repeated
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        hardmerge_serving_requests(tmp_path, FakeTokenizer(), n_requests=1,
                                   max_input_tokens=6, max_total_tokens=5)


def test_hardmerge_requests_reject_unfrozen_test_or_unknown_pair(tmp_path):
    _write_dataset(tmp_path)
    with pytest.raises(ValueError, match="test"):
        hardmerge_serving_requests(tmp_path, FakeTokenizer(), split="test")
    with pytest.raises(ValueError, match="ineligible or missing"):
        hardmerge_serving_requests(tmp_path, FakeTokenizer(), pair_ids=["dev_h9"])
