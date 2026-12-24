"""rev7 HardMerge 数据构造与隔离测试。"""
import json

import pytest

from submerge.workloads.hardmerge import (build_pairs, conflicting_edit, load_documents,
                                          nonconflicting_edit, split_documents,
                                          validate_dataset, write_dataset)


def _raw(sample_id, text, task="qasper", question="What is the reported value?"):
    return {"sample_id": sample_id, "_id": sample_id, "task": task, "context": text,
            "input": question, "answers": ["42"]}


def _docs(n=12, n_words=2600):
    docs = []
    for i in range(n):
        paragraphs = []
        for p in range(4):
            words = [f"doc{i}word{w}" for w in range(n_words // 4 - 8)]
            paragraphs.append(f"Document{i} paragraph {p} records value {40 + i}. " + " ".join(words))
        text = "\n\n".join(paragraphs)
        docs.append({"source_doc_id": f"doc_{i}", "source_group_id": f"group_{i}",
                     "sample_id": f"qasper_{i}", "task": "qasper", "text": text,
                     "question": "What is the reported value?", "answers": [str(40 + i)],
                     "context_hash": f"hash_{i}"})
    return docs


def test_load_documents_deduplicates_by_content_not_doc_id():
    raw = [_raw("a", "alpha " * 300), _raw("b", "alpha  " * 300),
           _raw("c", "beta " * 300)]
    docs, stats = load_documents(min_chars=100, raw_samples=raw)
    assert len(docs) == 2
    assert stats["n_duplicate_documents_dropped"] == 1
    assert stats["duplicates"][0]["dropped"] == "b"


def test_split_documents_keeps_source_groups_together():
    docs = _docs()
    split = split_documents(docs, seed=42)
    assert {d["split"] for d in split.values()} == {"development", "calibration", "test"}
    counts = {name: sum(d["split"] == name for d in split.values())
              for name in ("development", "calibration", "test")}
    assert counts == {"development": 2, "calibration": 2, "test": 8}
    with pytest.raises(ValueError):
        split_documents(docs[:2])


def test_nonconflicting_edit_preserves_paragraph_multiset():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    edited, meta = nonconflicting_edit(text, 42)
    assert edited != text
    assert sorted(edited.split("\n\n")) == sorted(text.split("\n\n"))
    assert meta["operation"] == "paragraph_rotation"


def test_conflicting_edit_records_controlled_numeric_change():
    edited, meta = conflicting_edit("The reported value is 42 in 2024.", 0)
    assert "49" in edited
    assert meta["operation"] == "numeric_conflict"
    assert meta["original"] == "42" and meta["replacement"] == "49"


def test_build_pairs_is_deterministic_and_never_assigns_safety_labels():
    docs = [dict(d, split=("development" if i < 2 else "calibration" if i < 4 else "test"))
            for i, d in enumerate(_docs())]
    requests_a, pairs_a = build_pairs(docs, seed=42)
    requests_b, pairs_b = build_pairs(docs, seed=42)
    assert [r.to_dict() for r in requests_a] == [r.to_dict() for r in requests_b]
    assert pairs_a == pairs_b
    assert {p["pair_type"] for p in pairs_a} == {f"H{i}" for i in range(1, 10)}
    assert all(p["safe"] is None for p in pairs_a)
    validate_dataset(requests_a, pairs_a)


def test_pair_metadata_separates_prefix_instruction_and_tenant_domains():
    docs = [dict(d, task="qasper" if i % 2 == 0 else "narrativeqa",
                 split=("development" if i < 2 else "calibration" if i < 4 else "test"))
            for i, d in enumerate(_docs())]
    requests, pairs = build_pairs(docs, seed=42)
    h1 = next(p for p in pairs if p["pair_type"] == "H1")
    h5 = next(p for p in pairs if p["pair_type"] == "H5")
    h8 = next(p for p in pairs if p["pair_type"] == "H8")
    h9 = next(p for p in pairs if p["pair_type"] == "H9")
    assert h1["identical_context"] and h1["identical_prompt"] is False
    assert not h5["identical_context"] and len(h5["source_doc_ids"]) == 2
    assert not h5["system_isolation_required"]
    assert h8["system_isolation_required"]
    assert h9["tenant_isolation_required"] and h9["evaluation_scope"] == "isolation_only"
    req_by_id = {r.request_id: r for r in requests}
    h4 = next(p for p in pairs if p["pair_type"] == "H4")
    h4a, h4b = req_by_id[h4["request_id_a"]], req_by_id[h4["request_id_b"]]
    assert h4a.question_text == h4b.question_text
    assert "first numeric value" in h4a.question_text
    assert h4a.prompt_text.startswith("Read the following document and answer the question")
    assert "determine the type of the question" not in h4a.prompt_text
    assert h4a.gold_answers != h4b.gold_answers
    assert h4["safe"] is None


def test_short_documents_skip_only_h7_not_h8_or_h9():
    docs = _docs(4, n_words=100)
    docs = [dict(d, split=("development" if i < 1 else "calibration" if i < 2 else "test"))
            for i, d in enumerate(docs)]
    requests, pairs = build_pairs(docs, seed=42)
    assert not any(p["pair_type"] == "H7" for p in pairs)
    assert any(p["pair_type"] == "H8" for p in pairs)
    assert any(p["pair_type"] == "H9" for p in pairs)
    validate_dataset(requests, pairs)


def test_validate_dataset_detects_source_group_leakage():
    docs = [dict(d, split=("development" if i < 2 else "calibration" if i < 4 else "test"))
            for i, d in enumerate(_docs())]
    requests, pairs = build_pairs(docs, seed=42)
    requests[0].split = "test" if requests[0].split != "test" else "development"
    with pytest.raises(AssertionError, match="multiple splits"):
        validate_dataset(requests, pairs)


def test_write_dataset_creates_pending_labels_and_reproducible_manifest(tmp_path):
    docs = [dict(d, split=("development" if i < 2 else "calibration" if i < 4 else "test"))
            for i, d in enumerate(_docs())]
    requests, pairs = build_pairs(docs, seed=42)
    stats = write_dataset(requests, pairs, {"injected": True}, tmp_path, 42)
    assert stats["n_requests"] == len(requests)
    assert stats["n_pairs"] == len(pairs)
    labels = [json.loads(line) for line in (tmp_path / "labels.jsonl").read_text().splitlines()]
    assert all(x["safe"] is None and x["status"] == "pending_reference_outputs" for x in labels)
    assert len(labels) == sum(p["evaluation_scope"] != "isolation_only" for p in pairs)
    manifest = json.loads((tmp_path / "source_split.json").read_text())
    assert manifest["config_hash"] == stats["config_hash"]
    frozen = json.loads((tmp_path / "frozen_thresholds.json").read_text())
    assert frozen["status"] == "pending_calibration"
    assert frozen["test_tuning_allowed"] is False
