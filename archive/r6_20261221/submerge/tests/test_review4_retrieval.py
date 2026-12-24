from pathlib import Path

import numpy as np

import scripts.rev7_review4_retrieval as retrieval
from submerge.eval.vllm_request_registry import load_prompt_registry
from submerge.serving.candidate_index import CandidateIndex
from submerge.workloads.course_qa import read_jsonl


ROOT = Path(__file__).resolve().parents[2]


def test_closed_set_and_document_exclusion_run_without_bge_or_faiss(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "CandidateIndex",
                        lambda **kwargs: CandidateIndex(backend="python",
                                                        index_version=kwargs["index_version"]))
    source = ROOT / "evidence/hybrid_native_eviction/full"
    ids = []
    document_by_id = {}
    for index in range(6):
        for registration in load_prompt_registry(source / f"micro_{index:02d}/registry_final.json").registrations:
            ids.append(registration.envelope.request_id)
        for name in ("requests.jsonl", "prefix_requests.jsonl"):
            for row in read_jsonl(source / f"micro_{index:02d}/dataset" / name):
                document_by_id[row["request_id"]] = row["source_doc_id"]
    documents = sorted(set(document_by_id.values()))
    vectors = {}
    for request_id in ids:
        vector = np.zeros(768, dtype=np.float32)
        vector[documents.index(document_by_id[request_id])] = 1.0
        vectors[request_id] = tuple(map(float, vector))
    vector_path = tmp_path / "vectors.json"
    retrieval.export_vectors(vectors, vector_path, {"fixture": "orthogonal_unit_test_vectors"})
    result, exported, _ = retrieval.collect_retrieval(source, vector_path, measure_encoding=False)
    assert result["closed_set"]["target_recall_at_8"] == 1.0
    assert result["closed_set"]["target_top1"] == 1.0
    assert result["closed_set"]["final_eligible_member_count"] == 6
    assert result["leave_one_document_out"]["final_eligible_candidates"] == 0
    assert result["leave_one_document_out"]["n_fuzzy_queries"] == 12
    for row in result["leave_one_document_out"]["rows"]:
        assert row["intended_prior_member_in_index"] is False
        assert all(document_by_id[candidate] != row["excluded_document_id"]
                   for candidate in row["candidate_ids"])
    assert set(exported) == set(ids)


def test_retrieval_verifier_recomputes_scope_and_document_exclusion(tmp_path, monkeypatch):
    import hashlib
    import json
    from reproduce_review4_result import verify_retrieval
    monkeypatch.setattr(retrieval, "CandidateIndex",
                        lambda **kwargs: CandidateIndex(backend="python",
                                                        index_version=kwargs["index_version"]))
    source = ROOT / "evidence/hybrid_native_eviction/full"
    ids = []
    document_by_id = {}
    for index in range(6):
        for registration in load_prompt_registry(source / f"micro_{index:02d}/registry_final.json").registrations:
            ids.append(registration.envelope.request_id)
        for name in ("requests.jsonl", "prefix_requests.jsonl"):
            for row in read_jsonl(source / f"micro_{index:02d}/dataset" / name):
                document_by_id[row["request_id"]] = row["source_doc_id"]
    documents = sorted(set(document_by_id.values()))
    vectors = {}
    for request_id in ids:
        vector = np.zeros(768, dtype=np.float32)
        vector[documents.index(document_by_id[request_id])] = 1.0
        vectors[request_id] = tuple(map(float, vector))
    vector_path = tmp_path / "input_vectors.json"
    retrieval.export_vectors(vectors, vector_path, {"fixture": "orthogonal_unit_test_vectors"})
    result, exported, _ = retrieval.collect_retrieval(source, vector_path, measure_encoding=False)
    output = tmp_path / "evidence/retrieval"
    output.mkdir(parents=True)
    export_path = output / "retrieval_vectors.json"
    retrieval.export_vectors(exported, export_path, {"fixture": "orthogonal_unit_test_vectors"})
    result["exported_vectors_sha256"] = hashlib.sha256(export_path.read_bytes()).hexdigest()
    (output / "summary.json").write_text(json.dumps(result))
    checked = verify_retrieval(tmp_path / "evidence", source)
    assert checked["summary"]["closed_set_final_eligible_member_count"] == 6
    assert checked["summary"]["lodo_final_eligible_candidates"] == 0
    assert checked["summary"]["lodo_queries_with_any_returned_candidate"] == 12
