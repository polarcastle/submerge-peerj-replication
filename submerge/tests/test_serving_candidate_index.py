import pytest

from submerge.serving.candidate_index import CandidateIndex


def test_partitioned_cosine_search_and_deletion():
    index = CandidateIndex(backend="python", index_version="bge@test")
    index.upsert("a", "tenant_a", [1.0, 0.0], field="context", generation=1)
    index.upsert("b", "tenant_a", [0.8, 0.2], field="context", generation=2)
    index.upsert("secret", "tenant_b", [1.0, 0.0], field="context", generation=1)
    index.upsert("a", "tenant_a", [0.0, 1.0], field="question", vector_id="a:q")

    found = index.search("tenant_a", [1.0, 0.0], field="context", top_k=2)
    assert [x.entry_id for x in found] == ["a", "b"]
    assert found[0].score == pytest.approx(1.0)
    assert all(x.entry_id != "secret" for x in found)
    question = index.search("tenant_a", [0.0, 1.0], field="question")
    assert [(x.entry_id, x.field) for x in question] == [("a", "question")]
    assert question[0].score == pytest.approx(1.0)

    assert index.remove_entry("a", "tenant_a") == 2
    assert [x.entry_id for x in index.search("tenant_a", [1.0, 0.0], field="context")] == ["b"]
    assert index.num_vectors == 2
    assert index.num_partitions == 2


def test_index_rejects_zero_nonfinite_and_mismatched_dimensions():
    index = CandidateIndex(backend="python")
    with pytest.raises(ValueError):
        index.upsert("a", "d", [0.0, 0.0], field="context")
    with pytest.raises(ValueError):
        index.upsert("a", "d", [float("inf"), 1.0], field="context")
    index.upsert("a", "d", [1.0, 0.0], field="context")
    with pytest.raises(ValueError):
        index.search("d", [1.0, 0.0, 0.0], field="context")


def test_missing_faiss_dependency_is_explicit_or_backend_is_exercised():
    try:
        index = CandidateIndex(backend="faiss")
    except ImportError:
        pytest.skip("faiss-cpu and numpy are not installed")
    index.upsert("a", "d", [1.0, 0.0], field="context")
    index.upsert("b", "d", [0.0, 1.0], field="context")
    found = index.search("d", [1.0, 0.0], field="context", top_k=1)
    assert [x.entry_id for x in found] == ["a"]


def test_candidate_index_snapshot_round_trip_and_hash_guard(tmp_path):
    index = CandidateIndex(backend="python", index_version="bge@test")
    index.upsert("a", "tenant_a", [1.0, 0.0], field="context", generation=1)
    index.upsert("b", "tenant_a", [0.8, 0.2], field="context", generation=2)
    result = index.save_snapshot(tmp_path / "snapshot")
    assert result["n_vectors"] == 2
    restored = CandidateIndex.load_snapshot(tmp_path / "snapshot", backend="python")
    found = restored.search("tenant_a", [1.0, 0.0], field="context", top_k=2)
    assert [row.entry_id for row in found] == ["a", "b"]
    assert found[1].generation == 2
    assert restored.num_vectors == 2
    with pytest.raises(FileExistsError):
        index.save_snapshot(tmp_path / "snapshot")
    with (tmp_path / "snapshot/vectors.npy").open("ab") as handle:
        handle.write(b"mutation")
    with pytest.raises(ValueError, match="hash mismatch"):
        CandidateIndex.load_snapshot(tmp_path / "snapshot", backend="python")
