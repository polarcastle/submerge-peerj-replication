import pytest

from scripts.rev7_hybrid_vector_index import _scale_benchmark


def test_vector_scale_benchmark_compares_exact_python_and_faiss(tmp_path):
    try:
        result = _scale_benchmark(tmp_path, 64, 4, 8)
    except ImportError:
        pytest.skip("faiss-cpu is not installed")
    assert result["n_vectors"] == 64
    assert result["n_queries"] == 4
    assert result["backends"]["python"]["recall_at_10"] == 1.0
    assert 0.0 <= result["backends"]["faiss"]["recall_at_10"] <= 1.0
    assert result["faiss_over_python_median_speedup"] > 0
