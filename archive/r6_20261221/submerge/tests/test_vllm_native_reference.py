import pytest

from scripts.rev7_vllm_native_reference import compare_records, engine_options, sampling_options


def test_native_reference_options_preserve_quality_protocol():
    protocol = {"max_model_len": 4096, "max_new_tokens": 64, "ignore_eos": False}
    engine = engine_options(protocol)
    assert engine["max_model_len"] == 4096 and engine["max_num_seqs"] == 2
    assert engine["enable_prefix_caching"] is False
    assert engine["enable_chunked_prefill"] is False
    assert engine_options({**protocol, "max_num_seqs": 1})["max_num_seqs"] == 1
    assert "hf_overrides" not in engine
    sampling = sampling_options(protocol)
    assert sampling["temperature"] == 0.0 and sampling["repetition_penalty"] == 1.0
    assert sampling["ignore_eos"] is False and sampling["max_tokens"] == 64


def test_native_reference_memory_utilization_is_bounded():
    protocol = {"max_model_len": 4096, "max_new_tokens": 64, "ignore_eos": False}
    assert engine_options(protocol)["gpu_memory_utilization"] == 0.85
    assert engine_options(protocol, 0.56)["gpu_memory_utilization"] == 0.56
    for bad in (0.0, -0.1, 0.9):
        with pytest.raises(ValueError, match="gpu_memory_utilization"):
            engine_options(protocol, bad)


def test_native_reference_comparison_and_sample_identity():
    workload = [{"sample_id": "a", "task": "hotpotqa"},
                {"sample_id": "b", "task": "qasper"}]
    native = [{"sample_id": "a", "output_token_ids": [1, 2], "output_text": "a b", "task_score": 1.0},
              {"sample_id": "b", "output_token_ids": [3], "output_text": "c", "task_score": 0.0}]
    custom = [{"sample_id": "a", "output_token_ids": [1, 2], "output_text": "a b", "task_score": 1.0},
              {"sample_id": "b", "output_token_ids": [4], "output_text": "d", "task_score": 0.5}]
    result = compare_records(workload, native, custom)
    assert result["status"] == "native_reference_comparison_complete"
    assert result["exact_token_match_rate"] == 0.5
    assert result["exact_text_match_rate"] == 0.5
    assert result["mean_task_score_delta"] == 0.25
    with pytest.raises(ValueError, match="do not match"):
        compare_records(workload, native[:1], custom)
    with pytest.raises(ValueError, match="duplicate"):
        compare_records(workload, [native[0], native[0]], custom)


def test_native_reference_rejects_mismatched_allocator_env(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from scripts.rev7_vllm_native_reference import run

    (tmp_path / "protocol.json").write_text(json.dumps({
        "model": "models_local/qwen25-3b-instruct",
        "max_model_len": 22208,
        "max_new_tokens": 128,
        "ignore_eos": False,
        "max_num_seqs": 1,
        "cuda_allocator_env": {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
    }))
    (tmp_path / "workload.jsonl").write_text(
        json.dumps({"sample_id": "a"}) + "\n" + json.dumps({"sample_id": "b"}) + "\n"
    )
    monkeypatch.delenv("PYTORCH_NO_CUDA_MEMORY_CACHING", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    args = SimpleNamespace(quality_root=str(tmp_path), out_dir=None, model=None,
                           gpu_memory_utilization=0.56)
    with pytest.raises(ValueError, match="cuda_allocator_env"):
        run(args)
