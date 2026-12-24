import json
from types import SimpleNamespace

import pytest

import scripts.rev7_full_context_qasper_prepare as prepare_module


def _args(root):
    return SimpleNamespace(model="models_local/qwen25-3b-instruct",
                           architecture="SubmergeTransformersForCausalLM", out_dir=str(root),
                           max_input_tokens=32768, max_new_tokens=128, max_model_len=32768,
                           gpu_memory_utilization=0.85, memory_fallback_from=None,
                           engine_request_chunk_size=16, rK=96, rV=128)


def _official(root):
    (root / "official_dataset2maxlen.json").write_text(json.dumps({"qasper": 128}))
    (root / "official_qasper_prompt.json").write_text(
        json.dumps({"qasper": prepare_module.DATASET2PROMPT["qasper"]}))


def _rows():
    return [{"sample_id": f"qasper_{i}", "prompt_token_ids": [i, 1, 2],
             "prompt_tokens": 2104 + i, "generation_limit": 128, "official_max_gen": 32,
             "truncated": False} for i in range(200)]


def _mock(monkeypatch, rows):
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: object())
    monkeypatch.setattr(prepare_module, "build_workload", lambda *args, **kwargs: rows)


def test_full_context_prepare_freezes_untruncated_protocol(monkeypatch, tmp_path):
    _official(tmp_path)
    _mock(monkeypatch, _rows())
    result = prepare_module.prepare(_args(tmp_path))
    assert result["status"] == "full_context_qasper_precheck_pass"
    assert result["all_prompts_untruncated"] is True
    assert result["max_prompt_plus_generation"] == 2303 + 128
    assert result["official_qasper_max_gen"] == 128
    protocol = json.loads((tmp_path / "protocol.json").read_text())
    assert protocol["engine_request_chunk_size"] == 16
    assert protocol["max_input_tokens"] == protocol["max_model_len"] == 32768
    assert protocol["max_new_tokens"] == 128
    assert "gpu_memory_utilization" not in protocol
    assert len((tmp_path / "workload.jsonl").read_text().splitlines()) == 200


def test_full_context_prepare_rejects_truncation(monkeypatch, tmp_path):
    _official(tmp_path)
    rows = _rows()
    rows[0]["truncated"] = True
    _mock(monkeypatch, rows)
    with pytest.raises(ValueError, match="truncated prompt"):
        prepare_module.prepare(_args(tmp_path))
    assert not (tmp_path / "protocol.json").exists()


def test_full_context_prepare_records_memory_only_fallback(monkeypatch, tmp_path):
    _official(tmp_path)
    _mock(monkeypatch, _rows())
    args = _args(tmp_path)
    args.gpu_memory_utilization = 0.78
    args.max_model_len = 22208
    args.memory_fallback_from = "results_rev7/e17_dense_qwen25_3b/full_context_qasper_v1"
    result = prepare_module.prepare(args)
    protocol = json.loads((tmp_path / "protocol.json").read_text())
    assert protocol["gpu_memory_utilization"] == 0.78
    assert protocol["max_model_len"] == 22208
    assert result["memory_fallback_from"].endswith("full_context_qasper_v1")


def test_full_context_prepare_records_cuda_allocator_env(monkeypatch, tmp_path):
    _official(tmp_path)
    _mock(monkeypatch, _rows())
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_NO_CUDA_MEMORY_CACHING", "1")
    args = _args(tmp_path)
    args.gpu_memory_utilization = 0.56
    args.max_model_len = 22208
    result = prepare_module.prepare(args)
    protocol = json.loads((tmp_path / "protocol.json").read_text())
    assert protocol["cuda_allocator_env"] == {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}
    assert result["cuda_allocator_env"] == {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}
