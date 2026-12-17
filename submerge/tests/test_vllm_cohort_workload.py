import json
from types import SimpleNamespace

import pytest

from scripts.rev7_vllm_cohort_workload import build_workload
from submerge.eval.vllm_request_registry import load_prompt_registry


def test_cohort_workload_freezes_registry_and_protocol(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": {"theta": 10000}}}))
    (model / "tokenizer_config.json").write_text("{}")
    tokenizer = SimpleNamespace(chat_template="template")
    tokenizer.apply_chat_template = lambda messages, **kwargs: SimpleNamespace(input_ids=[[1, 2, 3]])
    out = tmp_path / "registry.json"
    protocol = build_workload(str(model), tokenizer, out)
    assert protocol["status"] == "serving_cohort_protocol_frozen"
    assert protocol["expected_states"] == 3
    assert protocol["expected_prefill_count"] == 3
    assert protocol["expected_decode_steps"] == 127
    assert protocol["disable_thinking"] is True
    assert protocol["default_chat_template_kwargs"] == {"enable_thinking": False}
    assert protocol["test_tuning_allowed"] is False
    registry = load_prompt_registry(out)
    assert registry.lookup([1, 2, 3]).envelope.request_id == "master"
    with pytest.raises(FileExistsError):
        build_workload(str(model), tokenizer, out)
