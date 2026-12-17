from types import SimpleNamespace

from scripts.rev7_vllm_submerge_smoke import _llm_options


def test_llm_options_use_engine_argument_names_and_disable_reuse():
    args = SimpleNamespace(model="test-model", max_model_len=128)
    options = _llm_options(args)
    assert options["model"] == "test-model"
    assert options["max_model_len"] == 128
    assert options["enable_prefix_caching"] is False
    assert options["enable_chunked_prefill"] is False
    assert "disable_chunked_prefill" not in options
    assert options["hf_overrides"]["architectures"] == ["SubmergeQwen3_5ForCausalLM"]


def test_llm_options_support_dense_transformers_architecture():
    args = SimpleNamespace(model="test-model", max_model_len=128,
                           architecture="SubmergeTransformersForCausalLM")
    options = _llm_options(args)
    assert options["hf_overrides"]["architectures"] == ["SubmergeTransformersForCausalLM"]
