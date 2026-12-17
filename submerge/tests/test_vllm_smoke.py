import json
import sys
from types import SimpleNamespace

import pytest

from scripts import rev7_vllm_smoke


class _Monitor:
    def __init__(self):
        self.stopped = False

    def start(self):
        pass

    def stop(self):
        self.stopped = True
        return {"gpu_memory_used_mib_max": 1234}


def _run_smoke(tmp_path, monkeypatch, fail=False):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "text_config": {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text"},
    }))
    torch = SimpleNamespace(
        __version__="2.14.0+cu130", version=SimpleNamespace(cuda="13.0"),
        cuda=SimpleNamespace(get_device_name=lambda _: "GPU",
                             get_device_capability=lambda _: (12, 0),
                             max_memory_allocated=lambda: 0),
    )
    class Registry:
        @staticmethod
        def get_supported_archs():
            return ["Qwen3_5ForCausalLM"]

    class LLM:
        def __init__(self, **kwargs):
            if fail:
                raise RuntimeError("synthetic load failure")

        def generate(self, prompts, sampling):
            return [SimpleNamespace(outputs=[SimpleNamespace(text="test", token_ids=[1, 2, 3, 4])])]

    tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: "prompt")
    modules = {
        "torch": torch,
        "transformers": SimpleNamespace(
            __version__="5.25.1",
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: tokenizer)),
        "vllm": SimpleNamespace(__version__="0.35.0", LLM=LLM,
                                SamplingParams=lambda **kwargs: kwargs),
        "vllm.model_executor": SimpleNamespace(),
        "vllm.model_executor.models": SimpleNamespace(ModelRegistry=Registry),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("submerge.eval.vllm_env.configure_vllm_environment", lambda _: "cuda")
    monitor = _Monitor()
    monkeypatch.setattr(rev7_vllm_smoke, "GPUMemoryMonitor", lambda: monitor)
    monkeypatch.setattr(rev7_vllm_smoke, "_query_gpu_memory_mib", lambda: 1200)
    out = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["rev7_vllm_smoke.py", "--model", str(model), "--out", str(out)])
    return out, monitor


def test_vllm_smoke_records_whole_card_memory_not_parent_zero(tmp_path, monkeypatch):
    out, monitor = _run_smoke(tmp_path, monkeypatch)
    rev7_vllm_smoke.main()
    result = json.loads(out.read_text())
    assert result["status"] == "production_stack_smoke_pass"
    assert result["generated_token_count"] == 4
    assert result["peak_mem_mib"] is None
    assert result["parent_process_peak_mem_mib"] == 0
    assert result["gpu_memory_used_mib_max"] == 1234
    assert result["gpu_memory_after_mib"] == 1200
    assert result["production_performance_claim_allowed"] is False
    assert monitor.stopped


def test_vllm_smoke_failure_still_stops_memory_monitor(tmp_path, monkeypatch):
    out, monitor = _run_smoke(tmp_path, monkeypatch, fail=True)
    with pytest.raises(SystemExit):
        rev7_vllm_smoke.main()
    result = json.loads(out.read_text())
    assert result["status"] == "production_stack_smoke_failed"
    assert result["error"] == "synthetic load failure"
    assert result["gpu_memory_used_mib_max"] == 1234
    assert monitor.stopped
