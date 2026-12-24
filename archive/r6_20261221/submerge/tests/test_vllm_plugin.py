import tomllib
from pathlib import Path

from submerge.eval import vllm_plugin


def test_vllm_plugin_delegates_model_registration(monkeypatch):
    calls = []
    monkeypatch.setattr(vllm_plugin, "register_submerge_model", lambda: calls.append(1))
    vllm_plugin.register()
    vllm_plugin.register()
    assert calls == [1, 1]


def test_vllm_plugin_entry_point_is_declared():
    root = Path(__file__).resolve().parents[2]
    manifest = tomllib.loads((root / "pyproject.toml").read_text())
    assert manifest["project"]["entry-points"]["vllm.general_plugins"]["submerge"] == \
        "submerge.eval.vllm_plugin:register"
    assert manifest["tool"]["setuptools"]["packages"]["find"]["include"] == ["submerge*", "scripts*"]
