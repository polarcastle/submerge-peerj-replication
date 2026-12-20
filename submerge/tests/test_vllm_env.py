import os
import sys
from pathlib import Path

from submerge.eval.vllm_env import configure_vllm_environment


def test_vllm_environment_adds_compiler_and_runtime_library_paths(tmp_path, monkeypatch):
    cuda_home = tmp_path / ".venv-vllm/lib/python3.12/site-packages/nvidia/cu13"
    (cuda_home / "bin").mkdir(parents=True)
    (cuda_home / "lib").mkdir()
    (cuda_home / "bin/nvcc").write_text("probe")
    ninja = tmp_path / ".venv-vllm/bin/ninja"
    ninja.parent.mkdir()
    ninja.write_text("probe")
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("LIBRARY_PATH", "/custom/lib")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/custom/runtime")
    result = configure_vllm_environment(tmp_path)
    assert result == str(cuda_home)
    assert os.environ["PATH"].split(os.pathsep)[:2] == [str(cuda_home / "bin"),
                                                          str(ninja.parent)]
    assert os.environ["LIBRARY_PATH"].split(os.pathsep)[0] == str(cuda_home / "lib")
    assert os.environ["LIBRARY_PATH"].split(os.pathsep)[-1] == "/custom/lib"
    assert os.environ["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(cuda_home / "lib")
    assert os.environ["LD_LIBRARY_PATH"].split(os.pathsep)[-1] == "/custom/runtime"


def test_vllm_environment_requires_bundled_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-env/bin/python"))
    try:
        configure_vllm_environment(tmp_path)
    except FileNotFoundError as exc:
        assert "missing bundled CUDA toolchain" in str(exc)
    else:
        raise AssertionError("missing toolchain was not rejected")


def test_vllm_environment_does_not_add_empty_library_search_path(tmp_path, monkeypatch):
    cuda_home = tmp_path / ".venv-vllm/lib/python3.12/site-packages/nvidia/cu13"
    (cuda_home / "bin").mkdir(parents=True)
    (cuda_home / "bin/nvcc").write_text("probe")
    ninja = tmp_path / ".venv-vllm/bin/ninja"
    ninja.parent.mkdir()
    ninja.write_text("probe")
    monkeypatch.delenv("LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    configure_vllm_environment(tmp_path)
    assert not os.environ["LIBRARY_PATH"].endswith(os.pathsep)
    assert not os.environ["LD_LIBRARY_PATH"].endswith(os.pathsep)


def test_vllm_environment_uses_current_interpreter_environment(tmp_path, monkeypatch):
    env_root = tmp_path / "shared-vllm"
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    cuda_home = env_root / f"lib/{version}/site-packages/nvidia/cu13"
    (cuda_home / "bin").mkdir(parents=True)
    (cuda_home / "bin/nvcc").write_text("probe")
    ninja = env_root / "bin/ninja"
    ninja.parent.mkdir(parents=True)
    ninja.write_text("probe")
    monkeypatch.setattr(sys, "executable", str(env_root / "bin/python"))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    result = configure_vllm_environment(tmp_path / "package")
    assert result == str(cuda_home)
    assert os.environ["CUDA_PATH"] == str(cuda_home)
    assert str(ninja.parent) in os.environ["PATH"].split(os.pathsep)
