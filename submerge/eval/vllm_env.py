"""为独立 vLLM 环境配置随包 CUDA 编译工具链。"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _prepend_env_paths(name: str, entries: list[str]) -> None:
    current = [x for x in os.environ.get(name, "").split(os.pathsep) if x]
    entries = [entry for entry in entries if Path(entry).is_dir()]
    os.environ[name] = os.pathsep.join(entries + [x for x in current if x not in entries])


def configure_vllm_environment(root: str | Path) -> str:
    root = Path(root)
    interpreter_env = Path(sys.executable).parent.parent
    candidates = [root / ".venv-vllm", interpreter_env]
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    selected = None
    for env_root in candidates:
        cuda_home = env_root / f"lib/{version}/site-packages/nvidia/cu13"
        nvcc = cuda_home / "bin/nvcc"
        ninja = env_root / "bin/ninja"
        if nvcc.is_file() and ninja.is_file():
            selected = env_root, cuda_home, ninja
            break
    if selected is None:
        attempted = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            f"missing bundled CUDA toolchain; searched {attempted}; "
            "run bash scripts/rev7_vllm_env_setup.sh first")
    env_root, cuda_home, ninja = selected
    os.environ.setdefault("CUDA_HOME", str(cuda_home))
    os.environ.setdefault("CUDA_PATH", str(cuda_home))
    selected_home = Path(os.environ["CUDA_HOME"])
    _prepend_env_paths("PATH", [str(selected_home / "bin"), str(ninja.parent)])
    libraries = [str(selected_home / "lib"), str(selected_home / "lib64"),
                 "/usr/local/cuda/targets/x86_64-linux/lib", "/usr/local/cuda/lib64",
                 "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu"]
    _prepend_env_paths("LIBRARY_PATH", libraries)
    _prepend_env_paths("LD_LIBRARY_PATH", libraries)
    return str(selected_home)
