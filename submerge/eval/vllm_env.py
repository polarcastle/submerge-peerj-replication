"""为独立 vLLM 环境配置随包 CUDA 编译工具链。"""
from __future__ import annotations

import os
from pathlib import Path


def _prepend_env_paths(name: str, entries: list[str]) -> None:
    current = [x for x in os.environ.get(name, "").split(os.pathsep) if x]
    entries = [entry for entry in entries if Path(entry).is_dir()]
    os.environ[name] = os.pathsep.join(entries + [x for x in current if x not in entries])


def configure_vllm_environment(root: str | Path) -> str:
    root = Path(root)
    cuda_home = root / ".venv-vllm/lib/python3.12/site-packages/nvidia/cu13"
    nvcc = cuda_home / "bin/nvcc"
    ninja = root / ".venv-vllm/bin/ninja"
    if not nvcc.is_file() or not ninja.is_file():
        raise FileNotFoundError(
            f"missing bundled CUDA toolchain: nvcc={nvcc}, ninja={ninja}; "
            "run bash scripts/rev7_vllm_env_setup.sh first")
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
