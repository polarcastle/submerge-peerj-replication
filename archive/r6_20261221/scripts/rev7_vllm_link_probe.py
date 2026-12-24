#!/usr/bin/env python
"""Verify that the configured vLLM JIT toolchain can link CUDA runtime and driver libraries."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.vllm_env import configure_vllm_environment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results_rev7/env/vllm_link_probe.json")
    args = parser.parse_args()
    result = {"status": "cuda_link_probe_running", "model_execution_claim_allowed": False}
    try:
        configure_vllm_environment(ROOT)
        with tempfile.TemporaryDirectory(prefix="submerge_link_") as directory:
            output = Path(directory) / "probe.so"
            command = ["c++", "-x", "c++", "-", "-shared", "-o", str(output),
                       f"-I{os.environ['CUDA_HOME']}/include", "-Wl,--no-as-needed",
                       "-lcudart", "-lcuda"]
            source = ("#include <cuda_runtime_api.h>\n#include <cuda.h>\n"
                      "extern \"C\" int submerge_link_probe() {"
                      "int device = 0; CUdevice cu_device; cuInit(0); "
                      "cuDeviceGet(&cu_device, 0); return cudaGetDevice(&device);}\n")
            compiled = subprocess.run(command, input=source,
                                      text=True, capture_output=True, timeout=60)
            if compiled.returncode != 0:
                raise RuntimeError(compiled.stderr[-3000:])
            linked = subprocess.run(["ldd", str(output)], text=True, capture_output=True, timeout=30)
            if linked.returncode != 0 or "not found" in linked.stdout \
                    or "libcudart.so" not in linked.stdout or "libcuda.so" not in linked.stdout:
                raise RuntimeError(linked.stdout + linked.stderr)
        result.update({"status": "cuda_link_probe_pass", "command": command,
                       "ldd": linked.stdout,
                       "library_path": os.environ.get("LIBRARY_PATH", ""),
                       "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
                       "scope": "compile and dynamic-link only; no GPU kernel or model execution"})
    except Exception as exc:
        result.update({"status": "cuda_link_probe_failed",
                       "error_type": type(exc).__name__, "error": str(exc)})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != "cuda_link_probe_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
