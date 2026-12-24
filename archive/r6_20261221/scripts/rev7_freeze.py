#!/usr/bin/env python
"""冻结 rev6 旧产物并记录 rev7 运行环境；--verify 只复核，不写旧文件。"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "results_rev7/env/freeze_snapshot.json"
REV6 = ROOT / "SubMerge_SCI_Journal_Paper_EN_rev6.docx"
REV7 = ROOT / "SubMerge_新创新点与实验方案_rev7.md"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def protected_files() -> tuple[list[Path], list[dict]]:
    files = [REV6, REV7]
    files.extend(p for p in (ROOT / "results").rglob("*") if p.is_file())
    excluded = []
    for p in (ROOT / "data").rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if rel.parts[1:2] == ("hf_cache",) or rel.parts[1:3] == ("cohort", "kv_dump"):
            excluded.append({"path": str(rel), "reason": "derived cache; not part of the freeze hash set"})
        else:
            files.append(p)
    for name in ("results/env/rank_table.json", "results/env/supplement/merge_config.json",
                 "results/env/supplement/rank_table_uniform.json"):
        p = ROOT / name
        if p.exists() and p not in files:
            files.append(p)
    return sorted(set(files)), sorted(excluded, key=lambda x: x["path"])


def snapshot_entry(path: Path) -> dict:
    return {"path": str(path.relative_to(ROOT)), "size": path.stat().st_size,
            "sha256": sha256(path)}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def runtime_record() -> dict:
    import torch

    packages = {}
    for name in ("torch", "transformers", "sentence-transformers", "faiss-cpu",
                 "datasets", "scipy", "numpy", "pandas"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = {"available": torch.cuda.is_available()}
    if gpu["available"]:
        props = torch.cuda.get_device_properties(0)
        gpu.update({"name": props.name, "total_memory_bytes": props.total_memory,
                    "capability": f"{props.major}.{props.minor}",
                    "memory_allocated_bytes": torch.cuda.memory_allocated(0),
                    "memory_reserved_bytes": torch.cuda.memory_reserved(0)})
    return {"captured_at": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "platform": platform.platform(), "packages": packages,
            "cuda_runtime": torch.version.cuda, "gpu": gpu}


def verify(manifest: dict) -> list[str]:
    errors = []
    for entry in manifest["files"]:
        p = ROOT / entry["path"]
        if not p.is_file():
            errors.append(f"missing: {entry['path']}")
            continue
        if p.stat().st_size != entry["size"]:
            errors.append(f"size changed: {entry['path']}")
            continue
        if sha256(p) != entry["sha256"]:
            errors.append(f"hash changed: {entry['path']}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        if not MANIFEST.is_file():
            raise SystemExit(f"missing manifest: {MANIFEST}")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        errors = verify(manifest)
        if errors:
            raise SystemExit("freeze verification failed:\n" + "\n".join(errors))
        print(f"freeze check OK: {len(manifest['files'])} files unchanged")
        return

    files, excluded = protected_files()
    entries = []
    for i, path in enumerate(files, 1):
        entries.append(snapshot_entry(path))
        if i % 100 == 0:
            print(f"hashed {i}/{len(files)}")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "scope": "rev6 document, rev7 design, all legacy results, and non-cache legacy data",
        "files": entries,
        "excluded": excluded,
        "total_bytes": sum(x["size"] for x in entries),
    }
    write_json(MANIFEST, manifest)
    write_json(ROOT / "results_rev7/env/runtime_versions.json", runtime_record())

    config_path = ROOT / "models_local/qwen35-4b-bf16-text/config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    write_json(ROOT / "results_rev7/env/model_config.json", {
        "source": str(config_path.relative_to(ROOT)),
        "source_sha256": sha256(config_path),
        "model_type": config.get("model_type"),
        "text_config": text_config,
    })
    write_json(ROOT / "results_rev7/env/gpu_baseline.json", runtime_record()["gpu"])
    print(f"freeze snapshot: {len(entries)} files, {manifest['total_bytes']} bytes -> {MANIFEST}")


if __name__ == "__main__":
    main()
