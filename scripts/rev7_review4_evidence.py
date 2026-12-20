#!/usr/bin/env python
"""Package review-4 raw records, negative pilots and independently recomputed results."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce_hybrid_result import run as reproduce_hybrid
from reproduce_review4_result import run as reproduce_review4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(source: Path, out: Path, layer_source: Path, retrieval_source: Path,
            pilot_sources: list[Path], runtime_source: Path | None = None) -> dict:
    runtime_source = runtime_source or source
    if out.exists():
        unexpected = [path for path in out.rglob("*") if path.is_file()
                      and path.name not in ("protocol.json", "sliced_protocol.json",
                                            "sliced_protocol_correction.json")]
        if unexpected:
            raise FileExistsError("refuse to overwrite packaged review-4 evidence")
    if not (out / "protocol.json").is_file():
        raise FileNotFoundError("freeze the review-4 protocol before packaging")
    if sha256(source / "protocol.json") != sha256(out / "protocol.json"):
        raise ValueError("quality and packaged protocols differ")
    if (out / "sliced_protocol.json").is_file() \
            and sha256(runtime_source / "protocol.json") != sha256(out / "sliced_protocol.json"):
        raise ValueError("sliced runtime protocol differs from the packaged protocol")
    if reproduce_hybrid(ROOT)["status"] != "hybrid_native_eviction_micro_reproduction_pass":
        raise ValueError("original hybrid evidence is invalid")
    for path in (source / "quality_comparison.json", runtime_source / "runtime_partial_comparison.json",
                 runtime_source / "model_conversion_audit.json",
                 runtime_source / "sliced_protocol_correction.json",
                 source / "repeats/round_03/micro_03/hybrid/summary.json",
                 source / "repeats/round_03/micro_03/submerge_only/summary.json",
                 layer_source / "summary.json", layer_source / "layer_rows.jsonl",
                 retrieval_source / "summary.json", retrieval_source / "retrieval_vectors.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    files = []
    for name in ("protocol.json", "preparation_manifest.json", "quality_comparison.json",
                 "execution_quality.jsonl", "driver_quality.log"):
        files.append((source / name, Path(name)))
    for name in ("runtime_partial_comparison.json", "execution_repeat_sliced.jsonl",
                 "driver_repeat_sliced.log", "preparation_sliced_manifest.json"):
        files.append((runtime_source / name, Path(name)))
    files.append((runtime_source / "protocol.json", Path("sliced_protocol.json")))
    files.append((runtime_source / "sliced_protocol_correction.json", Path("sliced_protocol_correction.json")))
    files.append((runtime_source / "model_conversion_audit.json", Path("model_conversion_audit.json")))
    for arm in ("hybrid", "submerge_only"):
        files.append((source / f"repeats/round_03/micro_03/{arm}/summary.json",
                      Path("previous_failure") / f"{arm}_summary.json"))
    for owner, groups in ((source, ("prepared", "quality")),
                          (runtime_source, ("repeats", "prepared_sliced"))):
        for group in groups:
            for path in sorted((owner / group).rglob("*")):
                if path.is_file() and path.suffix in (".json", ".jsonl") \
                        and "feature_cache" not in path.parts:
                    files.append((path, Path("raw") / path.relative_to(owner)))
    for path in (layer_source / "summary.json", layer_source / "layer_rows.jsonl"):
        files.append((path, Path("layer_audit") / path.name))
    for path in (retrieval_source / "summary.json", retrieval_source / "retrieval_vectors.json"):
        files.append((path, Path("retrieval") / path.name))
    for pilot in pilot_sources:
        for name in ("driver_quality.log", "driver_repeat.log", "driver_repeat_sliced.log"):
            if (pilot / name).is_file():
                files.append((pilot / name, Path("pilots") / pilot.name / name))
        for path in sorted((pilot / "quality").rglob("summary.json")):
            files.append((path, Path("pilots") / pilot.name / "quality" / path.relative_to(pilot / "quality")))
    copied = []
    for path, relative in sorted(set(files), key=lambda item: item[1].as_posix()):
        if not path.is_file():
            raise FileNotFoundError(path)
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and sha256(destination) != sha256(path):
            raise ValueError(f"protocol or existing evidence differs: {relative}")
        if not destination.exists():
            shutil.copyfile(path, destination)
        copied.append({"path": relative.as_posix(), "bytes": path.stat().st_size,
                       "sha256": sha256(path)})
    reproduction = reproduce_review4(ROOT)
    (out / "reproduction.json").write_text(json.dumps(reproduction, ensure_ascii=False, indent=2) + "\n")
    result = {
        "status": "review4_closure_package_pass"
            if reproduction["status"] == "review4_closure_reproduction_pass"
            else "review4_closure_package_partial_memory_blocked",
        "n_files": len(copied), "files": copied,
        "protocol_sha256": sha256(out / "protocol.json"),
        "sliced_protocol_sha256": sha256(out / "sliced_protocol.json"),
        "sliced_protocol_correction_sha256": sha256(out / "sliced_protocol_correction.json"),
        "source_evidence_index_sha256": "e6fb367ff04c4c0062284ab3055a0540762b24bf61444fc239cacfe74f852bc3",
        "reproduction_status": reproduction["status"],
        "reproduction_sha256": sha256(out / "reproduction.json"),
        "quality_source": str(source), "runtime_source": str(runtime_source),
        "pilot_directories_retained": [pilot.name for pilot in pilot_sources],
        "negative_results_preserved": True,
        "human_review_performed": False,
        "feature_cache_included": False,
        "model_weights_included": False,
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
    }
    (out / "index.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--runtime_source", required=True)
    parser.add_argument("--out", default=str(ROOT / "evidence/review4_closure"))
    parser.add_argument("--layer_source", required=True)
    parser.add_argument("--retrieval_source", required=True)
    parser.add_argument("--pilot", action="append", default=[])
    args = parser.parse_args()
    result = package(Path(args.source), Path(args.out), Path(args.layer_source),
                     Path(args.retrieval_source), [Path(path) for path in args.pilot],
                     runtime_source=Path(args.runtime_source))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
