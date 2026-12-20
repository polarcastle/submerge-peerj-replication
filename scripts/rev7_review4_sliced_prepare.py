#!/usr/bin/env python
"""Split the frozen r4 workload into single-document components after a memory warning."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.vllm_request_registry import load_prompt_registry
from submerge.workloads.course_qa import read_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subset_registry(source: Path, request_ids: set[str], destination: Path, *, audit: bool = False) -> None:
    payload = json.loads(source.read_text())
    rows = [row for row in payload["registrations"] if row["envelope"]["request_id"] in request_ids]
    if {row["envelope"]["request_id"] for row in rows} != request_ids:
        raise ValueError("component registry does not cover every selected request")
    if audit:
        for row in rows:
            row["master_request_id"] = row["envelope"]["request_id"]
            row["merge_policy"] = "prefix_only"
            row["layer_mask"] = None
            row["plan_sha256"] = None
    payload["registrations"] = rows
    payload["registry_kind"] = "single_document_native_audit" if audit else "single_document_frozen_plan"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    load_prompt_registry(destination)


def prepare_sliced(source: Path, protocol: Path, out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite sliced preparation")
    if json.loads(protocol.read_text())["status"] != "frozen_before_sliced_runtime_repeat":
        raise ValueError("sliced protocol is not frozen")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(protocol, out / "protocol.json")
    seen = []
    for index in range(6):
        original = source / f"micro_{index:02d}"
        workload = read_jsonl(original / "workload.jsonl")
        prefix = [row for row in workload if row["expected_path"] == "prefix_only"]
        fuzzy = [row for row in workload if row["expected_path"] == "submerge"]
        if len(prefix) != 2 or len(fuzzy) != 2:
            raise ValueError("unexpected original two-document micro-batch")
        for component in ("prefix", "fuzzy"):
            rows = prefix if component == "prefix" else [prefix[0]] + fuzzy
            if rows[0]["phase"] != "warmup" or any(row["phase"] != "measurement" for row in rows[1:]):
                raise ValueError("component phase ordering is invalid")
            selected = {row["request_id"] for row in rows}
            destination = out / "prepared_sliced" / f"micro_{index:02d}_{component}"
            destination.mkdir(parents=True)
            for folder in ("dataset", "plan"):
                for path in sorted((original / folder).iterdir()):
                    if path.is_file() and path.suffix in (".json", ".jsonl"):
                        target = destination / folder / path.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)
            (destination / "workload.jsonl").write_text("".join(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            if component == "fuzzy":
                (destination / "workload_no_warmup.jsonl").write_text("".join(
                    json.dumps(row, ensure_ascii=False) + "\n" for row in rows[1:]))
            subset_registry(original / "registry_final.json", selected,
                            destination / "registry_final.json")
            subset_registry(original / "registry_prefix_audit.json", selected,
                            destination / "registry_prefix_audit.json", audit=True)
            manifest = json.loads((original / "manifest.json").read_text())
            manifest.update({
                "component": component,
                "n_measurement": len(rows) - 1,
                "n_warmup": 1,
                "native_cache_eviction": True,
                "source_manifest_sha256": sha256(original / "manifest.json"),
                "source_workload_sha256": sha256(original / "workload.jsonl"),
                "source_registry_final_sha256": sha256(original / "registry_final.json"),
                "expected_native_prefix_hits": 1 if component == "prefix" else 0,
                "expected_fuzzy_resets": 2 if component == "fuzzy" else 0,
            })
            (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            seen.extend(row["request_id"] for row in rows if row["phase"] == "measurement")
    if len(seen) != 18 or len(set(seen)) != 18:
        raise ValueError("single-document components must preserve all 18 measurement requests once")
    result = {
        "status": "review4_sliced_preparation_frozen",
        "protocol_sha256": sha256(out / "protocol.json"),
        "components": 12,
        "documents": 12,
        "measurement_request_ids": seen,
        "samples_or_thresholds_changed": False,
        "feature_extraction_repeated": False,
    }
    (out / "preparation_sliced_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--protocol", default=str(ROOT / "evidence/review4_closure/sliced_protocol.json"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = prepare_sliced(Path(args.source), Path(args.protocol), Path(args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
