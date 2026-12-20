#!/usr/bin/env python
"""Prepare the frozen review-4 controls without repeating feature extraction."""
import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce_hybrid_result import run as reproduce_hybrid
from submerge.eval.vllm_request_registry import load_prompt_registry
from submerge.serving.schema import token_ids_sha256
from submerge.workloads.course_qa import read_jsonl

LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
SOURCE_INDEX_SHA256 = "e6fb367ff04c4c0062284ab3055a0540762b24bf61444fc239cacfe74f852bc3"
SOURCE_PROTOCOL_SHA256 = "a18696aa865ae206c3e85deb87b29cb21962d991507cdfc79b35a651895f0fcc"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_registry(payload: dict) -> dict:
    result = copy.deepcopy(payload)
    fuzzy = [row for row in result["registrations"] if row.get("merge_policy") == "frozen_rc_psm"]
    if len(fuzzy) != 2:
        raise ValueError("each micro-batch requires one fuzzy master and one fuzzy member")
    for row in fuzzy:
        mask = [[layer, False] for layer in LAYERS]
        row["layer_mask"] = mask
        row["plan_sha256"] = hashlib.sha256(json.dumps({
            "source_plan_sha256": row["plan_sha256"],
            "forced_independent_layer_mask": mask,
        }, sort_keys=True).encode()).hexdigest()
    result["registry_kind"] = "native_prefix_plus_forced_independent_fuzzy_svd"
    result["source_registry_sha256"] = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return result


def prepare(source: Path, protocol: Path, out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite a prepared review-4 experiment")
    if sha256(source / "index.json") != SOURCE_INDEX_SHA256 \
            or sha256(source / "protocol.json") != SOURCE_PROTOCOL_SHA256:
        raise ValueError("source evidence does not match the frozen r4 inventory")
    reproduced = reproduce_hybrid(ROOT)
    expected_status = "hybrid_native_eviction_micro_reproduction_pass"
    if reproduced["status"] != expected_status:
        raise ValueError("the original hybrid evidence must pass independent reproduction")
    frozen_protocol = json.loads(protocol.read_text())
    if frozen_protocol["status"] != "frozen_before_review4_closure_experiments" \
            or frozen_protocol["source_evidence"]["index_sha256"] != SOURCE_INDEX_SHA256 \
            or frozen_protocol["runtime_repeats"]["rounds"] != 5:
        raise ValueError("invalid review-4 closure protocol")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(protocol, out / "protocol.json")
    copies = []
    for index in range(6):
        original = source / f"micro_{index:02d}"
        destination = out / "prepared" / f"micro_{index:02d}"
        for name in ("manifest.json", "workload.jsonl", "registry_final.json", "registry_prefix_audit.json"):
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original / name, target)
            copies.append(str(target.relative_to(out)))
        for folder in ("dataset", "plan"):
            for path in sorted((original / folder).iterdir()):
                if path.is_file() and path.suffix in (".json", ".jsonl"):
                    target = destination / folder / path.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                    copies.append(str(target.relative_to(out)))
        registry = load_prompt_registry(destination / "registry_final.json")
        for row in read_jsonl(destination / "workload.jsonl"):
            if row["phase"] != "measurement" or row["expected_path"] != "submerge":
                continue
            registration = registry.lookup(row["prompt_token_ids"])
            if registration is None or registration.content_hash != token_ids_sha256(row["prompt_token_ids"]):
                raise ValueError("frozen fuzzy prompt is not registered")
        original_registry = json.loads((destination / "registry_final.json").read_text())
        independent = independent_registry(original_registry)
        independent_path = destination / "registry_independent_fuzzy.json"
        independent_path.write_text(json.dumps(independent, ensure_ascii=False, indent=2) + "\n")
        checked = load_prompt_registry(independent_path)
        for registration in checked.registrations:
            if registration.merge_policy == "frozen_rc_psm" \
                    and (registration.layer_mask is None
                         or any(keep for _, keep in registration.layer_mask)):
                raise ValueError("independent baseline contains an enabled merge layer")
    result = {
        "status": "review4_closure_preparation_frozen",
        "protocol_sha256": sha256(out / "protocol.json"),
        "source_index_sha256": SOURCE_INDEX_SHA256,
        "source_protocol_sha256": SOURCE_PROTOCOL_SHA256,
        "source_reproduction_status": reproduced["status"],
        "micro_batches": 6,
        "documents": 12,
        "copied_files": copies,
        "feature_extraction_repeated": False,
        "threshold_or_rank_changed": False,
    }
    (out / "preparation_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--protocol", default=str(ROOT / "evidence/review4_closure/protocol.json"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = prepare(Path(args.source), Path(args.protocol), Path(args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
