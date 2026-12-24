#!/usr/bin/env python
"""Package the audited native-eviction hybrid experiment without model/feature caches."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import canonical_instruction_text


def run(source: Path, out: Path, protocol: Path, vector_source: Path | None = None) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite packaged hybrid evidence")
    out.mkdir(parents=True, exist_ok=True)
    comparison = json.loads((source / "comparison.json").read_text())
    if not comparison["path_output_gate_pass"] or not comparison["memory_warning_gate_pass"]:
        raise ValueError("only a fully audited hybrid comparison can be packaged")
    micros = sorted(path for path in source.glob("micro_*") if path.is_dir())
    bases = micros if micros else [source]
    files = ["comparison.json", "remote_driver.log"]
    for base in bases:
        prefix = base.name if micros else ""
        relative_base = f"{prefix}/" if prefix else ""
        files.extend(relative_base + name for name in (
            "manifest.json", "workload.jsonl", "registry_final.json",
            "registry_prefix_audit.json", "dataset/protocol.json", "dataset/requests.jsonl",
            "dataset/prefix_requests.jsonl", "dataset/pairs.jsonl", "plan/plans.jsonl",
            "plan/plan_manifest.json", "features/summary.json"))
        for arm in ("prefix_only", "submerge_only", "hybrid"):
            files.extend(f"{relative_base}{arm}/{name}"
                         for name in ("summary.json", "records.jsonl", "workload.jsonl"))
        for arm in ("hybrid", "submerge_only"):
            files.extend(str(path.relative_to(source))
                         for path in (base / arm / "shadow").glob("block_*/layer_*.json"))
        for arm in ("prefix_only", "hybrid"):
            files.append(f"{relative_base}{arm}/shadow/prefix_events.jsonl")
    vector_root = vector_source or source
    variant_name = "vector_index_context_only_canonical" \
        if (vector_root / "vector_index_context_only_canonical/summary.json").is_file() \
        else "vector_index_context_only"
    vector_prompt_match = None
    raw_prompt_match = None
    canonical_prompt_match = None
    if micros:
        def prompt_hashes(root, roots, normalize=False):
            output = {}
            for base in roots:
                for name in ("requests.jsonl", "prefix_requests.jsonl"):
                    for row in map(json.loads, (base / "dataset" / name).read_text().splitlines()):
                        text = row["prompt_text"]
                        if normalize:
                            text = canonical_instruction_text(text)
                        output[row["request_id"]] = hashlib.sha256(text.encode()).hexdigest()
            return output
        raw_prompt_match = prompt_hashes(source, bases) == prompt_hashes(vector_root, [vector_root])
        canonical = json.loads((vector_root / variant_name / "summary.json").read_text()) \
            if (vector_root / variant_name / "summary.json").is_file() else {}
        if canonical.get("canonicalize_instruction"):
            canonical_prompt_match = prompt_hashes(source, bases, normalize=True) \
                == prompt_hashes(vector_root, [vector_root], normalize=True)
            if not canonical_prompt_match:
                raise ValueError("canonical vector input prompts differ from the micro-batch prompts")
        vector_prompt_match = canonical_prompt_match if canonical_prompt_match is not None else raw_prompt_match
        if not vector_prompt_match:
            raise ValueError("vector input prompts differ from the micro-batch prompts")
    files.extend(str(path) for path in (
        "vector_index/summary.json", "vector_index/plans.jsonl",
        "vector_index/embeddings.npz", "vector_index/candidate_snapshot/manifest.json",
        "vector_index/candidate_snapshot/vectors.npy"))
    if (vector_root / variant_name / "summary.json").is_file():
        files.extend(f"{variant_name}/{name}" for name in (
            "summary.json", "plans.jsonl", "embeddings.npz",
            "candidate_snapshot/manifest.json", "candidate_snapshot/vectors.npy"))
        if (vector_root / variant_name / "canonicalization.json").is_file():
            files.append(f"{variant_name}/canonicalization.json")
    if (source / "recovery_driver.log").is_file():
        files.append("recovery_driver.log")
    copied = []
    for relative in sorted(set(files)):
        path = (vector_root if relative.startswith("vector_index/") else source) / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        copied.append({"path": relative, "bytes": path.stat().st_size,
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    protocol_bytes = protocol.read_bytes()
    (out / "protocol.json").write_bytes(protocol_bytes)
    copied.append({"path": "protocol.json", "bytes": len(protocol_bytes),
                   "sha256": hashlib.sha256(protocol_bytes).hexdigest()})
    result = {"status": "hybrid_native_eviction_evidence_package_pass",
                  "n_files": len(copied), "files": copied,
                  "n_documents": 12, "n_fuzzy_cohorts": 6,
                  "vector_source": str(vector_root),
                  "vector_candidate_fields": "context" if (vector_root / variant_name / "summary.json").is_file()
                      else "context_question",
                  "vector_input_prompt_sha256_match": vector_prompt_match,
                  "vector_raw_prompt_sha256_match": raw_prompt_match,
                  "vector_input_canonical_prompt_sha256_match": canonical_prompt_match,
                  "path_output_gate_pass": True, "memory_warning_gate_pass": True,
                  "feature_cache_included": False, "model_weights_included": False,
                  "physical_memory_saving_claimed": False}
    (out / "index.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--vector_source", default=None)
    args = parser.parse_args()
    result = run(Path(args.source), Path(args.out), Path(args.protocol),
                 Path(args.vector_source) if args.vector_source else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
