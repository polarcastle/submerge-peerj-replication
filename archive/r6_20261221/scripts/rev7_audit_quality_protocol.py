#!/usr/bin/env python
"""Audit frozen bounded quality protocols without rerunning model generation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.serving.schema import token_ids_sha256


def _read(path: Path):
    return json.loads(path.read_text())


def _rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_quality(root: Path, expected_layers: int = 36,
                  development_root: Path | None = None) -> dict:
    root = Path(root)
    protocol = _read(root / "protocol.json")
    comparison = _read(root / "comparison.json")
    native = _read(root / "native_reference/comparison.json")
    native_summary = _read(root / "native_reference/summary.json")
    workload = _rows(root / "workload.jsonl")
    n_samples = len(workload)
    _require(comparison["n_samples"] == n_samples == native["n_samples"], "sample count mismatch")
    _require(native["exact_token_match_rate"] == native["exact_text_match_rate"] == 1.0
             and native["mean_task_score_delta"] == 0.0, "native/FullKV mismatch")
    _require(comparison["same_prefill_schedule"] and comparison["protocol_preregistered"],
             "quality schedule or preregistration failed")
    _require(protocol["model"] == comparison["model"] and protocol["max_num_seqs"] == 1,
             "model or serial protocol changed")
    _require(protocol["ignore_eos"] is False and comparison["release_vs_continuous"]["all_outputs_identical"],
             "EOS protocol or release equivalence changed")
    arm_results = {}
    all_memory = {}
    for arm in ("full", "continuous", "release"):
        summary = _read(root / arm / "summary.json")
        records = _rows(root / arm / "records.jsonl")
        audits = _rows(root / arm / "state_audit.jsonl")
        _require(summary["status"] == "task_quality_arm_complete" and summary["n_samples"] == n_samples,
                 f"incomplete {arm} arm")
        _require(summary["model"] == protocol["model"] and summary["max_num_seqs"] == 1
                 and summary["rK"] == protocol["rK"] and summary["rV"] == protocol["rV"]
                 and summary["ignore_eos"] is False
                 and summary["protocol_sha256"] == hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest(),
                 f"{arm} protocol changed")
        _require(summary["gpu_memory_used_mib_max"] <= 14336, f"{arm} exceeds memory warning")
        all_memory[arm] = summary["gpu_memory_used_mib_max"]
        record_by_id = {row["sample_id"]: row for row in records}
        _require(set(record_by_id) == {row["sample_id"] for row in workload}, f"{arm} sample IDs differ")
        states = [record for audit in audits for record in audit["records"]]
        _require(len(states) == n_samples * expected_layers, f"{arm} state count mismatch")
        by_hash = {token_ids_sha256(row["prompt_token_ids"]): row for row in workload}
        per_request_layer = {}
        for state in states:
            layer = state["layer"]
            _require(layer["content_hash"] in by_hash, f"unregistered {arm} state")
            request = by_hash[layer["content_hash"]]
            output = record_by_id[request["sample_id"]]
            _require(layer["tokens"] == request["prompt_tokens"] + output["cache_decode_steps"]
                     and layer["decode_steps"] == output["cache_decode_steps"]
                     and layer["batch_size_max"] == 1 and layer["role"] == "independent_svd",
                     f"invalid {arm} decode lifecycle")
            _require((state["dense_reference_released"] if "dense_reference_released" in state
                      else not state["reference_storage_not_freed"]) is (arm == "release"),
                     f"invalid {arm} reference-release flag")
            _require((layer["dense_reference_bytes"] == 0) is (arm == "release"),
                     f"invalid {arm} dense-reference bytes")
            key = (layer["content_hash"], layer["layer_idx"])
            _require(key not in per_request_layer, f"duplicate {arm} state")
            per_request_layer[key] = layer
        _require(len(per_request_layer) == n_samples * expected_layers
                 and {key[1] for key in per_request_layer} == set(range(expected_layers)),
                 f"missing {arm} layer states")
        compressed = sum(row["compressed_bytes"] for row in per_request_layer.values())
        dense = sum(row["dense_reference_bytes"] for row in per_request_layer.values())
        ratios = [row["compressed_bytes"] / row["dense_reference_bytes"]
                  for row in per_request_layer.values() if row["dense_reference_bytes"] > 0]
        arm_results[arm] = {"state_records": len(states), "compressed_bytes": compressed,
                            "dense_reference_bytes": dense,
                            "compressed_over_dense": compressed / dense if dense else None,
                            "min_request_layer_ratio": min(ratios) if ratios else None,
                            "max_request_layer_ratio": max(ratios) if ratios else None,
                            "states": {f"{key[0]}/{key[1]}": row["compressed_bytes"]
                                       for key, row in per_request_layer.items()}}
    for key, continuous in arm_results["continuous"]["states"].items():
        _require(continuous == arm_results["release"]["states"][key],
                 f"continuous/release compressed bytes differ: {key}")
    if development_root is not None:
        development = _rows(Path(development_root) / "workload.jsonl")
        dev_ids = {row["sample_id"] for row in development}
        eval_ids = {row["sample_id"] for row in workload}
        dev_prompts = {token_ids_sha256(row["prompt_token_ids"]) for row in development}
        eval_prompts = {token_ids_sha256(row["prompt_token_ids"]) for row in workload}
        _require(not dev_ids & eval_ids and not dev_prompts & eval_prompts,
                 "development/evaluation overlap")
    else:
        dev_ids, eval_ids = set(), set()
    return {
        "status": "quality_protocol_audit_pass", "model": protocol["model"],
        "n_samples": n_samples, "full_attention_layers": expected_layers,
        "state_records_checked_per_arm": n_samples * expected_layers,
        "native_exact_token_match_rate": native["exact_token_match_rate"],
        "native_exact_text_match_rate": native["exact_text_match_rate"],
        "native_mean_task_score_delta": native["mean_task_score_delta"],
        "native_gpu_memory_used_mib_max": native_summary["gpu_memory_used_mib_max"],
        "memory_gate_pass": True, "whole_card_memory_observation_mib": all_memory,
        "natural_eos_decode_counts_checked": True,
        "arms": {arm: {key: value for key, value in result.items() if key != "states"}
                 for arm, result in arm_results.items()},
        "release_compressed_equals_continuous_for_every_request_layer": True,
        "release_dense_reference_bytes": arm_results["release"]["dense_reference_bytes"],
        "logical_accounting": {
            "aggregate_compressed_over_dense": arm_results["continuous"]["compressed_over_dense"],
            "min_request_layer_compressed_over_dense": arm_results["continuous"]["min_request_layer_ratio"],
            "max_request_layer_compressed_over_dense": arm_results["continuous"]["max_request_layer_ratio"],
            "scope": "includes per-request K/V bases; logical bytes, not physical pool or stable capacity"},
        "sample_separation": {"development_root": None if development_root is None else str(development_root),
                              "sample_id_overlap": sorted(dev_ids & eval_ids),
                              "prompt_content_overlap_with_development": False if development_root else None,
                              "sample_level_holdout_only": development_root is not None,
                              "rank_or_threshold_reselection": False},
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in {"protocol": root / "protocol.json",
                                             "comparison": root / "comparison.json",
                                             "native_comparison": root / "native_reference/comparison.json"}.items()},
        "task_metric_gate_not_frozen": True,
        "physical_memory_saving_claimed": False, "production_performance_claim_allowed": False,
        "scope": "bounded LongBench-derived quality; not the full official benchmark or publication-readiness claim",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality_root", required=True)
    parser.add_argument("--development_root", default=None)
    parser.add_argument("--expected_layers", type=int, default=36)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite protocol audit: {out}")
    result = audit_quality(Path(args.quality_root), args.expected_layers, args.development_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "n_samples", "state_records_checked_per_arm",
        "native_exact_token_match_rate", "whole_card_memory_observation_mib",
        "release_dense_reference_bytes", "logical_accounting")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
