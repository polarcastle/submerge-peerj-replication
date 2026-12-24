import hashlib
import json
from pathlib import Path

import pytest

from scripts.rev7_audit_quality_protocol import audit_quality
from submerge.serving.schema import token_ids_sha256


def _write(path: Path, value, jsonl=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        path.write_text("".join(json.dumps(row) + "\n" for row in value))
    else:
        path.write_text(json.dumps(value))


def _fixture(root: Path):
    protocol = {"model": "synthetic", "max_num_seqs": 1, "ignore_eos": False, "rK": 96, "rV": 128}
    protocol_sha = hashlib.sha256(json.dumps(protocol).encode()).hexdigest()
    workload = [{"sample_id": "a", "prompt_token_ids": [1, 2, 3], "prompt_tokens": 3},
                {"sample_id": "b", "prompt_token_ids": [4, 5, 6, 7], "prompt_tokens": 4}]
    _write(root / "protocol.json", protocol)
    _write(root / "workload.jsonl", workload, jsonl=True)
    _write(root / "comparison.json", {
        "model": "synthetic", "n_samples": 2, "same_prefill_schedule": True,
        "protocol_preregistered": True, "release_vs_continuous": {"all_outputs_identical": True}})
    _write(root / "native_reference/comparison.json", {
        "n_samples": 2, "exact_token_match_rate": 1.0, "exact_text_match_rate": 1.0,
        "mean_task_score_delta": 0.0})
    _write(root / "native_reference/summary.json", {"gpu_memory_used_mib_max": 13000})
    for arm in ("full", "continuous", "release"):
        records, states = [], []
        for request in workload:
            records.append({"sample_id": request["sample_id"], "cache_decode_steps": 4})
            content_hash = token_ids_sha256(request["prompt_token_ids"])
            for layer_idx in range(2):
                states.append({"layer": {"content_hash": content_hash, "layer_idx": layer_idx,
                                         "tokens": request["prompt_tokens"] + 4, "decode_steps": 4,
                                         "batch_size_max": 1, "role": "independent_svd",
                                         "compressed_bytes": 100 if arm != "full" else 200,
                                         "dense_reference_bytes": 0 if arm == "release" else 200},
                               "reference_storage_not_freed": arm != "release"})
        _write(root / arm / "summary.json", {
            "status": "task_quality_arm_complete", "n_samples": 2, "model": "synthetic",
            "max_num_seqs": 1, "rK": 96, "rV": 128, "ignore_eos": False,
            "protocol_sha256": protocol_sha, "gpu_memory_used_mib_max": 14000})
        _write(root / arm / "records.jsonl", records, jsonl=True)
        _write(root / arm / "state_audit.jsonl", [{"records": states}], jsonl=True)


def test_quality_protocol_audit_checks_layers_bytes_and_release(tmp_path):
    _fixture(tmp_path)
    _write(tmp_path / "dev/workload.jsonl",
           [{"sample_id": "dev", "prompt_token_ids": [9], "prompt_tokens": 1}], jsonl=True)
    result = audit_quality(tmp_path, expected_layers=2, development_root=tmp_path / "dev")
    assert result["status"] == "quality_protocol_audit_pass"
    assert result["state_records_checked_per_arm"] == 4
    assert result["release_dense_reference_bytes"] == 0
    assert result["logical_accounting"]["aggregate_compressed_over_dense"] == 0.5


def test_quality_protocol_audit_rejects_release_byte_mismatch(tmp_path):
    _fixture(tmp_path)
    path = tmp_path / "release/state_audit.jsonl"
    audits = [json.loads(line) for line in path.read_text().splitlines()]
    audits[0]["records"][0]["layer"]["compressed_bytes"] += 1
    _write(path, audits, jsonl=True)
    with pytest.raises(ValueError, match="compressed bytes differ"):
        audit_quality(tmp_path, expected_layers=2)
