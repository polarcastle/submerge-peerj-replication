import json

import pytest

from reproduce_aligned_pd_result import reproduce


def distribution(value):
    return {"mean": value, "n": 10}


def test_aligned_reproduction_recomputes_metrics_from_ten_rounds(tmp_path):
    evidence = tmp_path / "evidence" / "pd_aligned"
    evidence.mkdir(parents=True)
    def write(name, value):
        (evidence / name).write_text(json.dumps(value))
    write("native_bf16_summary.json", {"status": "pd_nixl_repeat_complete",
        "n_independent_process_pairs": 10, "outputs_stable_and_match_aggregate": True,
        "consumer_nixl_bytes_transferred": distribution(108134400)})
    write("native_fp8_transfer_audit.json", {"status": "pd_transfer_audit_pass",
        "n_rounds": 10, "bytes_transferred": distribution(87162880)})
    write("independent_summary.json", {"status": "pd_nixl_repeat_complete",
        "n_independent_process_pairs": 10, "outputs_stable_and_match_aggregate": True,
        "consumer_nixl_bytes_transferred": distribution(78774272)})
    independent_rounds = [{"total_payload_bytes": 82454011, "nixl_bytes": 78774272,
        "control_bytes": 3679739, "dense_reference_bytes": 0, "latent_transfer_exact": True}
        for _ in range(10)]
    (evidence / "independent_rounds.jsonl").write_text("\n".join(
        json.dumps(row) for row in independent_rounds) + "\n")
    write("native_prefix_summary.json", {"status": "pd_nixl_repeat_complete",
        "n_independent_process_pairs": 10, "outputs_stable_and_match_aggregate": True,
        "consumer_nixl_bytes_transferred": distribution(70385664)})
    (evidence / "native_prefix_rounds.jsonl").write_text("\n".join(json.dumps(
        {"producer_local_hits": 1152, "consumer_local_hits": 1152}) for _ in range(10)) + "\n")
    write("packed_independent_summary.json", {"status": "packed_cohort_pd_repeat_complete",
        "n_independent_process_pairs": 10, "outputs_stable_and_match_native": True,
        "total_payload_bytes": distribution(101540985)})
    write("packed_cohort_summary.json", {"status": "packed_cohort_pd_repeat_complete",
        "n_independent_process_pairs": 10, "outputs_stable_and_match_native": True,
        "total_payload_bytes": distribution(98964122)})
    write("pool224_summary.json", {"status": "pd_nixl_repeat_complete",
        "n_independent_process_pairs": 10, "outputs_stable_and_match_aggregate": True})
    write("validation_negative_audit.json", {"status": "pd_validation_negative_replicated",
        "checks": {"frozen_outputs_stable": True}, "frozen_quality_gate_pass": False,
        "frozen_total_payload_bytes": [98953135, 98953135, 98953135]})
    write("pool224_protocol.json", {"kv_cache_memory_bytes": 224 * 2**20})
    write("native_bf16_protocol.json", {"kv_cache_memory_bytes": 256 * 2**20})
    write("pool224_native_failure.json", {"status": "pd_nixl_smoke_failed"})
    result = reproduce(tmp_path)
    assert result["status"] == "submerge_aligned_pd_reproduction_pass"
    assert result["metrics"]["independent_vs_native_bf16"] == pytest.approx(0.2374858416933002)
    assert result["metrics"]["packed_cohort_vs_same_transport_independent"] == pytest.approx(
        0.025377565521941706)
    assert result["metrics"]["pool224_reserved_reduction_per_engine"] == pytest.approx(0.125)
