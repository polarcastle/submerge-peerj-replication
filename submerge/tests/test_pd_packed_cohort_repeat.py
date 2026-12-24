import json

import pytest

from scripts.rev7_pd_packed_cohort_repeat import aggregate


def test_packed_cohort_repeat_checks_both_members_and_payloads(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps(
        {"representation": "packed_submerge_cohort"}))
    for index in range(2):
        root = tmp_path / f"round_{index:02d}"
        root.mkdir()
        state = {"status": "packed_cohort_pd_smoke_pass", "native_output_match": [True, True],
                 "gpu_memory_used_mib_max": 13000,
                 "consumer_nixl_transfer": {"bytes_transferred": 1000},
                 "compressed_control_channel": {"payload_bytes": 300},
                 "total_pd_payload_bytes": 1300,
                 "packed_cohort_state": {"logical_total_bytes": 1200,
                                         "packed_tensor_bytes": 1100}}
        (root / "run_state.json").write_text(json.dumps(state))
        for member in (0, 1):
            record = {"output_token_ids": [member, 2], "ttft_ms": 100.0,
                      "tpot_ms": 20.0, "e2e_ms": 150.0}
            (root / f"decode_record_{member}.json").write_text(json.dumps(record))
    result = aggregate(tmp_path, 2)
    assert result["status"] == "packed_cohort_pd_repeat_complete"
    assert result["total_payload_bytes"]["mean"] == 1300
    assert result["outputs_stable_and_match_native"] is True
    state["native_output_match"] = [True, False]
    (tmp_path / "round_00" / "run_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="repeat failed"):
        aggregate(tmp_path, 2)


def test_native_pair_repeat_uses_measured_native_payload(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps(
        {"representation": "native_full_kv_pair"}))
    root = tmp_path / "round_00"
    root.mkdir()
    state = {"status": "native_pair_pd_smoke_pass", "native_output_match": [True, True],
             "gpu_memory_used_mib_max": 13000,
             "consumer_nixl_transfer": {"bytes_transferred": 2000},
             "compressed_control_channel": {"payload_bytes": 0},
             "total_pd_payload_bytes": 2000, "packed_cohort_state": None}
    (root / "run_state.json").write_text(json.dumps(state))
    for member in (0, 1):
        (root / f"decode_record_{member}.json").write_text(json.dumps(
            {"output_token_ids": [member, 9], "ttft_ms": 100.0,
             "tpot_ms": 20.0, "e2e_ms": 150.0}))
    result = aggregate(tmp_path, 1)
    assert result["status"] == "native_pair_pd_repeat_complete"
    assert result["total_payload_bytes"]["mean"] == 2000
    assert result["logical_total_bytes"]["mean"] == 0
