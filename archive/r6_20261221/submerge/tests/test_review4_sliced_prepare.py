import json
from pathlib import Path

from scripts.rev7_review4_sliced_prepare import prepare_sliced
from submerge.eval.vllm_request_registry import load_prompt_registry
from submerge.workloads.course_qa import read_jsonl


ROOT = Path(__file__).resolve().parents[2]


def test_sliced_preparation_preserves_all_requests_and_registries(tmp_path):
    result = prepare_sliced(ROOT / "evidence/hybrid_native_eviction/full",
                            ROOT / "evidence/review4_closure/sliced_protocol.json", tmp_path / "sliced")
    assert result["status"] == "review4_sliced_preparation_frozen"
    assert result["components"] == 12
    assert len(result["measurement_request_ids"]) == 18
    for index in range(6):
        for component, expected_measurements in (("prefix", 1), ("fuzzy", 2)):
            root = tmp_path / "sliced/prepared_sliced" / f"micro_{index:02d}_{component}"
            workload = read_jsonl(root / "workload.jsonl")
            assert workload[0]["phase"] == "warmup"
            assert len(workload) == expected_measurements + 1
            manifest = json.loads((root / "manifest.json").read_text())
            assert manifest["component"] == component
            assert manifest["n_measurement"] == expected_measurements
            assert manifest["native_cache_eviction"] is True
            ids = {row["request_id"] for row in workload}
            for name in ("registry_final.json", "registry_prefix_audit.json"):
                registry = load_prompt_registry(root / name)
                assert {row.envelope.request_id for row in registry.registrations} == ids
            if component == "fuzzy":
                assert {row["request_id"] for row in workload if row["phase"] == "measurement"} == {
                    row["request_id"] for row in read_jsonl(
                        ROOT / f"evidence/hybrid_native_eviction/full/micro_{index:02d}/workload.jsonl")
                    if row["expected_path"] == "submerge"}
                no_warmup = read_jsonl(root / "workload_no_warmup.jsonl")
                assert len(no_warmup) == 2
                assert all(row["phase"] == "measurement" for row in no_warmup)
