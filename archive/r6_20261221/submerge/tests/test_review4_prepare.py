import copy
import json
from pathlib import Path

from scripts.rev7_review4_prepare import LAYERS, independent_registry, prepare
from submerge.eval.course_qa_quality import select_quality_cohorts
from submerge.workloads.course_qa import read_jsonl


ROOT = Path(__file__).resolve().parents[2]


def test_forced_independent_registry_preserves_native_prefix_scope():
    source = json.loads((ROOT / "evidence/hybrid_native_eviction/full/micro_00/registry_final.json").read_text())
    before = copy.deepcopy(source)
    result = independent_registry(source)
    assert source == before
    fuzzy = [row for row in result["registrations"] if row["merge_policy"] == "frozen_rc_psm"]
    assert len(fuzzy) == 2
    for row in result["registrations"]:
        if row["merge_policy"] == "frozen_rc_psm":
            assert row["layer_mask"] == [[layer, False] for layer in LAYERS]
            assert row["plan_sha256"] != next(
                original["plan_sha256"] for original in source["registrations"]
                if original["envelope"]["request_id"] == row["envelope"]["request_id"])
        else:
            original = next(original for original in source["registrations"]
                            if original["envelope"]["request_id"] == row["envelope"]["request_id"])
            for field in ("merge_policy", "layer_mask", "plan_sha256"):
                assert row[field] == original[field]


def test_prepare_reuses_all_frozen_micro_batches(tmp_path):
    result = prepare(ROOT / "evidence/hybrid_native_eviction/full",
                     ROOT / "evidence/review4_closure/protocol.json", tmp_path / "run")
    assert result["status"] == "review4_closure_preparation_frozen"
    assert result["micro_batches"] == 6
    assert result["feature_extraction_repeated"] is False
    for index in range(6):
        path = tmp_path / "run/prepared" / f"micro_{index:02d}"
        assert (path / "dataset/requests.jsonl").is_file()
        assert (path / "registry_independent_fuzzy.json").is_file()
        pair_id = read_jsonl(path / "plan/plans.jsonl")[0]["cohort_id"]
        _, selected, _ = select_quality_cohorts(
            path / "dataset", "validation", selection="pairs", pair_ids={pair_id})
        assert len(selected) == 1
        assert len(selected[0]["request_ids"]) == 2
