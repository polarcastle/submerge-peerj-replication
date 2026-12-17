import hashlib
import json

from scripts.rev7_rank_quality_select import audit_evaluation, select_rank


def test_rank_selection_uses_development_rule_and_preserves_sources(tmp_path):
    candidates = []
    for tag, mean, minimum in (("base", 0.70, 0.60), ("high", 0.80, 0.50), ("larger", 0.80, 0.60)):
        directory = tmp_path / tag
        directory.mkdir()
        (directory / "workload.jsonl").write_text("sample\n")
        (directory / "protocol.json").write_text(json.dumps({
            "split": "development", "sample_offset": 8, "rK": 96, "rV": 128,
            "ignore_eos": False,
            "workload_sha256": hashlib.sha256((directory / "workload.jsonl").read_bytes()).hexdigest(),
        }))
        (directory / "comparison.json").write_text(json.dumps({
            "status": "task_quality_comparison_complete", "same_prefill_schedule": True,
            "protocol_preregistered": True,
            "release_vs_continuous": {"all_outputs_identical": True},
            "arm_metrics": {"continuous": {
                "mean_quality_vs_fullkv": mean, "min_quality_vs_fullkv": minimum,
                "mean_task_score": 0.4, "output_agreement_gate_pass": False}},
        }))
        candidates.append({"tag": tag, "rK": 96, "rV": 128, "out_dir": str(directory)})
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({
        "selection_rule": {"primary": "mean_quality_vs_fullkv_desc",
                           "secondary": "min_quality_vs_fullkv_desc",
                           "tie_break": "rank_sum_asc"},
        "development_sample_offset": 8, "evaluation_sample_offset": 16,
        "candidates": candidates,
    }))
    result = select_rank(protocol)
    assert result["status"] == "rank_selection_frozen"
    assert result["selected"]["tag"] == "larger"
    assert result["heldout_reselection_allowed"] is False
    assert result["evaluation_sample_offset"] == 16
    assert len(result["candidate_metrics"][0]["comparison_sha256"]) == 64
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(result))
    evaluation_protocol = tmp_path / "evaluation_protocol.json"
    evaluation_protocol.write_text(json.dumps({
        "split": "evaluation", "sample_offset": 16,
        "selected": {"tag": "larger", "rK": 96, "rV": 128},
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "reselection_allowed": False,
    }))
    audit = audit_evaluation(selection_path, evaluation_protocol,
                             tmp_path / "larger" / "comparison.json")
    assert audit["status"] == "rank_evaluation_audit_pass"
    assert audit["reselection_performed"] is False
    assert audit["selected"]["tag"] == "larger"
