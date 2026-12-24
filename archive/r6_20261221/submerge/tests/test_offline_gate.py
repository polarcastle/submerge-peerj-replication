import json

from scripts.rev7_offline_gate import _e11_evidence, _lint_output_path, _optional_checks


def _evaluation(root):
    directory = root / "results_rev7/e11_criterion/evaluation_on_test"
    directory.mkdir(parents=True)
    for name in ("decisions.jsonl", "bootstrap.json", "frozen_thresholds.json"):
        (directory / name).write_text("{}\n")
    summary = {"status": "frozen_test_evaluation", "in_sample_calibration_and_evaluation": False,
               "n_evaluation": 2, "n_safe_evaluation": 1, "n_unsafe_evaluation": 1,
               "formal_400_400_gate_satisfied": False,
               "metrics": [{"method": "rev6_two_stage"}, {"method": "rc_psm"}]}
    (directory / "summary.json").write_text(json.dumps(summary))
    return directory / "summary.json"


def test_e11_evidence_validates_protocol_without_claiming_method_success(tmp_path):
    assert _e11_evidence(tmp_path)["status"] == "SKIP"
    summary_path = _evaluation(tmp_path)
    result = _e11_evidence(tmp_path)
    assert result["status"] == "PASS"
    assert "400-safe gate=False" in result["detail"]
    summary = json.loads(summary_path.read_text())
    summary["in_sample_calibration_and_evaluation"] = True
    summary_path.write_text(json.dumps(summary))
    assert _e11_evidence(tmp_path)["status"] == "FAIL"


def test_lint_output_path_uses_the_requested_manuscript_version():
    assert _lint_output_path("paper/SubMerge_SCI_Journal_Paper_EN_rev11.docx") == \
        "results_rev7/env/springer_lint_rev11.json"
    assert _lint_output_path("paper/SubMerge_SCI_Journal_Paper_EN_rev12.docx") == \
        "results_rev7/env/springer_lint_rev12.json"


def test_optional_checks_run_available_freeze_and_skip_unrequested_gpu(tmp_path, monkeypatch):
    (tmp_path / "results_rev7/env").mkdir(parents=True)
    (tmp_path / "results_rev7/env/freeze_snapshot.json").write_text("{}")
    (tmp_path / "results").mkdir()
    (tmp_path / "SubMerge_SCI_Journal_Paper_EN_rev6.docx").write_text("frozen")
    (tmp_path / "SubMerge_新创新点与实验方案_rev7.md").write_text("frozen")
    calls = []

    def fake_run(cmd, timeout=300):
        calls.append(cmd)
        return {"returncode": 0, "tail": "243 files unchanged", "stderr_tail": ""}

    monkeypatch.setattr("scripts.rev7_offline_gate.run_cmd", fake_run)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    checks = _optional_checks(False, "unused", tmp_path)
    assert checks[0]["status"] == "PASS"
    assert calls[0][-2:] == ["scripts/rev7_freeze.py", "--verify"]
    model = next(row for row in checks if row["name"].startswith("check_model.py"))
    assert model["status"] == "SKIP"
    assert "not requested" in model["detail"]


def test_explicit_gpu_check_does_not_silently_skip_missing_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    checks = _optional_checks(True, "unused", tmp_path)
    model = next(row for row in checks if row["name"].startswith("check_model.py"))
    assert model["status"] == "FAIL"
    assert "CUDA is unavailable" in model["detail"]
