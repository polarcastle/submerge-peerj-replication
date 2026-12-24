import json
import time
from types import SimpleNamespace

import pytest

from scripts.rev7_vllm_task_quality import (audit_shadow_records, build_workload,
                                            compare_quality, prepare_registry,
                                            _collect_pair_shadow, _quality_inference,
                                            _expected_decode_steps, _start_memory_monitor,
                                            _quality_llm_options)


def test_quality_workload_keeps_answers_and_bounded_chat_tokens(monkeypatch):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return {"input_ids": list(range(20))}

    samples = [{"sample_id": f"hotpotqa_{index}", "task": "hotpotqa", "prompt": "question",
                "answers": ["answer"], "all_classes": None, "max_gen": 32,
                "truncated": False, "orig_len": 8, "kept_len": 8} for index in range(2)]
    monkeypatch.setattr("scripts.rev7_vllm_task_quality.load_longbench",
                        lambda *args, **kwargs: samples)
    rows = build_workload(Tokenizer(), "model", ["hotpotqa"], 2, 12, 8)
    assert rows[0]["answers"] == ["answer"]
    assert rows[0]["official_max_gen"] == 32
    assert rows[0]["generation_limit"] == 8
    assert rows[0]["prompt_tokens"] == 12
    assert rows[0]["prompt_token_ids"] == list(range(6)) + list(range(14, 20))


def test_quality_shadow_audit_checks_arm_and_lifecycle(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": {}}}))
    (model / "tokenizer_config.json").write_text("{}")
    workload = [{"sample_id": name, "prompt_token_ids": ids}
                for name, ids in (("a", [1, 2]), ("b", [3, 4]), ("c", [5, 6]))]
    registry = prepare_registry(workload, str(model), tmp_path / "registry.json", "template")
    for index, registration in enumerate(registry.registrations, 1):
        path = tmp_path / f"block_{index}_generation_1"
        path.mkdir(exist_ok=True)
        record = {
            "latent_backing_bound": True, "production_compression_enabled": True,
            "native_paged_attention_bypassed": True, "reference_storage_not_freed": False,
            "active_merge_enabled": False,
            "layer": {"layer_idx": 3, "content_hash": registration.content_hash,
                      "tokens": 2 + index, "decode_steps": index, "prefill_count": 2,
                      "batch_size_max": 2, "role": "independent_svd"},
        }
        (path / "layer_3.json").write_text(json.dumps(record))
    assert len(audit_shadow_records(tmp_path, registry, "release", [3], 4, 2,
                                    sample_ids={"a", "b"},
                                    output_token_counts={"a": 2, "b": 3})) == 2
    with pytest.raises(ValueError, match="arm protocol"):
        audit_shadow_records(tmp_path, registry, "full", [3], 4, 2,
                             sample_ids={"a", "b"}, output_token_counts={"a": 2, "b": 3})


def _quality_arm(root, arm, texts, max_num_seqs=2):
    directory = root / arm
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps({
        "status": "task_quality_arm_complete", "model": "model", "tasks": ["hotpotqa"],
        "max_num_seqs": max_num_seqs}))
    (directory / "gdn_metadata.jsonl").write_text(json.dumps({
        "event": "prepare_inputs", "request_ids": ["0", "1"],
        "num_tokens": 20, "query_start_loc": [0, 10, 20]}) + "\n")
    rows = [{"sample_id": sample_id, "task": "hotpotqa", "prompt_tokens": 10,
             "output_tokens": 2, "output_token_ids": [1, 2] if text == "alpha beta" else [1],
             "output_text": text, "task_score": score}
            for sample_id, text, score in zip(("a", "b"), texts,
                                               (1.0, 0.5) if arm != "release" else (0.5, 0.5))]
    (directory / "records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    if max_num_seqs == 1:
        audits = [{"pair_start": index, "sample_ids": [sample_id],
                   "schedule": [{"num_tokens": 10, "query_start_loc": [0, 10]}],
                   "records": []}
                  for index, sample_id in enumerate(("a", "b"))]
        (directory / "state_audit.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in audits))
    else:
        (directory / "state_audit.jsonl").write_text(json.dumps({
            "pair_start": 0, "schedule": [{"num_tokens": 20, "query_start_loc": [0, 10, 20]}],
            "records": []}) + "\n")


def test_quality_comparison_separates_task_metric_and_output_agreement(tmp_path):
    _quality_arm(tmp_path, "full", ["alpha beta", "alpha beta"])
    _quality_arm(tmp_path, "continuous", ["alpha beta", "alpha beta"])
    _quality_arm(tmp_path, "release", ["alpha", "alpha beta"])
    result = compare_quality(tmp_path)
    assert result["status"] == "task_quality_comparison_complete"
    assert result["same_prefill_schedule"] is True
    assert result["arm_metrics"]["continuous"]["output_agreement_gate_pass"] is True
    assert result["arm_metrics"]["release"]["output_agreement_gate_pass"] is False
    assert result["arm_metrics"]["continuous"]["by_task"]["hotpotqa"]["n"] == 2
    assert result["release_vs_continuous"]["all_outputs_identical"] is False
    assert result["protocol_preregistered"] is False
    assert result["records"][0]["release_task_score_delta"] == -0.5
    assert result["task_metric_gate_not_frozen"] is True
    assert result["physical_memory_saving_claimed"] is False


def test_collect_pair_shadow_archives_only_finished_request_directories(tmp_path):
    source = tmp_path / "block_4_generation_1"
    source.mkdir()
    (source / "layer_3.json").write_text("{}")
    destination = tmp_path / "pair_0000_attempt_0"
    _collect_pair_shadow(tmp_path, destination)
    assert (destination / "block_4_generation_1" / "layer_3.json").is_file()
    assert not source.exists()


def test_workload_sample_offset_separates_development_and_evaluation(monkeypatch):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": list(range(20))}

    samples = [{"sample_id": f"hotpotqa_{index}", "task": "hotpotqa", "prompt": "question",
                "answers": ["answer"], "all_classes": None, "max_gen": 32,
                "truncated": False, "orig_len": 8, "kept_len": 8} for index in range(4)]
    monkeypatch.setattr("scripts.rev7_vllm_task_quality.load_longbench",
                        lambda *args, **kwargs: samples)
    rows = build_workload(Tokenizer(), "model", ["hotpotqa"], 2, 512, 64,
                          sample_offset=2)
    assert [row["sample_id"] for row in rows] == ["hotpotqa_2", "hotpotqa_3"]


def test_summary_workload_supports_rouge_and_selected_context(monkeypatch):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": list(range(20))}

    samples = [{"sample_id": f"gov_report_{index}", "task": "gov_report", "prompt": "report",
                "answers": ["summary"], "all_classes": None, "max_gen": 512,
                "truncated": False, "orig_len": 6, "kept_len": 6} for index in range(2)]
    monkeypatch.setattr("scripts.rev7_vllm_task_quality.load_longbench",
                        lambda *args, **kwargs: samples)
    rows = build_workload(Tokenizer(), "model", ["gov_report"], 2, 2048, 128,
                          max_model_len=2304)
    assert rows[0]["task_metric"] == "rouge_l_percent"
    assert rows[0]["official_max_gen"] == 512
    assert rows[0]["prompt_tokens"] == 20


def test_memory_monitor_records_bounded_whole_card_observation(tmp_path, monkeypatch):
    from scripts.rev7_vllm_server_bench import GPUMemoryMonitor
    monkeypatch.setattr("scripts.rev7_vllm_task_quality.GPUMemoryMonitor",
                        lambda: GPUMemoryMonitor(query_fn=lambda: 123))
    monitor, finish = _start_memory_monitor(tmp_path)
    deadline = time.monotonic() + 5
    while not monitor.values and time.monotonic() < deadline:
        time.sleep(0.01)
    assert monitor.values
    result = finish()
    assert result["gpu_memory_used_mib_max"] == 123
    assert json.loads((tmp_path / "memory.json").read_text())["scope"].startswith("whole-card")
    assert "not process-only peak" in result["scope"]


def test_expected_decode_steps_distinguishes_length_and_terminal_stop():
    stopped = SimpleNamespace(token_ids=[38, 248046], finish_reason="stop")
    fixed = SimpleNamespace(token_ids=[38, 39], finish_reason="length")
    empty = SimpleNamespace(token_ids=[], finish_reason="stop")
    assert _expected_decode_steps(stopped, {248044, 248046}) == 2
    assert _expected_decode_steps(fixed, {248044, 248046}) == 1
    assert _expected_decode_steps(empty, {248044, 248046}) == 0


def test_quality_inference_uses_task_stratified_paired_bootstrap():
    rows = [{"task": "hotpotqa" if index < 8 else "multifieldqa_en",
             "continuous_task_score_delta": 0.25, "release_task_score_delta": 0.25,
             "continuous_quality_vs_fullkv": 0.8, "release_quality_vs_fullkv": 0.8}
            for index in range(16)]
    result = _quality_inference(rows, n_boot=50, seed=42)
    assert result["evaluated"] is True
    assert result["arms"]["continuous"]["task_score_delta"]["mean"] == pytest.approx(0.25)
    assert result["arms"]["release"]["quality_vs_fullkv"]["ci95"] == pytest.approx([0.8, 0.8])
    assert _quality_inference(rows[:4])["evaluated"] is False


def test_quality_shadow_audit_accepts_serial_batch(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": {}}}))
    (model / "tokenizer_config.json").write_text("{}")
    workload = [{"sample_id": "a", "prompt_token_ids": [1, 2]}]
    registry = prepare_registry(workload, str(model), tmp_path / "registry.json", "template")
    registration = registry.registrations[0]
    directory = tmp_path / "block_1_generation_1"
    directory.mkdir()
    record = {
        "latent_backing_bound": False, "production_compression_enabled": True,
        "native_paged_attention_bypassed": True, "reference_storage_not_freed": True,
        "active_merge_enabled": False,
        "layer": {"layer_idx": 3, "content_hash": registration.content_hash,
                  "tokens": 3, "decode_steps": 1, "prefill_count": 1,
                  "batch_size_max": 1, "role": "independent_svd"},
    }
    (directory / "layer_3.json").write_text(json.dumps(record))
    records = audit_shadow_records(
        tmp_path, registry, "continuous", [3], 4, 1, sample_ids={"a"},
        output_token_counts={"a": 2}, batch_size=1)
    assert len(records) == 1
    with pytest.raises(ValueError, match="serial or two-request"):
        audit_shadow_records(tmp_path, registry, "continuous", [3], 4, 1,
                             sample_ids={"a"}, output_token_counts={"a": 2}, batch_size=3)


def test_quality_comparison_supports_serial_batches(tmp_path):
    for arm in ("full", "continuous", "release"):
        _quality_arm(tmp_path, arm, ["alpha", "alpha"], max_num_seqs=1)
    result = compare_quality(tmp_path)
    assert result["status"] == "task_quality_comparison_complete"
    assert result["n_samples"] == 2 and result["same_prefill_schedule"] is True
    assert result["arm_metrics"]["continuous"]["mean_quality_vs_fullkv"] == 1.0
    audits = (tmp_path / "full/state_audit.jsonl").read_text().splitlines()
    (tmp_path / "full/state_audit.jsonl").write_text(audits[0] + "\n")
    with pytest.raises(ValueError, match="state-audit batches"):
        compare_quality(tmp_path)


def test_close_engine_uses_explicit_shutdown():
    from scripts.rev7_vllm_task_quality import _close_engine

    class Core:
        def __init__(self):
            self.calls = 0

        def shutdown(self):
            self.calls += 1

    core = Core()
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))
    _close_engine(llm)
    assert core.calls == 1


def test_release_engine_records_history_and_checks_memory(tmp_path, monkeypatch):
    from scripts.rev7_vllm_task_quality import _release_engine

    class Core:
        def __init__(self):
            self.calls = 0

        def shutdown(self):
            self.calls += 1

    core = Core()
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))
    monkeypatch.setattr("scripts.rev7_vllm_task_quality._query_gpu_memory_mib", lambda: 32)
    history = tmp_path / "engine_restart_history.jsonl"
    assert _release_engine(llm, 16, 16, history) == 32
    assert core.calls == 1
    row = json.loads(history.read_text())
    assert row == {"completed": 16, "next_pair_start": 16, "gpu_memory_after_shutdown_mib": 32}
    monkeypatch.setattr("scripts.rev7_vllm_task_quality._query_gpu_memory_mib", lambda: 14337)
    with pytest.raises(RuntimeError, match="above the warning"):
        _release_engine(llm, 16, 16, history)


def test_chunk_protocol_preserves_initial_and_rejects_algorithm_change(tmp_path):
    from scripts.rev7_vllm_task_quality import _write_chunk_protocol

    path = tmp_path / "protocol.json"
    original = {"model": "m", "max_input_tokens": 2048, "rK": 96}
    path.write_text(json.dumps(original))
    chunked = dict(original, engine_request_chunk_size=16, engine_shutdown="explicit")
    result = _write_chunk_protocol(path, chunked, 16)
    assert result["status"] == "engine_chunk_fallback_authorized"
    assert json.loads((tmp_path / "protocol_initial_single_engine.json").read_text()) == original
    assert json.loads(path.read_text()) == chunked
    assert json.loads((tmp_path / "protocol_chunk_fallback.json").read_text())["algorithm_fields_unchanged"]
    path.write_text(json.dumps(dict(original, max_input_tokens=1024)))
    with pytest.raises(ValueError, match="protocol differs"):
        _write_chunk_protocol(path, chunked, 16)


def test_chunk_protocol_rejects_removing_chunk_or_changing_existing_fallback(tmp_path):
    from scripts.rev7_vllm_task_quality import _write_chunk_protocol

    path = tmp_path / "protocol.json"
    original = {"model": "m", "engine_request_chunk_size": 16}
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="protocol differs"):
        _write_chunk_protocol(path, {"model": "m"}, 0)
    path.write_text(json.dumps({"model": "m"}))
    (tmp_path / "protocol_initial_single_engine.json").write_text(json.dumps({"other": True}))
    with pytest.raises(FileExistsError):
        _write_chunk_protocol(path, dict(original, engine_shutdown="explicit"), 16)


def test_wait_for_shadow_audit_retries_until_capture_complete(monkeypatch):
    from scripts.rev7_vllm_task_quality import _wait_for_shadow_audit

    calls = []

    def audit(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("decode steps not flushed")
        return ["complete"]

    monkeypatch.setattr("scripts.rev7_vllm_task_quality.audit_shadow_records", audit)
    monkeypatch.setattr("scripts.rev7_vllm_task_quality.time.sleep", lambda _: None)
    result = _wait_for_shadow_audit(None, None, "continuous", [0], 64, 1, {"a"},
                                    {"a": 4}, {"a": 3}, 1)
    assert result == ["complete"] and len(calls) == 3


def test_wait_for_shadow_audit_has_bounded_timeout(monkeypatch):
    from scripts.rev7_vllm_task_quality import _wait_for_shadow_audit

    monkeypatch.setattr("scripts.rev7_vllm_task_quality.audit_shadow_records",
                        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("incomplete")))
    times = iter([0.0, 0.1, 0.2, 0.3])
    monkeypatch.setattr("scripts.rev7_vllm_task_quality.time.monotonic", lambda: next(times))
    monkeypatch.setattr("scripts.rev7_vllm_task_quality.time.sleep", lambda _: None)
    with pytest.raises(TimeoutError, match="asynchronous shadow capture incomplete"):
        _wait_for_shadow_audit(None, None, "continuous", [0], 64, 1, {"a"},
                               {"a": 4}, {"a": 3}, 1, timeout_seconds=0.2)


def test_quality_shadow_audit_excludes_only_unregistered_warmup(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": {}}}))
    (model / "tokenizer_config.json").write_text("{}")
    registry = prepare_registry([{"sample_id": "a", "prompt_token_ids": [1, 2]}],
                                str(model), tmp_path / "registry.json", "template")
    registration = registry.registrations[0]
    record = {
        "request": {"registered": True, "content_hash": registration.content_hash},
        "latent_backing_bound": True, "production_compression_enabled": True,
        "native_paged_attention_bypassed": True, "reference_storage_not_freed": False,
        "active_merge_enabled": False,
        "layer": {"layer_idx": 3, "content_hash": registration.content_hash, "registered": True,
                  "tokens": 3, "decode_steps": 1, "prefill_count": 2, "prefill_index": 1,
                  "batch_size_max": 1, "role": "independent_svd"},
    }
    (tmp_path / "block_1_generation_1").mkdir()
    (tmp_path / "block_1_generation_1/layer_3.json").write_text(json.dumps(record))
    warmup = {
        "request": {"registered": False, "content_hash": None},
        "latent_backing_bound": False, "production_compression_enabled": False,
        "native_paged_attention_bypassed": False, "reference_storage_not_freed": True,
        "active_merge_enabled": False,
        "layer": {"layer_idx": 0, "content_hash": None, "registered": False,
                  "tokens": 1, "decode_steps": 0, "prefill_count": 1, "prefill_index": 1,
                  "batch_size_max": 1, "role": "independent_svd"},
    }
    (tmp_path / "block_0_generation_1").mkdir()
    (tmp_path / "block_0_generation_1/layer_0.json").write_text(json.dumps(warmup))
    kwargs = {"sample_ids": {"a"}, "output_token_counts": {"a": 2}, "decode_step_counts": {"a": 1},
              "batch_size": 1}
    assert len(audit_shadow_records(tmp_path, registry, "release", [3], 4, 1,
                                    allow_unregistered_warmup=True, **kwargs)) == 1
    record["layer"]["prefill_count"] = 1
    (tmp_path / "block_1_generation_1/layer_3.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="invalid quality lifecycle"):
        audit_shadow_records(tmp_path, registry, "release", [3], 4, 1,
                             allow_unregistered_warmup=True, **kwargs)
    assert len(audit_shadow_records(tmp_path, registry, "release", [3], 4, 1,
                                    allow_unregistered_warmup=True,
                                    allow_engine_restart=True, **kwargs)) == 1
    with pytest.raises(ValueError, match="unregistered request"):
        audit_shadow_records(tmp_path, registry, "release", [3], 4, 1, **kwargs)
    warmup["request"]["registered"] = warmup["layer"]["registered"] = True
    (tmp_path / "block_0_generation_1/layer_0.json").write_text(json.dumps(warmup))
    with pytest.raises(ValueError, match="unregistered request"):
        audit_shadow_records(tmp_path, registry, "release", [3], 4, 1,
                             allow_unregistered_warmup=True, **kwargs)


def test_quarantine_incomplete_shadow_preserves_failed_attempts(tmp_path):
    from scripts.rev7_vllm_task_quality import _quarantine_incomplete_shadow

    source = tmp_path / "shadow/block_1_generation_1"
    source.mkdir(parents=True)
    (source / "layer_0.json").write_text(json.dumps({"layer": {"content_hash": "old"}}))
    destination = _quarantine_incomplete_shadow(tmp_path, 80)
    assert destination == tmp_path / "incomplete_shadow/recovery_0000"
    assert not list((tmp_path / "shadow").glob("block_*_generation_*"))
    assert json.loads((destination / "block_1_generation_1/layer_0.json").read_text())["layer"]["content_hash"] == "old"
    recovery = json.loads((destination / "recovery.json").read_text())
    assert recovery["status"] == "incomplete_attempt_quarantined"
    assert recovery["next_pair_start"] == 80
    (tmp_path / "shadow/block_1_generation_2").mkdir(parents=True)
    second = _quarantine_incomplete_shadow(tmp_path, 80)
    assert second == tmp_path / "incomplete_shadow/recovery_0001"
    assert _quarantine_incomplete_shadow(tmp_path, 80) is None


def test_quality_llm_options_allow_only_memory_reduction():
    args = SimpleNamespace(model="model", max_model_len=22208,
                           architecture="SubmergeTransformersForCausalLM",
                           gpu_memory_utilization=0.78)
    options = _quality_llm_options(args)
    assert options["gpu_memory_utilization"] == 0.78
    assert options["max_model_len"] == 22208
    args.gpu_memory_utilization = 0.86
    with pytest.raises(ValueError, match="0, 0.85"):
        _quality_llm_options(args)


def test_cuda_allocator_env_captures_only_set_vars(monkeypatch):
    from scripts.rev7_vllm_task_quality import _cuda_allocator_env

    monkeypatch.delenv("PYTORCH_NO_CUDA_MEMORY_CACHING", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert _cuda_allocator_env() == {}
    monkeypatch.setenv("PYTORCH_NO_CUDA_MEMORY_CACHING", "1")
    assert _cuda_allocator_env() == {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert _cuda_allocator_env() == {
        "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
