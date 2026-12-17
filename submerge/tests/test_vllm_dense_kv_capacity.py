import json

import pytest

from scripts.rev7_vllm_dense_kv_capacity import _pool_metrics, _required_blocks


def test_required_blocks_includes_decode_tokens():
    prompts = [[1] * 2560, [1] * 2560]
    assert _required_blocks(prompts, 8, 64) == 82
    assert _required_blocks([[1] * 2048, [1] * 2048], 8, 64) == 66


def test_pool_metrics_use_direct_backing_allocations(tmp_path):
    for layer in range(2):
        with (tmp_path / "cache_views.jsonl").open("a") as handle:
            handle.write(json.dumps({
                "layer_idx": layer,
                "raw": {"shape": [8, 2, 64, 256], "stride": [32768, 256, 512, 1],
                        "dtype": "torch.bfloat16", "bytes": 524288,
                        "block_stride_bytes": 65536, "untyped_storage_bytes": 524288,
                        "untyped_storage_data_ptr": 1000 + layer},
            }) + "\n")
    metrics = _pool_metrics(tmp_path, expected_layers=2)
    assert metrics["capacity_blocks"] == 8 and metrics["block_size"] == 64
    assert metrics["schedulable_blocks"] == 7 and metrics["reserved_null_blocks"] == 1
    assert metrics["max_physical_bytes"] == 1048576 and metrics["final_physical_bytes"] == 1048576
    assert metrics["max_committed_blocks"] == 8 and metrics["backing_allocation_count"] == 2
    assert metrics["unique_untyped_storage_bytes"] == 1048576
    assert metrics["commit_record_count"] == 0


def test_capacity_registry_uses_required_audit_scope(tmp_path):
    from scripts.rev7_vllm_dense_kv_capacity import _capacity_registry
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": {}}}))
    (model / "tokenizer_config.json").write_text("{}")
    workload = [{"sample_id": "a", "prompt_token_ids": [1, 2, 3]}]
    registry = _capacity_registry(workload, str(model), tmp_path / "registry.json", "chat")
    registration = registry.registrations[0]
    assert registration.cohort_id == "cohort_demo"
    assert registration.master_request_id == "master"
    saved = json.loads((tmp_path / "registry.json").read_text())["registrations"][0]
    assert saved["cohort_id"] == "cohort_demo" and saved["master_request_id"] == "master"
    assert saved["envelope"]["request_id"] == "a"


def test_engine_options_use_non_extensible_manual_budget():
    from types import SimpleNamespace
    from scripts.rev7_vllm_dense_kv_capacity import _engine_options
    args = SimpleNamespace(model="model", max_model_len=4096, budget_mib=128, block_size=64)
    options = _engine_options(args)
    assert options["enable_extensible_kv_cache"] is False
    assert options["kv_cache_memory_bytes"] == 128 * 2**20
    assert options["max_num_seqs"] == 2
    assert options["max_num_batched_tokens"] == 4096
    assert options["async_scheduling"] is True
    assert options["block_size"] == 64
    assert options["hf_overrides"]["architectures"] == ["SubmergeTransformersForCausalLM"]


def test_comparison_summary_ignores_only_infeasible_baseline_skips():
    from scripts.rev7_vllm_dense_kv_capacity import _all_comparisons_pass, compare_pair
    skipped = compare_pair({"status": "fixed_budget_capacity_infeasible"}, {"status": "unused"})
    assert skipped["status"] == "not_evaluated_incomplete_arm"
    assert "no outputs were generated" in skipped["reason"]
    cases = [{"comparisons": {"retained_vs_release": skipped,
                              "pool_vs_release": {"status": "latent_pool_output_consistency_pass"}}}]
    assert _all_comparisons_pass(cases) is True
    assert _all_comparisons_pass([{"comparisons": {"retained_vs_release": skipped}}]) is False
    cases[0]["comparisons"]["pool_vs_release"]["status"] = "latent_pool_output_consistency_failed"
    assert _all_comparisons_pass(cases) is False


def test_budget_parser_and_per_budget_engine_override():
    from types import SimpleNamespace
    from scripts.rev7_vllm_dense_kv_capacity import _engine_options, _parse_budgets
    assert _parse_budgets("96,112,128,144,192", 128) == [96, 112, 128, 144, 192]
    assert _parse_budgets(None, 128) == [128]
    with pytest.raises(ValueError, match="positive integers"):
        _parse_budgets("96,0", 128)
    with pytest.raises(ValueError, match="comma-separated"):
        _parse_budgets("bad", 128)
    args = SimpleNamespace(model="model", max_model_len=4096, budget_mib=128, block_size=64)
    assert _engine_options(args, 96)["kv_cache_memory_bytes"] == 96 * 2**20
    assert _engine_options(args)["kv_cache_memory_bytes"] == 128 * 2**20


def test_capacity_initialization_error_classification(tmp_path):
    from scripts.rev7_vllm_dense_kv_capacity import _capacity_initialization_failure
    message = ("ValueError: To serve at least one request with the model's max seq len (4096), "
               "(0.11 GiB KV cache is needed, which is larger than the available KV cache memory (0.09 GiB).")
    (tmp_path / "engine.log").write_text(message)
    assert _capacity_initialization_failure(tmp_path, RuntimeError("engine initialization failed"))
    (tmp_path / "engine.log").write_text("unsupported attention projection interface")
    assert not _capacity_initialization_failure(tmp_path, ValueError("unsupported attention projection interface"))


def test_arm_directory_contains_budget_and_phase():
    from pathlib import Path
    from scripts.rev7_vllm_dense_kv_capacity import _arm_dir
    assert _arm_dir("results", "capacity", "full", 96) == Path("results/budget_096/capacity/full")
    assert _arm_dir("results", "matched", "release", 128) == Path("results/budget_128/matched/release")
    assert _arm_dir("results", "capacity", "full", 96) != Path("results/capacity/full")


def test_prefill_schedule_trace_preserves_barrier(monkeypatch, tmp_path):
    import sys
    import types
    from submerge.eval.vllm_submerge_model import _install_prefill_synchronization

    class Scheduler:
        def schedule(self):
            return "scheduled"

    class Output:
        @staticmethod
        def make_empty():
            return "empty"

    modules = {name: types.ModuleType(name) for name in (
        "vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched",
        "vllm.v1.core.sched.output", "vllm.v1.core.sched.scheduler")}
    modules["vllm.v1.core.sched.output"].SchedulerOutput = Output
    modules["vllm.v1.core.sched.scheduler"].Scheduler = Scheduler
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    armed = tmp_path / "armed.flag"
    armed.touch()
    monkeypatch.setenv("SUBMERGE_SYNCHRONIZED_PREFILL", "2")
    monkeypatch.setenv("SUBMERGE_SHADOW_ARMED_FILE", str(armed))
    monkeypatch.setenv("SUBMERGE_TRACE_PREFILL_SCHEDULE", "1")
    traces = []
    monkeypatch.setattr("submerge.eval.vllm_submerge_model._metadata_debug_write", traces.append)
    _install_prefill_synchronization()
    request = types.SimpleNamespace(request_id="first")
    scheduler = types.SimpleNamespace(running=[], waiting=[request])
    assert Scheduler.schedule(scheduler) == "empty"
    assert traces == [{"event": "prefill_barrier", "running": 0, "waiting": 1,
                       "armed_file": str(armed),
                       "barrier_satisfied": False,
                       "running_request_ids": [], "waiting_request_ids": ["first"]}]
    scheduler.waiting.append(types.SimpleNamespace(request_id="second"))
    assert Scheduler.schedule(scheduler) == "scheduled"
    assert traces[-1]["waiting"] == 2
    assert scheduler._submerge_prefill_barrier_satisfied is True
    scheduler.waiting = [request]
    assert Scheduler.schedule(scheduler) == "scheduled"
    second_armed = tmp_path / "second_armed.flag"
    second_armed.touch()
    monkeypatch.setenv("SUBMERGE_SHADOW_ARMED_FILE", str(second_armed))
    _install_prefill_synchronization()
    second_scheduler = types.SimpleNamespace(running=[], waiting=[request])
    assert Scheduler.schedule(second_scheduler) == "empty"
    assert traces[-1]["armed_file"] == str(second_armed)
    monkeypatch.setenv("SUBMERGE_SYNCHRONIZED_PREFILL", "0")
    assert Scheduler.schedule(second_scheduler) == "scheduled"

