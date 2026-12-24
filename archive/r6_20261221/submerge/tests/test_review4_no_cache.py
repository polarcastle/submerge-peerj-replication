from submerge.eval.hybrid_prefix import summarize_prefix_events


def test_full_kv_audit_requires_prefill_and_explicitly_allows_zero_hits():
    events = [
        {"layer_idx": layer, "block_id": 4, "reason": "prefix_only_prefill",
         "sequence_tokens": 32, "query_tokens": 32, "reused_prefix_tokens": 0}
        for layer in (3, 7)
    ]
    result = summarize_prefix_events(events, [3, 7], expected_prefill=1, expected_hits=0)
    assert result["native_prefix_path_validated"] is True
    assert result["n_cache_hit_events"] == 0
    assert result["reused_prefix_tokens"] == 0


def test_existing_hit_requirement_is_not_disabled():
    events = [
        {"layer_idx": layer, "block_id": 4, "reason": "prefix_only_prefill",
         "sequence_tokens": 32, "query_tokens": 32, "reused_prefix_tokens": 0}
        for layer in (3, 7)
    ]
    try:
        summarize_prefix_events(events, [3, 7], expected_prefill=1, expected_hits=1)
    except ValueError as error:
        assert "prefix path counts differ" in str(error)
    else:
        raise AssertionError("a missing expected cache hit must fail")


def test_explicit_zero_warmup_schedule_contains_only_real_measurements():
    from scripts.rev7_vllm_server_bench import _hybrid_schedule
    warmup, measurement = _hybrid_schedule(
        [{"phase": "measurement"}, {"phase": "measurement"}], allow_zero_warmup=True)
    assert warmup == []
    assert measurement == [0, 1]
