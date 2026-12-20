import json

from scripts import rev7_vllm_server_bench as bench
from submerge.eval import hybrid_prefix


def _audit_allow_all_independent(tmp_path, monkeypatch, allow):
    captured = {}
    def capture(*args, **kwargs):
        captured.update(kwargs)
        return {"active_merge_enabled": False}
    monkeypatch.setattr(bench, "_submerge_capture_summary_multi", capture)
    monkeypatch.setattr(hybrid_prefix, "full_attention_layers_from_config", lambda _: [3])
    event = {"layer_idx": 3, "block_id": 4, "reason": "prefix_only_prefill",
             "sequence_tokens": 32, "query_tokens": 32, "reused_prefix_tokens": 0}
    (tmp_path / "shadow").mkdir(exist_ok=True)
    (tmp_path / "shadow/prefix_events.jsonl").write_text(json.dumps(event) + "\n")
    hybrid_prefix.audit_hybrid_server(
        tmp_path, "unused.json", model="unused", max_tokens=128, max_batch_size=1,
        expected_submerge_states=0, expected_prefix_prefill=1, expected_prefix_hits=0,
        allow_all_independent=allow)
    return captured


def test_all_independent_requires_explicit_permission(tmp_path, monkeypatch):
    allowed = _audit_allow_all_independent(tmp_path, monkeypatch, True)
    assert allowed["require_merge"] is False
    required = _audit_allow_all_independent(tmp_path, monkeypatch, False)
    assert required["require_merge"] is True
