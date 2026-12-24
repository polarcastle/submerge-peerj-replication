"""Audit native-prefix and SubMerge paths in an explicitly enabled hybrid server."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..workloads.course_qa import read_jsonl
from .vllm_latent_cache import full_attention_layers_from_config


def summarize_prefix_events(events: list[dict], layers: list[int], *,
                            expected_prefill: int, expected_hits: int) -> dict:
    if not layers or expected_prefill < 1 or expected_hits < 0:
        raise ValueError("hybrid audit requires prefix prefill and a non-negative expected hit count")
    grouped = defaultdict(set)
    for event in events:
        required = {"block_id", "reason", "sequence_tokens", "query_tokens", "reused_prefix_tokens"}
        if required - set(event) or event["reason"] not in ("prefix_only_prefill", "prefix_cache_hit"):
            raise ValueError("invalid native-prefix event")
        if event["query_tokens"] <= 0 or event["sequence_tokens"] < event["query_tokens"] \
                or event["reused_prefix_tokens"] != event["sequence_tokens"] - event["query_tokens"]:
            raise ValueError("inconsistent native-prefix token counts")
        key = (event["block_id"], event["reason"], event.get("request_id"),
               event["sequence_tokens"], event["query_tokens"])
        grouped[key].add(int(event["layer_idx"]))
    if any(set(layers) != set(layer_ids) for layer_ids in grouped.values()):
        raise ValueError("a native-prefix event does not cover every full-attention layer")
    prefill = [key for key in grouped if key[1] == "prefix_only_prefill"]
    hits = [key for key in grouped if key[1] == "prefix_cache_hit"]
    if len(grouped) != expected_prefill + expected_hits or len(hits) < expected_hits or not prefill:
        raise ValueError(f"prefix path counts differ: total={len(grouped)}, prefill={len(prefill)}, hits={len(hits)}")
    if any(key[4] <= 1 for key in hits):
        raise ValueError("a cached-prefix hit was not distinguished from decode")
    return {
        "n_native_events": len(grouped),
        "n_prefill_events": len(prefill), "n_cache_hit_events": len(hits),
        "reused_prefix_tokens": sum(key[3] - key[4] for key in hits),
        "full_attention_layers": layers,
        "native_prefix_path_validated": True,
    }


def audit_hybrid_server(out: Path, registry_path: str, *, model: str, max_tokens: int,
                        max_batch_size: int, expected_submerge_states: int,
                        expected_prefix_prefill: int, expected_prefix_hits: int,
                        prefix_audit_only: bool = False,
                        expected_prefix_resets: int = 0,
                        allow_all_independent: bool = False) -> dict:
    from scripts.rev7_vllm_server_bench import _submerge_capture_summary_multi

    layers = full_attention_layers_from_config(model)
    result = _submerge_capture_summary_multi(
        out, registry_path, expected_states=expected_submerge_states,
        expected_prefill_count=expected_submerge_states, expected_warmup_states=0,
        max_tokens=max_tokens, cohort=True, model=model, max_batch_size=max_batch_size,
        require_merge=not (prefix_audit_only or allow_all_independent),
        allow_retired_snapshots=True)
    events_path = out / "shadow/prefix_events.jsonl"
    events = read_jsonl(events_path) if events_path.is_file() else []
    prefix = summarize_prefix_events(events, layers, expected_prefill=expected_prefix_prefill,
                                     expected_hits=expected_prefix_hits)
    if expected_prefix_resets:
        metadata_path = out / "metadata.jsonl"
        metadata = read_jsonl(metadata_path) if metadata_path.is_file() else []
        resets = [row for row in metadata if row.get("event") == "native_prefix_reset"]
        if len(resets) != expected_prefix_resets or any(not row.get("success") for row in resets):
            raise ValueError("native-prefix reset count or success status differs from the protocol")
    result.update({"hybrid_prefix_first": True, "native_prefix": prefix,
                   "native_prefix_reset_count": expected_prefix_resets,
                   "hybrid_execution_validated": True,
                   "prefix_audit_only": prefix_audit_only,
                   "active_merge_enabled": False if prefix_audit_only
                       else result["active_merge_enabled"],
                   "physical_memory_saving_claimed": False,
                   "production_performance_claim_allowed": False})
    return result
