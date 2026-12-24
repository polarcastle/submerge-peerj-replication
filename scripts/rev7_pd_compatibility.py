#!/usr/bin/env python
"""Exercise the actual cache coordinator across incompatible classroom domains."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.serving.candidate_index import CandidateIndex
from submerge.serving.coordinator import CacheCoordinator, CoordinatorConfig
from submerge.serving.metadata import MetadataStore
from submerge.serving.prefix_index import TokenPrefixIndex
from submerge.serving.schema import ContextChunk, PromptEnvelope, ReuseMode
from submerge.serving.state_pool import StatePool


def envelope(request_id: str, *, tenant="course_a", scope="lecture_1", model="qwen35",
             tokenizer="tokenizer_v1", template="chat_v1", dtype="bf16",
             rope="rope_v1") -> PromptEnvelope:
    return PromptEnvelope(
        request_id=request_id, tenant_id=tenant, system_scope_id=scope,
        model_key=model, tokenizer_hash=tokenizer, chat_template_hash=template,
        rope_config_hash=rope, dtype=dtype,
        prompt_token_ids=(1, 2, 3, 4, 5, 6),
        context_chunks=(ContextChunk("lecture", (1, 2, 3, 4), embedding=(1.0, 0.0)),),
    )


def run() -> dict:
    coordinator = CacheCoordinator(
        CandidateIndex(backend="python"), MetadataStore(), StatePool(),
        prefix_cache=TokenPrefixIndex(block_size=4),
        config=CoordinatorConfig(min_submerge_tokens=4, candidate_timeout_s=None))
    coordinator.register(envelope("stored"), {"native_kv": "stored"}, 1024,
                         descriptor_handle="native_descriptor", shareable=True)
    cases = [
        ("exact_same_domain", {}),
        ("wrong_tenant", {"tenant": "course_b"}),
        ("wrong_course_scope", {"scope": "lecture_2"}),
        ("wrong_model", {"model": "other_model"}),
        ("wrong_tokenizer", {"tokenizer": "tokenizer_v2"}),
        ("wrong_chat_template", {"template": "chat_v2"}),
        ("wrong_rope", {"rope": "rope_v2"}),
        ("wrong_dtype", {"dtype": "fp8"}),
    ]
    rows = []
    for case, changes in cases:
        plan = coordinator.prepare(envelope(case, **changes))
        expected = ReuseMode.PREFIX_REUSE if case == "exact_same_domain" else ReuseMode.FULL_KV
        rows.append({
            "case": case, "mode": plan.mode.value, "expected_mode": expected.value,
            "pass": plan.mode == expected,
            "reused_prefix_tokens": plan.reused_prefix_tokens,
            "fallback_reason": plan.reason,
            "compatibility_key": plan.compatibility_key,
        })
    return {
        "status": "pd_compatibility_control_pass" if all(row["pass"] for row in rows)
            else "pd_compatibility_control_failed",
        "cases": rows,
        "implementation": ["PromptEnvelope.compatibility_key", "TokenPrefixIndex",
                           "CacheCoordinator.prepare"],
        "scope": "actual in-process control-plane routing; no GPU inference or natural classroom trace",
        "production_security_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = run()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite compatibility audit: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pd_compatibility_control_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
