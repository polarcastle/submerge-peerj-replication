"""Token-aligned HardMerge requests for external serving baselines."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .hardmerge_runner import load_hardmerge


def chat_token_ids(tokenizer, prompt_text: str, max_input_tokens: int | None = None) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], int):
        ids = [ids]
    ids = list(ids[0])
    if max_input_tokens is not None:
        if max_input_tokens < 2:
            raise ValueError("max_input_tokens must be at least 2")
        if len(ids) > max_input_tokens:
            half = max_input_tokens // 2
            ids = ids[:half] + ids[-half:]
    return ids


def hardmerge_serving_requests(dataset: str | Path, tokenizer, *, split: str = "development",
                               n_requests: int = 32, pair_ids: list[str] | None = None,
                               max_input_tokens: int = 512,
                               max_total_tokens: int | None = None) -> list[dict]:
    if split == "test":
        raise ValueError("E15 test requests require an explicitly frozen evaluation plan")
    if split not in ("development", "calibration") or n_requests <= 0:
        raise ValueError("invalid split or request count")
    requests, pairs = load_hardmerge(str(dataset))
    eligible = [p for p in pairs if p["split"] == split and p["pair_type"] == "H1"
                and not p["tenant_isolation_required"] and not p["system_isolation_required"]]
    if pair_ids is not None:
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("duplicate HardMerge pair ids")
        by_id = {p["pair_id"]: p for p in eligible}
        missing = set(pair_ids) - set(by_id)
        if missing:
            raise ValueError(f"ineligible or missing HardMerge pairs: {sorted(missing)}")
        eligible = [by_id[p] for p in pair_ids]
    pairs = eligible
    if not pairs:
        raise ValueError("no eligible HardMerge pairs")
    rows = []
    for i in range(n_requests):
        pair = pairs[i % len(pairs)]
        request_id = pair["request_id_a"] if (i // len(pairs)) % 2 == 0 else pair["request_id_b"]
        request = requests[request_id]
        ids = chat_token_ids(tokenizer, request["prompt_text"], max_input_tokens)
        if max_total_tokens is not None and len(ids) > max_total_tokens:
            raise ValueError(f"prompt plus decode exceeds max_model_len for {request_id}: {len(ids)}")
        payload = json.dumps(ids, separators=(",", ":")).encode()
        rows.append({
            "request_id": request_id,
            "pair_id": pair["pair_id"],
            "source_group_id": request["source_group_id"],
            "tenant_id": request["tenant_id"],
            "system_scope_id": request["system_scope_id"],
            "split": split,
            "prompt_token_ids": ids,
            "prompt_tokens": len(ids),
            "prompt_sha256": hashlib.sha256(payload).hexdigest(),
        })
    return rows
