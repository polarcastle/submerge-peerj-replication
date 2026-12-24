"""Aligned greedy-output diagnostics for prototype serving arms."""
from __future__ import annotations

import json
from pathlib import Path

from ..analysis.eta_sweep import token_f1


def read_decode_records(path: str | Path) -> list[dict]:
    source = Path(path)
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    return [row for row in rows if row.get("phase") == "decode"]


def _indexed_outputs(records: list[dict], label: str) -> dict[str, list[int]]:
    outputs = {}
    for record in records:
        raw_request_id = record.get("request_id", record.get("sample_id"))
        if raw_request_id is None:
            raise ValueError(f"decode output for {label} lacks request_id/sample_id")
        request_id = str(raw_request_id)
        if request_id in outputs:
            raise ValueError(f"duplicate decode output for {label}:{request_id}")
        ids = [int(token) for token in record["output_ids"]]
        if not ids or ("gen_len" in record and int(record["gen_len"]) != len(ids)):
            raise ValueError(f"invalid decode length for {label}:{request_id}")
        outputs[request_id] = ids
    if not outputs:
        raise ValueError(f"no decode outputs for {label}")
    return outputs


def _canonical_ids(ids: list[int], stop_token_min_id: int) -> list[int]:
    kept = []
    for token in ids:
        kept.append(token)
        if token >= stop_token_min_id:
            break
    return kept


def output_agreement(records: list[dict], reference_records: list[dict], tokenizer, *,
                     stop_token_min_id: int = 248044) -> dict:
    predicted = _indexed_outputs(records, "arm")
    reference = _indexed_outputs(reference_records, "reference")
    if set(predicted) != set(reference):
        raise ValueError("serving arms have different decode request sets")
    if {len(predicted[request_id]) for request_id in predicted} != \
            {len(reference[request_id]) for request_id in reference}:
        raise ValueError("serving arms have different decode lengths")
    if any(len(predicted[request_id]) != len(reference[request_id]) for request_id in reference):
        raise ValueError("paired serving requests have different decode lengths")
    rows = []
    for request_id in sorted(reference):
        predicted_ids = _canonical_ids(predicted[request_id], stop_token_min_id)
        reference_ids = _canonical_ids(reference[request_id], stop_token_min_id)
        prediction = tokenizer.decode(predicted_ids, skip_special_tokens=True).strip()
        target = tokenizer.decode(reference_ids, skip_special_tokens=True).strip()
        score = token_f1(prediction, target)
        rows.append({"request_id": request_id, "token_f1": score,
                     "exact_output_match": predicted_ids == reference_ids})
    exact = sum(row["exact_output_match"] for row in rows)
    return {
        "status": "output_agreement_complete",
        "n_requests": len(rows),
        "token_f1_mean": sum(row["token_f1"] for row in rows) / len(rows),
        "token_f1_min": min(row["token_f1"] for row in rows),
        "exact_match_rate": exact / len(rows),
        "n_exact_matches": exact,
        "per_request": rows,
        "scope": "fixed-length greedy-output agreement, not full task quality or a safety certificate",
        "goodput_evaluated": False,
    }
