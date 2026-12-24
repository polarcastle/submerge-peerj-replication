import hashlib
import json

import pytest

from scripts.rev7_pd_packed_cohort_smoke import expected_prompt_counts, protocol_prompts
from submerge.eval.vllm_cohort import cohort_eta_for_layer


def test_per_layer_eta_is_explicit_and_validated(monkeypatch):
    monkeypatch.delenv("SUBMERGE_COHORT_ETA_BY_LAYER", raising=False)
    assert cohort_eta_for_layer(3, 0.15) == 0.15
    monkeypatch.setenv("SUBMERGE_COHORT_ETA_BY_LAYER", json.dumps({"3": 0.2, "7": 0.05}))
    assert cohort_eta_for_layer(3, 0.15) == 0.2
    assert cohort_eta_for_layer(7, 0.15) == 0.05
    with pytest.raises(ValueError, match="lacks"):
        cohort_eta_for_layer(11, 0.15)
    monkeypatch.setenv("SUBMERGE_COHORT_ETA_BY_LAYER", json.dumps({"3": 0.0}))
    with pytest.raises(ValueError, match="invalid"):
        cohort_eta_for_layer(3, 0.15)


def test_prompt_spec_reordering_binds_hash_and_changes_early_text(tmp_path):
    spec = {"document": "DOC\n", "repetitions": 2, "requests": [
        {"student_context": "BEGINNER", "question": "Why?"},
        {"student_context": "ADVANCED", "question": "How?"}]}
    payload = json.dumps(spec).encode()
    path = tmp_path / "prompts.json"
    path.write_bytes(payload)
    protocol = {"prompt_spec": str(path), "prompt_spec_sha256": hashlib.sha256(payload).hexdigest(),
                "prompt_indices": [1, 0]}
    prompts = protocol_prompts(protocol)
    assert prompts[0].startswith("ADVANCED\n\nDOC\nDOC\n")
    assert prompts[1].startswith("BEGINNER\n\nDOC\nDOC\n")
    protocol["prompt_spec_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        protocol_prompts(protocol)


def test_mixed_prompt_lengths_do_not_require_scalar_length():
    assert expected_prompt_counts({"prompt_token_counts": [1818, 1831]}) == [1818, 1831]
    assert expected_prompt_counts({"expected_prompt_tokens": 1444}) == [1444, 1444]
