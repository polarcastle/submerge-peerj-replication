#!/usr/bin/env python
"""Freeze a small, registered HTTP cohort workload without selecting on test data."""
import argparse
import hashlib
import json
import os
import sys
from numbers import Integral
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import MODEL_PATH
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.serving.schema import PromptEnvelope
from scripts.rev7_vllm_server_bench import _prompts


def _tokenize(tokenizer, content: str) -> list[int]:
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True)
    if hasattr(token_ids, "input_ids"):
        token_ids = token_ids.input_ids
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], (list, tuple)):
        token_ids = token_ids[0]
    if not token_ids or any(not isinstance(token, Integral) or isinstance(token, bool)
                            for token in token_ids):
        raise TypeError("chat template must return non-negative integer token IDs")
    return [int(token) for token in token_ids]


def build_workload(model: str, tokenizer, out: Path) -> dict:
    if out.exists() or (out.parent / "protocol.json").exists():
        raise FileExistsError("refuse to overwrite an existing cohort registry or protocol")
    prompts = _prompts("shared", 2)
    tokenized = [_tokenize(tokenizer, prompt) for prompt in prompts]
    config = json.loads((Path(model) / "config.json").read_text())
    text_config = config.get("text_config", config)
    registrations = []
    for request_id, token_ids in zip(("master", "member"), tokenized):
        envelope = PromptEnvelope(
            request_id=request_id, tenant_id="tenant-a", system_scope_id="system-a",
            model_key=Path(model).name,
            tokenizer_hash=hashlib.sha256((Path(model) / "tokenizer_config.json").read_bytes()).hexdigest(),
            chat_template_hash=hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
            prompt_token_ids=tuple(token_ids),
            rope_config_hash=hashlib.sha256(json.dumps(
                text_config.get("rope_parameters", {}), sort_keys=True).encode()).hexdigest(),
            dtype="bf16")
        registrations.append(RequestRegistration(envelope, "cohort_demo", "master"))
    registry = PromptRegistry(registrations)
    out.parent.mkdir(parents=True, exist_ok=True)
    registry_payload = {"registrations": [{
        "envelope": registration.envelope.to_dict(),
        "cohort_id": registration.cohort_id,
        "master_request_id": registration.master_request_id,
    } for registration in registrations]}
    out.write_text(json.dumps(registry_payload, ensure_ascii=False, indent=2) + "\n")
    protocol = {
        "status": "serving_cohort_protocol_frozen",
        "model": model,
        "prompt_mode": "shared",
        "n_requests": 2,
        "concurrency": 2,
        "warmup_requests": 1,
        "repetitions": 1,
        "max_tokens": 128,
        "ignore_eos": True,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "disable_thinking": True,
        "default_chat_template_kwargs": {"enable_thinking": False},
        "max_model_len": 768,
        "expected_states": 3,
        "expected_prefill_count": 3,
        "expected_decode_steps": 127,
        "expected_prompt_token_counts": [len(ids) for ids in tokenized],
        "tenant_id": "tenant-a",
        "system_scope_id": "system-a",
        "cohort_id": "cohort_demo",
        "master_request_id": "master",
        "tau": 0.90,
        "eta": 0.15,
        "basis_transition": True,
        "arms": ["native", "independent_svd", "cohort"],
        "test_tuning_allowed": False,
        "task_quality_evaluated": False,
        "native_consistency_evaluated": False,
        "slo_goodput_evaluated": False,
        "registry_manifest": registry.manifest(),
        "registry_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (out.parent / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--out", default="results_rev7/e15_submerge_serving_v6/registry.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() or (out.parent / "protocol.json").exists():
        raise SystemExit("refuse to overwrite an existing cohort registry or protocol")
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    protocol = build_workload(args.model, tokenizer, out)
    print(json.dumps(protocol, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
