#!/usr/bin/env python
"""Build a prefix-first hybrid workload and bind freshly extracted fuzzy RC-PSM plans."""
import argparse
import hashlib
import json
import string
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.hardmerge_runner import load_hardmerge, prompt_sha256
from submerge.eval.vllm_request_registry import PromptRegistry, RequestRegistration
from submerge.serving.schema import PromptEnvelope
from submerge.workloads.course_qa import chat_token_ids, read_jsonl


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _common_prefix(a: list[int], b: list[int]) -> int:
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def _envelope(request: dict, token_ids: list[int], model: Path, tokenizer) -> PromptEnvelope:
    config = json.loads((model / "config.json").read_text())
    text_config = config.get("text_config", config)
    rope = text_config.get("rope_parameters", text_config.get("rope_scaling", {}))
    return PromptEnvelope(
        request_id=request["request_id"], tenant_id=request["tenant_id"],
        system_scope_id=request["system_scope_id"], model_key=str(model),
        tokenizer_hash=hashlib.sha256((model / "tokenizer_config.json").read_bytes()).hexdigest(),
        chat_template_hash=hashlib.sha256(b"apply_chat_template;enable_thinking=False").hexdigest(),
        prompt_token_ids=tuple(token_ids),
        question_token_ids=tuple(chat_token_ids(tokenizer, request["question_text"]))
            if request.get("question_text") else (),
        question_text=request.get("question_text", ""),
        rope_config_hash=hashlib.sha256(json.dumps(rope, sort_keys=True).encode()).hexdigest(),
        dtype="bf16", generation_config={"temperature": 0.0, "max_tokens": 128,
                                         "ignore_eos": True, "enable_thinking": False})


def _fuzzy_prompt(request: dict, role: str, mode: str, ordinal: int = 0) -> tuple[str, dict]:
    if mode == "nonce":
        nonce = hashlib.sha256((request["request_id"] + "_hybrid_nonprefix").encode()).hexdigest()[:16]
        return f"{nonce} {request['question_text']}\n\n{request['prompt_text']}", {
            "hybrid_nonprefix_nonce": nonce}
    original = request["prompt_text"]
    if not 0 <= ordinal < len(string.ascii_letters):
        raise ValueError("aligned substitution supports at most 52 unique request markers")
    replacement = string.ascii_letters[ordinal]
    if not original.startswith("Read "):
        raise ValueError("aligned substitution requires the frozen Read-initial prompt")
    prompt = replacement + original[len("Read"):]
    return prompt, {"hybrid_nonprefix_instruction": replacement,
                    "hybrid_equal_length_substitution": True}


def _registration_row(envelope: PromptEnvelope, cohort_id: str, master_id: str,
                      policy: str, mask=None, plan_sha=None) -> dict:
    return {"envelope": envelope.to_dict(), "cohort_id": cohort_id, "master_request_id": master_id,
            "merge_policy": policy, "layer_mask": mask, "plan_sha256": plan_sha}


def build(args) -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    requests, pairs = load_hardmerge(args.dataset)
    base = json.loads(Path(args.base_selection).read_text())
    selected = base["selected_pair_ids"]
    if args.document_ids:
        allowed = set(args.document_ids.split(","))
        selected = [pair_id for pair_id in selected
                    if next(row for row in pairs if row["pair_id"] == pair_id)["source_doc_ids"][0] in allowed]
    if not selected:
        raise ValueError("no selected hybrid pairs")
    model = Path(args.model)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite hybrid experiment")
    out.mkdir(parents=True, exist_ok=True)
    dataset_out = out / "dataset"
    dataset_out.mkdir()
    workload, pending, fuzzy_requests, fuzzy_pairs = [], [], [], []
    prior_fuzzy_ids = []
    for c1_id in selected:
        c1 = next(row for row in pairs if row["pair_id"] == c1_id)
        c3_id = c1_id[:-2] + "c3"
        c3 = next(row for row in pairs if row["pair_id"] == c3_id)
        prefix_a = requests[c1["request_id_a"]]
        prefix_b = requests[c1["request_id_b"]]
        prefix_ids = []
        for request, phase in ((prefix_a, "warmup"), (prefix_b, "measurement")):
            ids = chat_token_ids(tokenizer, request["prompt_text"])
            if len(ids) != request["input_length"]:
                raise ValueError(f"prefix token mismatch: {request['request_id']}")
            envelope = _envelope(request, ids, model, tokenizer)
            prefix_ids.append(list(ids))
            workload.append({"request_id": request["request_id"], "cohort_id": f"prefix_{c1_id}",
                             "source_group_id": request["source_group_id"],
                             "tenant_id": request["tenant_id"], "system_scope_id": request["system_scope_id"],
                             "split": request["split"], "course_id": request["construction"]["course_id"],
                             "prompt_token_ids": ids, "prompt_tokens": len(ids),
                             "prompt_sha256": prompt_sha256(request["prompt_text"]),
                             "expected_path": "prefix_only", "phase": phase})
            pending.append(_registration_row(envelope, f"prefix_{c1_id}", prefix_a["request_id"],
                                             "prefix_only"))
        fuzzy_ids = []
        for role, request_id in (("a", c3["request_id_a"]), ("b", c3["request_id_b"])):
            original = requests[request_id]
            request = dict(original)
            request["request_id"] = request_id + "_hybrid_nonprefix"
            prompt_text, intervention = _fuzzy_prompt(original, role, args.fuzzy_mode,
                                                       ordinal=len(fuzzy_requests))
            request["prompt_text"] = prompt_text
            request["construction"] = dict(original["construction"])
            request["construction"].update(intervention)
            request["construction"]["prompt_sha256"] = prompt_sha256(request["prompt_text"])
            request["construction"]["hybrid_nonprefix_prefix"] = True
            ids = chat_token_ids(tokenizer, request["prompt_text"])
            if args.fuzzy_mode == "aligned_substitution":
                marker_ids = tokenizer.encode(intervention["hybrid_nonprefix_instruction"],
                                              add_special_tokens=False)
                if len(marker_ids) != 1 or len(ids) != original["input_length"]:
                    raise ValueError(f"aligned substitution changed token count: {request['request_id']}")
            request["input_length"] = len(ids)
            request["construction"]["actual_chat_tokens"] = len(ids)
            fuzzy_ids.append(ids)
            envelope = _envelope(request, ids, model, tokenizer)
            pending.append(_registration_row(envelope, f"hybrid_{c3_id}", request["request_id"],
                                             "frozen_rc_psm"))
            fuzzy_requests.append(request)
            workload.append({"request_id": request["request_id"], "cohort_id": f"hybrid_{c3_id}",
                             "source_group_id": request["source_group_id"],
                             "tenant_id": request["tenant_id"], "system_scope_id": request["system_scope_id"],
                             "split": request["split"], "course_id": request["construction"]["course_id"],
                             "prompt_token_ids": ids, "prompt_tokens": len(ids),
                             "prompt_sha256": request["construction"]["prompt_sha256"],
                             "expected_path": "submerge", "phase": "measurement"})
        pair = dict(c3)
        pair.update({"pair_id": c3_id + "_hybrid", "request_id_a": fuzzy_requests[-2]["request_id"],
                     "request_id_b": fuzzy_requests[-1]["request_id"],
                     "input_lengths": [fuzzy_requests[-2]["input_length"], fuzzy_requests[-1]["input_length"]],
                     "identical_context": False, "identical_prompt": False,
                     "safe": None, "label_status": "pending_reference_outputs"})
        fuzzy_pairs.append(pair)
        comparisons = [(prefix, fuzzy) for prefix in prefix_ids for fuzzy in fuzzy_ids]
        comparisons.extend((prior, fuzzy) for prior in prior_fuzzy_ids for fuzzy in fuzzy_ids)
        comparisons.append((fuzzy_ids[0], fuzzy_ids[1]))
        for left, right in comparisons:
            if _common_prefix(left, right) >= 16:
                raise ValueError(f"fuzzy prompt reached the 16-token prefix-cache block: "
                                 f"{c3_id}, common={_common_prefix(left, right)}")
        prior_fuzzy_ids.extend(fuzzy_ids)
    workload.sort(key=lambda row: 0 if row["phase"] == "warmup" else 1)
    config = {"version": f"hybrid_prefix_v1_{args.fuzzy_mode}", "seed": 42, "split": "validation",
              "context_policy": f"hybrid_nonprefix_C3_{args.fuzzy_mode}", "formal": False,
              "generation": "greedy", "enable_thinking": False, "max_new_tokens": 128,
              "test_tuning_allowed": False}
    config_hash = _hash(config)
    for pair in fuzzy_pairs:
        pair["config_hash"] = config_hash
    protocol = {**config, "config_hash": config_hash, "status": "draft_smoke_only",
                "physical_memory_saving_claim_allowed": False}
    (dataset_out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    _write_jsonl(dataset_out / "requests.jsonl", fuzzy_requests)
    _write_jsonl(dataset_out / "pairs.jsonl", fuzzy_pairs)
    _write_jsonl(out / "workload.jsonl", workload)
    (out / "registry_pending.json").write_text(json.dumps({"registrations": pending}, indent=2) + "\n")
    measurement = [row for row in workload if row["phase"] == "measurement"]
    warmup = [row for row in workload if row["phase"] == "warmup"]
    manifest = {"status": "hybrid_workload_frozen_awaiting_fuzzy_plan",
                "base_selection_sha256": hashlib.sha256(Path(args.base_selection).read_bytes()).hexdigest(),
                "dataset_protocol_sha256": hashlib.sha256((dataset_out / "protocol.json").read_bytes()).hexdigest(),
                "selected_pair_ids": selected,
                "n_documents": len({next(row for row in pairs if row["pair_id"] == pair_id)["source_doc_ids"][0]
                                    for pair_id in selected}),
                "n_warmup": len(warmup), "n_measurement": len(measurement),
                "n_prefix_measurement": sum(row["expected_path"] == "prefix_only" for row in measurement),
                "n_submerge_measurement": sum(row["expected_path"] == "submerge" for row in measurement),
                "actual_tokens_range": [min(row["prompt_tokens"] for row in workload),
                                        max(row["prompt_tokens"] for row in workload)],
                "max_fuzzy_common_prefix_tokens_lt_16_verified": True,
                "workload_sha256": hashlib.sha256((out / "workload.jsonl").read_bytes()).hexdigest(),
                "registry_pending_sha256": hashlib.sha256((out / "registry_pending.json").read_bytes()).hexdigest(),
                "formal": False, "natural_course_material": False,
                "physical_memory_saving_claimed": False}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def finalize(args) -> None:
    out = Path(args.out_dir)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "hybrid_workload_frozen_awaiting_fuzzy_plan":
        raise ValueError("hybrid manifest is not awaiting a fuzzy plan")
    plan_manifest = json.loads(Path(args.plan_dir, "plan_manifest.json").read_text())
    plans = {row["cohort_id"]: row for row in read_jsonl(Path(args.plan_dir) / "plans.jsonl")}
    pending = json.loads((out / "registry_pending.json").read_text())["registrations"]
    output = []
    for row in pending:
        if row["merge_policy"] == "prefix_only":
            output.append(row)
            continue
        cohort_id = row["cohort_id"]
        original_cohort = cohort_id.removeprefix("hybrid_") + "_hybrid"
        plan = plans.get(original_cohort)
        if plan is None:
            raise ValueError(f"missing fuzzy plan: {original_cohort}")
        request_id = row["envelope"]["request_id"]
        member = plan["members"][request_id]
        mask = None if member["layer_mask"] is None else sorted(
            (int(layer), bool(keep)) for layer, keep in member["layer_mask"].items())
        output.append({**row, "master_request_id": plan["master_request_id"],
                       "layer_mask": mask, "plan_sha256": plan_manifest["plans_sha256"]})
    registry = PromptRegistry([RequestRegistration(
        PromptEnvelope.from_dict(row["envelope"]), row["cohort_id"], row["master_request_id"],
        merge_policy=row["merge_policy"], layer_mask=row["layer_mask"],
        plan_sha256=row["plan_sha256"]) for row in output])
    final_path = out / "registry_final.json"
    if final_path.exists():
        raise FileExistsError("refuse to overwrite final hybrid registry")
    final_path.write_text(json.dumps({"registrations": output}, ensure_ascii=False, indent=2) + "\n")
    manifest.update({"status": "hybrid_workload_and_registry_frozen",
                     "plan_sha256": plan_manifest["plans_sha256"],
                     "registry_final_sha256": hashlib.sha256(final_path.read_bytes()).hexdigest(),
                     "registry_manifest_sha256": _hash(registry.manifest())})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "finalize"):
        command = sub.add_parser(name)
        command.add_argument("--out_dir", required=True)
        if name == "build":
            command.add_argument("--dataset", required=True)
            command.add_argument("--base_selection", required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--document_ids", default=None)
            command.add_argument("--fuzzy_mode", choices=("nonce", "aligned_substitution"),
                                 default="nonce")
        else:
            command.add_argument("--plan_dir", required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
