#!/usr/bin/env python
"""Capture real independent SVD states for offline next-generation merge tests."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.serving.schema import token_ids_sha256


def select_requests(requests_path: Path, selection_path: Path) -> tuple[list[dict], dict]:
    selection = json.loads(selection_path.read_text())
    selected_ids = selection.get("selected_pair_ids")
    if not selected_ids or len(selected_ids) != 24:
        raise ValueError("expected 24 frozen selected pair IDs")
    selected_set = set(selected_ids)
    pairs = [row for row in selection["candidate_pairs"] if row["pair_id"] in selected_set]
    by_pair = {row["pair_id"]: row for row in pairs}
    request_ids = [request_id for pair_id in selected_ids
                   for request_id in by_pair[pair_id]["request_ids"]]
    requests = {}
    with requests_path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                requests[row["request_id"]] = row
    missing = set(request_ids) - set(requests)
    if missing:
        raise ValueError(f"missing selected requests: {sorted(missing)}")
    rows = [requests[request_id] for request_id in request_ids]
    return rows, {"n_requests": len(rows), "n_pairs": len(selected_ids),
                  "request_ids": request_ids,
                  "selection_sha256": selection.get("selected_pair_ids_sha256")}


def load_prompt_spec(path: Path, expected_sha256: str) -> tuple[list[dict], dict]:
    payload = path.read_bytes()
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError("prompt specification hash mismatch")
    spec = json.loads(payload)
    if spec.get("status") != "frozen_before_inference" or len(spec["requests"]) != 2:
        raise ValueError("expected two frozen fresh prompts")
    document = spec["document"] * int(spec["repetitions"])
    rows = [{"request_id": row["request_id"], "prompt_text":
        f"{row['student_context']}\n\n{document}\nQuestion: {row['question']}"}
        for row in spec["requests"]]
    return rows, {"n_requests": 2, "n_pairs": 1,
                  "request_ids": [row["request_id"] for row in rows],
                  "selection_sha256": actual_sha256, "prompt_spec_id": spec["spec_id"]}


def chat_ids(tokenizer, text: str) -> list[int]:
    encoded = tokenizer.apply_chat_template([{"role": "user", "content": text}],
        add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], int):
        ids = [ids]
    return [int(token) for token in ids[0]]


def run(protocol_path: Path, out: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "frozen_before_inference":
        raise ValueError("capture protocol is not frozen")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite capture: {out}")
    out.mkdir(parents=True)
    (out / "protocol.json").write_bytes(protocol_path.read_bytes())
    if "prompt_spec" in protocol:
        rows, selection = load_prompt_spec(Path(protocol["prompt_spec"]),
                                           protocol["selection_sha256_expected"])
    else:
        rows, selection = select_requests(Path(protocol["requests_source"]),
                                          Path(protocol["selection_source"]))
        if selection["selection_sha256"] != protocol["selection_sha256_expected"]:
            raise ValueError("selection hash mismatch")
    started = time.perf_counter()
    result = {"status": "submerge_next_capture_running", **selection}
    monitor_samples = []
    try:
        from submerge.eval.vllm_env import configure_vllm_environment
        configure_vllm_environment(ROOT)
        os.environ.update({
            "PYTORCH_NO_CUDA_MEMORY_CACHING": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
            "SUBMERGE_ACTIVE": "1", "SUBMERGE_MULTI_INDEPENDENT": "1",
            "SUBMERGE_VALIDATE_NATIVE": "0", "SUBMERGE_LATENT_POOL": "0",
            "SUBMERGE_RELEASE_DENSE_REFERENCES": "0", "SUBMERGE_COHORT_ENABLE": "0",
            "SUBMERGE_RK": str(protocol["rank_k"]), "SUBMERGE_RV": str(protocol["rank_v"]),
            "SUBMERGE_SHADOW_OUT": str((out / "shadow").resolve()),
            "SUBMERGE_SHADOW_ARMED_FILE": str((out / "armed.flag").resolve()),
            "SUBMERGE_DEBUG_POOL_TENSORS": "1",
            "SUBMERGE_DEBUG_POOL_LAYERS": ",".join(str(x) for x in protocol["full_attention_layers"]),
            "SUBMERGE_DEBUG_POOL_STEPS": "0", "SUBMERGE_DEBUG_POOL_BLOCKS": "",
            "SUBMERGE_DEBUG_POOL_INCLUDE_PREFILL_COUNT": "0",
            "SUBMERGE_DEBUG_DIR": str((out / "snapshots").resolve()),
        })
        Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
        import torch
        import transformers
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from submerge.eval.vllm_submerge_model import register_submerge_model, submerge_architecture
        register_submerge_model()
        tokenizer = transformers.AutoTokenizer.from_pretrained(protocol["model"])
        prompts = [chat_ids(tokenizer, row["prompt_text"]) for row in rows]
        if any(len(ids) + 1 > protocol["max_model_len"] for ids in prompts):
            raise ValueError("prompt exceeds frozen max model length")
        llm = LLM(model=protocol["model"], dtype="bfloat16", max_model_len=protocol["max_model_len"],
            gpu_memory_utilization=protocol["gpu_memory_utilization"], max_num_seqs=1,
            enforce_eager=True, enable_prefix_caching=False, enable_chunked_prefill=False,
            hf_overrides={"architectures": [submerge_architecture(protocol["model"])]})
        Path(os.environ["SUBMERGE_SHADOW_ARMED_FILE"]).touch()
        outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts],
            SamplingParams(temperature=0.0, max_tokens=int(protocol.get("max_new_tokens", 1)),
                           ignore_eos=True))
        if len(outputs) != len(rows):
            raise RuntimeError("capture generation count mismatch")
        snapshot_paths = sorted((out / "snapshots").glob("layer_*_block_*_generation_*.pt"))
        expected = len(rows) * len(protocol["full_attention_layers"])
        if len(snapshot_paths) != expected:
            raise RuntimeError(f"snapshot count mismatch: {len(snapshot_paths)} != {expected}")
        request_by_block_generation = {}
        for shadow_path in (out / "shadow").glob("block_*_generation_*"):
            parts = shadow_path.name.split("_")
            key = (int(parts[1]), int(parts[3]))
            sample = json.loads((shadow_path / "layer_3.json").read_text())
            request_index = int(sample["layer"]["prefill_index"])
            if not 1 <= request_index <= len(rows):
                raise RuntimeError("shadow prompt identity is out of range")
            expected_shadow_tokens = len(prompts[request_index - 1]) + max(0, int(protocol.get(
                "max_new_tokens", 1)) - 1)
            if sample["layer"]["tokens"] != expected_shadow_tokens:
                raise RuntimeError("shadow prompt/decode length does not match frozen request")
            request_by_block_generation[key] = rows[request_index - 1]["request_id"]
        records = []
        for path in snapshot_paths:
            parts = path.stem.split("_")
            layer = int(parts[1])
            key = (int(parts[3]), int(parts[5]))
            if key not in request_by_block_generation:
                raise RuntimeError(f"snapshot lacks request identity: {path}")
            payload = path.read_bytes()
            records.append({"path": str(path), "request_id": request_by_block_generation[key],
                            "layer_idx": layer, "bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest()})
        (out / "snapshot_manifest.jsonl").write_text("\n".join(json.dumps(row)
            for row in records) + "\n")
        result.update({"status": "submerge_next_capture_pass", "n_snapshots": len(records),
            "snapshot_bytes": sum(row["bytes"] for row in records),
            "actual_prompt_tokens": [len(ids) for ids in prompts],
            "request_hashes": [token_ids_sha256(ids) for ids in prompts],
            "output_token_ids": [list(output.outputs[0].token_ids) for output in outputs],
            "elapsed_ms": (time.perf_counter() - started) * 1000})
    except Exception as exc:
        result.update({"status": "submerge_next_capture_failed",
                       "error_type": type(exc).__name__, "error": str(exc)})
    result["elapsed_ms"] = (time.perf_counter() - started) * 1000
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "submerge_next_capture_pass":
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    run(Path(args.protocol), Path(args.out_dir))


if __name__ == "__main__":
    main()
