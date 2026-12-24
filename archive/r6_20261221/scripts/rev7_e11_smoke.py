#!/usr/bin/env python
"""rev7 E11 真实模型机制冒烟；不校准阈值，不生成 safe/unsafe 结论。"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from submerge.constants import MODEL_PATH
from submerge.eval.harness import load_model
from submerge.eval.hardmerge_runner import (RequestFeatureStore, aligned_key_cosine,
                                            as_compressed_request, common_prefix_tokens,
                                            load_hardmerge)
from submerge.merge.merger import pair_principal_angle_score
from submerge.merge.rc_psm import RCPSMConfig, measure_layer_evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="results_rev7/hardmerge_smoke")
    parser.add_argument("--out_dir", default="results_rev7/e11_smoke")
    parser.add_argument("--split", default="development")
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--reference_repeats", type=int, default=2)
    parser.add_argument("--rebuild_features", action="store_true")
    parser.add_argument("--with_embeddings", action="store_true")
    args = parser.parse_args()
    dataset = Path(args.dataset)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    requests, pairs = load_hardmerge(dataset)
    selected = []
    seen = set()
    for pair in pairs:
        if pair["split"] != args.split:
            continue
        key = (pair["pair_type"], pair.get("pair_subtype"))
        if key not in seen:
            selected.append(pair)
            seen.add(key)
    if not selected:
        raise SystemExit("no pairs selected")
    selected_requests = [requests[x] for p in selected for x in (p["request_id_a"], p["request_id_b"])]
    model, tokenizer = load_model(MODEL_PATH)
    store = RequestFeatureStore(model, tokenizer, out / "feature_cache", rank=args.rank,
                                max_tokens=args.max_tokens, keep_raw_keys=True,
                                overwrite=args.rebuild_features)
    features = store.extract(selected_requests, out / "feature_extraction.jsonl")
    embedding_data = {"requests": {}}
    if args.with_embeddings:
        from submerge.eval.hardmerge_runner import prompt_sha256
        from sentence_transformers import SentenceTransformer
        embedding_path = out / "embeddings.pt"
        if embedding_path.exists():
            embedding_data = torch.load(embedding_path, map_location="cpu", weights_only=True)
        unique_requests = {r["request_id"]: r for r in selected_requests}
        missing = [r for r in unique_requests.values()
                   if r["request_id"] not in embedding_data["requests"]
                   or embedding_data["requests"][r["request_id"]]["prompt_sha256"]
                   != prompt_sha256(r["prompt_text"])]
        if missing:
            bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
            for req in missing:
                prompt = bge.encode(req["prompt_text"], normalize_embeddings=True,
                                    show_progress_bar=False)
                question = bge.encode(req["question_text"], normalize_embeddings=True,
                                      show_progress_bar=False)
                embedding_data["requests"][req["request_id"]] = {
                    "prompt_sha256": prompt_sha256(req["prompt_text"]),
                    "prompt": torch.tensor(prompt).float(), "question": torch.tensor(question).float()}
            embedding_data["model"] = "BAAI/bge-base-en-v1.5"
            embedding_data["max_seq_length"] = bge.max_seq_length
            torch.save(embedding_data, embedding_path)
            del bge
            torch.cuda.empty_cache()
    layers = store.layers
    config_hash = hashlib.sha256(json.dumps(store.config, sort_keys=True).encode()).hexdigest()
    current_dataset_hashes = {p["config_hash"] for p in selected}
    prediction_path = out / "predictions.jsonl"
    done = set()
    if prediction_path.exists():
        for line in prediction_path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if rec["feature_config_hash"] == config_hash \
                        and rec["dataset_config_hash"] in current_dataset_hashes \
                        and rec.get("with_embeddings", False) == args.with_embeddings:
                    done.add(rec["pair_id"])
    extraction_metrics = {}
    log_path = out / "feature_extraction.jsonl"
    if log_path.exists():
        for line in log_path.open(encoding="utf-8"):
            rec = json.loads(line)
            extraction_metrics[rec["request_id"]] = rec

    diagnostic_config = RCPSMConfig(tau_s=0.997, tau_rho=1.0)
    written = []
    for pair in selected:
        if pair["pair_id"] in done:
            continue
        fa = features[pair["request_id_a"]]
        fb = features[pair["request_id_b"]]
        energy_a = sum(fa["spectral_energy_per_token"].values())
        energy_b = sum(fb["spectral_energy_per_token"].values())
        master_id, member_id = (pair["request_id_a"], pair["request_id_b"]) \
            if energy_a >= energy_b else (pair["request_id_b"], pair["request_id_a"])
        master = as_compressed_request(requests[master_id], features[master_id])
        member = as_compressed_request(requests[member_id], features[member_id])
        s_bar, _ = pair_principal_angle_score(member, master, layers)
        evidence = {}
        for layer in layers:
            moment = features[member_id]["layers"][layer]["moment"]
            evidence[layer] = measure_layer_evidence(
                member, master, layer, None, diagnostic_config, key_moment=moment)
        policy_reject = pair["tenant_isolation_required"] or pair["system_isolation_required"]
        prefix = common_prefix_tokens(fa, fb)
        post_truncation_identical = bool(fa["input_ids"].shape == fb["input_ids"].shape
                                         and torch.equal(fa["input_ids"], fb["input_ids"]))
        shorter = max(1, min(fa["input_length"], fb["input_length"]))
        peak = max(extraction_metrics.get(x, {}).get("peak_memory_mib", 0.0)
                   for x in (pair["request_id_a"], pair["request_id_b"]))
        embedding_prompt = embedding_question = None
        if args.with_embeddings:
            ea = embedding_data["requests"][pair["request_id_a"]]
            eb = embedding_data["requests"][pair["request_id_b"]]
            embedding_prompt = float((ea["prompt"] @ eb["prompt"]).item())
            embedding_question = float((ea["question"] @ eb["question"]).item())
        rec = {
            "experiment_id": "E11", "run_seed": 42,
            "source_doc_ids": pair["source_doc_ids"],
            "request_ids": [pair["request_id_a"], pair["request_id_b"]],
            "pair_id": pair["pair_id"], "pair_type": pair["pair_type"],
            "pair_subtype": pair.get("pair_subtype"), "tenant_ids": pair["tenant_ids"],
            "input_lengths": [fa["input_length"], fb["input_length"]],
            "dataset_config_hash": pair["config_hash"], "feature_config_hash": config_hash,
            "master_request_id": master_id, "member_request_id": member_id,
            "decision": "reject_isolation_policy" if policy_reject else None,
            "layer_mask": None, "similarity": float(s_bar),
            "projection_residual": sum(e.projection_residual for e in evidence.values()) / len(evidence),
            "spectral_gap": None,
            "evidence_by_layer": {str(layer): e.to_dict() for layer, e in evidence.items()},
            "aligned_key_cosine": aligned_key_cosine(fa, fb, layers),
            "embedding_prompt": embedding_prompt, "embedding_question": embedding_question,
            "with_embeddings": args.with_embeddings,
            "common_prefix_tokens": prefix, "common_prefix_fraction": prefix / shorter,
            "post_truncation_identical": post_truncation_identical,
            "quality_fullkv": None, "quality_candidate": None,
            "safe": None, "bytes_by_component": None, "latency_by_stage": None,
            "peak_memory_bytes": int(peak * 2**20), "status": "smoke_features_only",
            "thresholds_calibrated": False,
        }
        with prediction_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        written.append(rec)
        print(f"[E11 smoke] {pair['pair_id']} s={rec['similarity']:.5f} "
              f"rho={rec['projection_residual']:.5f} prefix={prefix} "
              f"policy={rec['decision']}", flush=True)

    reference_req = selected_requests[0]
    reference_ids = store.encode(reference_req["prompt_text"]).cuda()
    generations = []
    for _ in range(args.reference_repeats):
        torch.manual_seed(42)
        with torch.inference_mode():
            generated = model.generate(reference_ids, do_sample=False, max_new_tokens=8,
                                       pad_token_id=tokenizer.eos_token_id)
        generations.append(generated[0, reference_ids.shape[1]:].cpu().tolist())
    reproducible = all(x == generations[0] for x in generations[1:])
    all_records = []
    for line in prediction_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["feature_config_hash"] == config_hash \
                and rec["dataset_config_hash"] in current_dataset_hashes \
                and rec.get("with_embeddings", False) == args.with_embeddings:
            all_records.append(rec)
    by_type = defaultdict(list)
    for rec in all_records:
        by_type[rec["pair_type"]].append(rec)
    summary = {
        "status": "smoke_complete_labels_pending",
        "with_embeddings": args.with_embeddings,
        "n_pairs": len(all_records), "pair_types": sorted(by_type),
        "n_unique_feature_requests": len({x for p in selected for x in (p["request_id_a"], p["request_id_b"])}),
        "feature_config": store.config, "feature_config_hash": config_hash,
        "reference_output_reproducible": reproducible,
        "reference_output_ids": generations,
        "reference_merge_labels_ready": False,
        "safe_labels_generated": False,
        "formal_expansion_ready": False,
        "next_gate": "freeze quality budget and generate paired FullKV/SVD-only/reference-merge outputs",
        "raw_diagnostic_means_by_type": {
            kind: {"similarity": sum(x["similarity"] for x in rows) / len(rows),
                   "projection_residual": sum(x["projection_residual"] for x in rows) / len(rows),
                   "common_prefix_fraction": sum(x["common_prefix_fraction"] for x in rows) / len(rows),
                   "n": len(rows)} for kind, rows in by_type.items()},
        "max_peak_memory_mib": max(x["peak_memory_mib"] for x in extraction_metrics.values()),
        "post_truncation_identical_non_h9_pairs": [
            x["pair_id"] for x in all_records
            if x["pair_type"] != "H9" and x.get("post_truncation_identical")],
    }
    if args.with_embeddings:
        for kind, rows in by_type.items():
            summary["raw_diagnostic_means_by_type"][kind].update({
                "embedding_prompt": sum(x["embedding_prompt"] for x in rows) / len(rows),
                "embedding_question": sum(x["embedding_question"] for x in rows) / len(rows)})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps({"status": summary["status"], "n_pairs": len(all_records),
                      "reference_output_reproducible": reproducible,
                      "max_peak_memory_mib": summary["max_peak_memory_mib"],
                      "next_gate": summary["next_gate"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
