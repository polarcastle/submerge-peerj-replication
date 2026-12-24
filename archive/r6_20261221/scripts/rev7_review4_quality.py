#!/usr/bin/env python
"""Align direct FullKV, native-prefix, SVD, hybrid and matched KIVI outputs."""
import argparse
from collections import Counter
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.eta_sweep import token_f1
from submerge.eval.course_qa_quality import score_answer
from submerge.serving.schema import token_ids_sha256
from submerge.workloads.course_qa import read_jsonl


def _mean(values):
    return statistics.mean(values) if values else None


def read_vllm_records(path: Path, expected_ids: set[str], registry: dict | None = None) -> tuple[dict, dict[str, dict]]:
    summary = json.loads((path / "summary.json").read_text())
    if summary["status"] != "production_server_smoke_pass" \
            or summary["max_tokens"] != 128 or summary["ignore_eos"] is not True \
            or summary["n_ok"] != len(expected_ids) or summary["n_failed"] != 0:
        raise ValueError(f"incomplete or protocol-mismatched vLLM arm: {path}")
    rows = read_jsonl(path / "records.jsonl")
    output = {}
    for row in rows:
        if row.get("phase") != "measurement":
            continue
        request_id = row["workload"]["request_id"]
        if request_id in output or row["status"] != "ok" \
                or row.get("completion_tokens") != 128 or len(row.get("output_token_ids", [])) != 128:
            raise ValueError(f"duplicate or invalid output in {path}: {request_id}")
        registration = registry.get(request_id) if registry is not None else None
        if registry is not None and registration is None:
            raise ValueError(f"request is absent from the frozen registry: {request_id}")
        if registration is not None and row["prompt_tokens"] != len(registration.envelope.prompt_token_ids):
            raise ValueError(f"executed prompt length differs from the registry: {request_id}")
        output[request_id] = {
            "output_token_ids": row["output_token_ids"], "text": row["text"],
            "prompt_sha256": row["workload"]["prompt_sha256"],
            "prompt_token_sha256": registration.content_hash if registration is not None else None,
            "prompt_tokens": row["prompt_tokens"],
        }
    if set(output) != expected_ids:
        raise ValueError(f"vLLM request IDs differ: {path}")
    return summary, output


def read_kivi_records(path: Path, expected_ids: set[str], registry: dict) -> tuple[dict, dict[str, dict]]:
    summary = json.loads((path / "summary.json").read_text())
    protocol = json.loads((path / "protocol.json").read_text())
    if summary["status"] != "course_qa_quality_arm_complete" or summary["n_samples"] != 2 \
            or protocol["ignore_eos"] is not True or protocol["max_new_tokens"] != 128 \
            or protocol["kivi_group_size"] != 32 or protocol["kivi_residual_length"] != 32:
        raise ValueError(f"incomplete or mismatched KIVI protocol: {path}")
    output = {}
    for row in read_jsonl(path / "records.jsonl"):
        request_id = row["sample_id"]
        expected = registry[request_id]
        if row["output_tokens"] != 128 or len(row["output_token_ids"]) != 128 \
                or row["prompt_sha256"] != token_ids_sha256(expected.envelope.prompt_token_ids):
            raise ValueError(f"KIVI output or prompt mismatch: {request_id}")
        output[request_id] = {
            "output_token_ids": row["output_token_ids"], "text": row["output_text"],
            "prompt_sha256": row["prompt_sha256"],
            "prompt_token_sha256": row["prompt_sha256"], "prompt_tokens": row["prompt_tokens"],
            "prefill_logical_bytes": row["req_bytes"],
        }
    if set(output) != expected_ids:
        raise ValueError(f"KIVI request IDs differ: {path}")
    return summary, output


def token_id_f1(reference: list[int], prediction: list[int]) -> float:
    if not reference or not prediction:
        return float(reference == prediction)
    common = sum((Counter(reference) & Counter(prediction)).values())
    return 2.0 * common / (len(reference) + len(prediction))


def _metrics(arms: dict[str, dict[str, dict]], requests: dict[str, dict],
             expected_paths: dict[str, str]) -> tuple[dict, list[dict]]:
    reference = arms["full_kv"]
    per_request = []
    for request_id in sorted(reference):
        values = {}
        request = requests[request_id]
        reference_ids = reference[request_id]["output_token_ids"]
        for arm, rows in arms.items():
            if request_id not in rows:
                continue
            row = rows[request_id]
            if row["prompt_token_sha256"] != reference[request_id]["prompt_token_sha256"]:
                raise ValueError(f"prompt hash mismatch: {arm}/{request_id}")
            scorer = score_answer(row["text"], request["gold_answers"],
                                  request["construction"]["question_type"],
                                  numeric_tolerance=request["construction"].get("numeric_tolerance", 0.0))
            values[arm] = {
                "exact_token_match": row["output_token_ids"] == reference_ids,
                "token_f1": token_f1(reference[request_id]["text"], row["text"]),
                "token_id_f1": token_id_f1(reference_ids, row["output_token_ids"]),
                "synthetic_reference_answer_qa_f1": scorer["qa_f1"],
                "human_score": None,
            }
        per_request.append({"request_id": request_id, "expected_path": expected_paths[request_id],
                            "arms": values})
    summaries = {}
    for arm in arms:
        rows = [row["arms"][arm] for row in per_request if arm in row["arms"]]
        fuzzy = [row["arms"][arm] for row in per_request
                 if row["expected_path"] == "submerge" and arm in row["arms"]]
        def summarize(selected):
            return {"n": len(selected),
                    "exact_token_agreement": _mean([float(row["exact_token_match"]) for row in selected]),
                    "token_f1_mean": _mean([row["token_f1"] for row in selected]),
                    "token_f1_min": min((row["token_f1"] for row in selected), default=None),
                    "token_id_f1_mean": _mean([row["token_id_f1"] for row in selected]),
                    "synthetic_reference_answer_qa_f1": _mean(
                        [row["synthetic_reference_answer_qa_f1"] for row in selected])}
        summaries[arm] = {"all": summarize(rows), "fuzzy": summarize(fuzzy),
                          "output_agreement_threshold": 0.90,
                          "mean_token_f1_threshold_pass": bool(rows) and summarize(rows)["token_f1_mean"] >= 0.90}
    return summaries, per_request


def _fuzzy_prefill_states(summary: dict, workload_by_hash: dict[str, dict]) -> tuple[int, int]:
    total = 0
    independent = 0
    for row in summary["submerge_shadow_records"]:
        layer = row["layer"]
        prompt = workload_by_hash[layer["content_hash"]]
        if prompt["expected_path"] != "submerge":
            raise ValueError("a native-prefix request produced a fuzzy compressed state")
        prefill_tokens = layer["tokens"] - layer["decode_steps"]
        if prefill_tokens != prompt["prompt_tokens"] or layer["decode_steps"] != 127:
            raise ValueError("final-state token ledger cannot be separated from prefill state")
        if layer["role"] == "cohort_member":
            if layer["bytes_breakdown"]["value_latent"] != prefill_tokens * layer["rank_v"] * 4 * 2:
                raise ValueError("member Value latent extent does not match the recorded prefill")
            prefill_bytes = int(layer["compressed_bytes"])
        elif layer["role"] in ("cohort_master", "independent_svd"):
            prefill_bytes = int(layer["compressed_bytes"]) - layer["decode_steps"] * (
                layer["rank_k"] + layer["rank_v"]) * 4 * 2
        else:
            raise ValueError("unknown compressed-state role")
        if prefill_bytes <= 0:
            raise ValueError("invalid prefill-equivalent byte ledger")
        total += prefill_bytes
        independent += (prefill_tokens + 256) * (layer["rank_k"] + layer["rank_v"]) * 4 * 2
    return total, independent


def prefill_ledgers(source: Path, run: Path) -> dict:
    output = {"full_kv_no_prefix": 0, "native_prefix": 0,
              "native_prefix_independent_fuzzy_svd_actual": 0,
              "native_prefix_plus_hybrid_fuzzy": 0,
              "native_prefix_plus_kivi2_fuzzy": 0, "native_prefix_plus_kivi4_fuzzy": 0}
    fuzzy = {"independent_actual": 0, "hybrid": 0, "independent_from_original_dimensions": 0,
             "kivi2": 0, "kivi4": 0}
    for index in range(6):
        original = source / f"micro_{index:02d}"
        current = run / "quality" / f"micro_{index:02d}"
        workload = read_jsonl(original / "workload.jsonl")
        all_prompt_tokens = sum(row["prompt_tokens"] for row in workload)
        full_summary = json.loads((current / "full_kv/summary.json").read_text())
        if full_summary["enable_prefix_caching"] is not False \
                or full_summary["native_prefix"]["n_cache_hit_events"] != 0:
            raise ValueError("direct FullKV has a native prefix hit")
        decisions = [row for row in read_jsonl(current / "full_kv/metadata.jsonl")
                     if row.get("event") == "native_prefix_decision" and row.get("is_prefill")]
        unique_decisions = {(row.get("layer_idx"), row.get("request_key"), row.get("block_id"))
                            for row in decisions}
        if len(unique_decisions) != len(workload) * 8 \
                or any(row.get("merge_policy") != "prefix_only" or row.get("cached_prefix")
                       for row in decisions):
            raise ValueError("direct FullKV did not fully prefill every registered request")
        output["full_kv_no_prefix"] += all_prompt_tokens * 32768
        prefix_summary = json.loads((original / "prefix_only/summary.json").read_text())
        reused = prefix_summary["native_prefix"]["reused_prefix_tokens"]
        output["native_prefix"] += (all_prompt_tokens - reused) * 32768
        prefix_tokens = sum(row["prompt_tokens"] for row in workload
                            if row["expected_path"] == "prefix_only")
        hybrid_summary = json.loads((original / "hybrid/summary.json").read_text())
        hybrid_reused = hybrid_summary["native_prefix"]["reused_prefix_tokens"]
        prefix_bytes = (prefix_tokens - hybrid_reused) * 32768
        workload_by_id = {row["request_id"]: row for row in workload}
        by_hash = {registration.content_hash: workload_by_id[registration.envelope.request_id]
                   for registration in load_registrations(original / "registry_final.json")}
        hybrid_bytes, independent_from_dimensions = _fuzzy_prefill_states(hybrid_summary, by_hash)
        independent_summary = json.loads((current / "independent_fuzzy/summary.json").read_text())
        independent_bytes, independent_formula = _fuzzy_prefill_states(independent_summary, by_hash)
        if independent_formula != independent_from_dimensions or independent_bytes != independent_formula:
            raise ValueError("actual independent-SVD prefill ledger differs from its dimensions")
        if any(row["layer"]["role"] == "cohort_member"
               for row in independent_summary["submerge_shadow_records"]):
            raise ValueError("independent-SVD baseline merged a cohort member")
        kivi_bytes = {}
        for arm in ("kivi2", "kivi4"):
            summary = json.loads((current / arm / "summary.json").read_text())
            kivi_bytes[arm] = int(summary["logical_bytes"])
        output["native_prefix_independent_fuzzy_svd_actual"] += prefix_bytes + independent_bytes
        output["native_prefix_plus_hybrid_fuzzy"] += prefix_bytes + hybrid_bytes
        for arm in ("kivi2", "kivi4"):
            output[f"native_prefix_plus_{arm}_fuzzy"] += prefix_bytes + kivi_bytes[arm]
        fuzzy["independent_actual"] += independent_bytes
        fuzzy["hybrid"] += hybrid_bytes
        fuzzy["independent_from_original_dimensions"] += independent_from_dimensions
        for arm in ("kivi2", "kivi4"):
            fuzzy[arm] += kivi_bytes[arm]
    hybrid_total = output["native_prefix_plus_hybrid_fuzzy"]
    return {
        "scope": "role-aware prefill-equivalent logical bytes: decode-grown latent bytes are subtracted for independent/master states and member prefill extents are checked; KIVI uses actual prefill accounting",
        "hybrid_prefill_bytes_included": True,
        "native_prefix_warmup_bytes_included": True,
        "whole_workload": output,
        "fuzzy_subset": fuzzy,
        "hybrid_minus_kivi2_bytes": output["native_prefix_plus_hybrid_fuzzy"] - output["native_prefix_plus_kivi2_fuzzy"],
        "hybrid_minus_kivi4_bytes": output["native_prefix_plus_hybrid_fuzzy"] - output["native_prefix_plus_kivi4_fuzzy"],
        "saving_vs_kivi2": 1.0 - hybrid_total / output["native_prefix_plus_kivi2_fuzzy"],
        "saving_vs_kivi4": 1.0 - hybrid_total / output["native_prefix_plus_kivi4_fuzzy"],
        "quantization_superiority_claim_allowed": False,
    }


def collect_quality(source: Path, run: Path) -> dict:
    requests = {}
    expected_paths = {}
    registry = {}
    arm_rows = {name: {} for name in ("full_kv", "native_prefix", "independent_fuzzy",
                                      "submerge_only", "hybrid", "kivi2", "kivi4")}
    for index in range(6):
        original = source / f"micro_{index:02d}"
        current = run / "quality" / f"micro_{index:02d}"
        workload = read_jsonl(original / "workload.jsonl")
        expected = {row["request_id"]: row for row in workload if row["phase"] == "measurement"}
        for row in read_jsonl(original / "dataset/requests.jsonl"):
            requests[row["request_id"]] = row
        for row in read_jsonl(original / "dataset/prefix_requests.jsonl"):
            requests[row["request_id"]] = row
        for registration in load_registrations(original / "registry_final.json"):
            registry[registration.envelope.request_id] = registration
        for request_id, row in expected.items():
            expected_paths[request_id] = row["expected_path"]
        expected_ids = set(expected)
        fuzzy_ids = {request_id for request_id, row in expected.items()
                     if row["expected_path"] == "submerge"}
        paths = {
            "full_kv": current / "full_kv",
            "native_prefix": original / "prefix_only",
            "independent_fuzzy": current / "independent_fuzzy",
            "submerge_only": original / "submerge_only",
            "hybrid": original / "hybrid",
        }
        for arm, path in paths.items():
            _, rows = read_vllm_records(path, expected_ids, registry=registry)
            arm_rows[arm].update(rows)
        for arm in ("kivi2", "kivi4"):
            _, rows = read_kivi_records(current / arm, fuzzy_ids, registry)
            arm_rows[arm].update(rows)
        for arm, rows in arm_rows.items():
            for request_id in expected_ids & set(rows):
                if rows[request_id]["prompt_token_sha256"] != registry[request_id].content_hash:
                    raise ValueError(f"arm/registry token mismatch: {arm}/{request_id}")
    summaries, per_request = _metrics(arm_rows, requests, expected_paths)
    return {
        "status": "review4_quality_comparison_complete",
        "n_requests": len(expected_paths),
        "n_fuzzy_requests": sum(value == "submerge" for value in expected_paths.values()),
        "arm_scopes": {arm: len(rows) for arm, rows in arm_rows.items()},
        "summary": summaries, "per_request": per_request,
        "path_checks": {
            "full_kv_matches_native_prefix_all_18": all(
                arm_rows["full_kv"][row["request_id"]]["output_token_ids"]
                == arm_rows["native_prefix"][row["request_id"]]["output_token_ids"]
                for row in per_request),
            "hybrid_prefix_matches_native_prefix": all(
                arm_rows["hybrid"][row["request_id"]]["output_token_ids"]
                == arm_rows["native_prefix"][row["request_id"]]["output_token_ids"]
                for row in per_request if row["expected_path"] == "prefix_only"),
            "hybrid_fuzzy_matches_submerge_only": all(
                arm_rows["hybrid"][row["request_id"]]["output_token_ids"]
                == arm_rows["submerge_only"][row["request_id"]]["output_token_ids"]
                for row in per_request if row["expected_path"] == "submerge"),
        },
        "prefill_logical_bytes": prefill_ledgers(source, run),
        "human_review_performed": False,
        "quality_preservation_or_noninferiority_claim_allowed": False,
        "production_performance_claim_allowed": False,
    }


def load_registrations(path: Path):
    from submerge.eval.vllm_request_registry import load_prompt_registry
    return load_prompt_registry(path).registrations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refuse to overwrite review-4 quality comparison")
    result = collect_quality(Path(args.source), Path(args.run))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
