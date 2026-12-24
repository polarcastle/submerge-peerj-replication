#!/usr/bin/env python
"""Construct and audit a pre-specified multi-document synthetic CourseQA follow-up."""
import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.workloads.course_qa import read_jsonl

N_DOCUMENTS = 12
N_QUESTIONS_PER_DOCUMENT = 4
TARGET_LENGTH = 2048
THRESHOLDS_SHA256 = "5398a6940a77594e189ce1c0131505dfd06a7ce2fa59bbe3ddf4b405472b5e49"
TOPICS = (
    "cache_hierarchy", "attention_mechanisms", "floating_point_rounding", "index_structures",
    "data_normalization", "thread_scheduling", "gradient_clipping", "vector_quantization",
    "version_control", "experiment_preregistration", "tokenization", "checkpoint_recovery",
)
FORMATS = (
    "row-major blocks", "column-major blocks", "packed records", "sorted runs",
    "normalized tables", "ordered queues", "scaled tensors", "codebook entries",
    "content-addressed snapshots", "registered protocols", "byte-pair tokens", "incremental checkpoints",
)


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def generate_sources(out_dir: Path, words_per_document: int = 14000) -> dict:
    if words_per_document < 1000 or out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("use an empty output directory and at least 1000 words per document")
    out_dir.mkdir(parents=True, exist_ok=True)
    documents, questions = [], []
    for index, topic in enumerate(TOPICS):
        document_id = f"multisource_{index:02d}_{topic}"
        code = f"MS-{100 + index}"
        review_hours = 10 + index
        storage = FORMATS[index]
        evidence = (f"The lesson code is {code}. The review time is {review_hours} hours. "
                    f"The review time plus six is {review_hours + 6} hours. "
                    f"The assigned storage format is {storage}.")
        paragraphs = []
        evidence_paragraph = (index * 5 + 3) % ((words_per_document + 499) // 500)
        for paragraph_index in range((words_per_document + 499) // 500):
            count = min(500, words_per_document - paragraph_index * 500)
            words = [f"{topic}_{paragraph_index}_{word_index}_{index}"
                     for word_index in range(count)]
            if paragraph_index == evidence_paragraph:
                words[len(words) // 2:len(words) // 2] = [evidence]
            paragraphs.append(" ".join(words))
        text = "\n\n".join(paragraphs)
        start = text.index(evidence)
        documents.append({
            "document_id": document_id, "course_id": f"synthetic_multisource_course_{index:02d}",
            "split": "validation", "chapter_id": f"chapter_{index:02d}", "text": text,
            "source_url": f"local://courseqa/{document_id}", "license": "CC0-1.0",
            "source_revision": "multisource-synthetic-v1",
            "privacy": "synthetic_unique_text_no_personal_data",
        })
        definitions = (
            ("fact", "What is the lesson code?", code, "fact", "basic"),
            ("calculation", "What is the review time in hours plus six?", str(review_hours + 6),
             "calculation", "basic"),
            ("concept", "Which storage format is assigned to this lesson?", storage, "concept", "basic"),
            ("open", "State the lesson code and its assigned storage format.",
             f"The lesson code is {code} and the assigned storage format is {storage}.", "open", "medium"),
        )
        for question_index, (_, prompt, answer, kind, difficulty) in enumerate(definitions):
            questions.append({
                "question_id": f"{document_id}_q_{question_index}", "document_id": document_id,
                "question": prompt, "answers": [answer], "question_type": kind,
                "difficulty": difficulty,
                "evidence_spans": [{"start": start, "end": start + len(evidence)}],
                "source_type": "synthetic_unique_text", "review_status": "not_reviewed",
                "numeric_tolerance": 0.0,
            })
    _write_jsonl(out_dir / "documents.jsonl", documents)
    _write_jsonl(out_dir / "questions.jsonl", questions)
    _write_jsonl(out_dir / "reviews.jsonl", [])
    manifest = {
        "status": "draft_multisource_synthetic_only", "n_documents": len(documents),
        "n_questions": len(questions), "words_per_document": words_per_document,
        "human_reviewed": False, "natural_course_material": False,
        "files_sha256": {name: _file_hash(out_dir / name)
                         for name in ("documents.jsonl", "questions.jsonl", "reviews.jsonl")},
    }
    (out_dir / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def _exclusion_reason(pair: dict) -> str | None:
    length = int(pair["pair_id"].split("_l")[1].split("_")[0])
    if length != TARGET_LENGTH:
        return "length_not_prespecified_2048"
    if pair["evaluation_scope"] == "isolation_only":
        return "isolation_control_not_target_quality_pair"
    if pair["pair_type"] != "C1_same_document":
        return "not_prespecified_C1_prefix_prefix_target"
    return None


def freeze_selection(dataset: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError("refuse to overwrite the pre-output selection manifest")
    protocol = json.loads((dataset / "protocol.json").read_text())
    stats = json.loads((dataset / "dataset_stats.json").read_text())
    if protocol["context_policy"] != "shared_document" or stats["n_documents"] != N_DOCUMENTS \
            or stats["n_questions"] != N_DOCUMENTS * N_QUESTIONS_PER_DOCUMENT:
        raise ValueError("dataset does not match the 12-document shared-window design")
    requests = {row["request_id"]: row for row in read_jsonl(dataset / "requests.jsonl")}
    pairs = [row for row in read_jsonl(dataset / "pairs.jsonl") if row["split"] == "validation"]
    candidates = []
    selected_pairs = []
    for pair in sorted(pairs, key=lambda row: row["pair_id"]):
        reason = _exclusion_reason(pair)
        if reason is None:
            if not pair["identical_context"] or pair["identical_prompt"]:
                raise ValueError("selected pair lost shared context or distinct prompts")
            selected_pairs.append(pair["pair_id"])
        candidates.append({
            "pair_id": pair["pair_id"], "pair_type": pair["pair_type"],
            "request_ids": [pair["request_id_a"], pair["request_id_b"]],
            "source_doc_ids": pair["source_doc_ids"], "included": reason is None,
            "exclusion_reason": reason,
        })
    if len(selected_pairs) != 24:
        raise ValueError("the exhaustive C1/2048 selection must contain 24 disjoint pairs")
    pair_rows = [row for row in pairs if row["pair_id"] in set(selected_pairs)]
    paired_ids = [request_id for row in pair_rows
                  for request_id in (row["request_id_a"], row["request_id_b"])]
    if len(set(paired_ids)) != 48:
        raise ValueError("selected primary pairs are not request-disjoint")
    group_candidates = [row for row in read_jsonl(dataset / "cohorts.jsonl")
                        if row["split"] == "validation" and row["group_size"] == 4
                        and row["scenario"] == "same_student_burst"]
    group4 = sorted((row for row in group_candidates
                     if row["length_target"] == TARGET_LENGTH), key=lambda row: row["cohort_id"])
    if len(group4) != 12:
        raise ValueError("the exhaustive group-4 sensitivity selection must contain 12 cohorts")
    for row in group4:
        contexts = {requests[request_id]["context_hash"] for request_id in row["request_ids"]}
        prompts = {requests[request_id]["prompt_text"] for request_id in row["request_ids"]}
        if len(contexts) != 1 or len(prompts) != 4:
            raise ValueError("group-4 construction is not shared-context/distinct-question")
    group_candidates_out = [{
        "cohort_id": row["cohort_id"], "length_target": row["length_target"],
        "request_ids": row["request_ids"],
        "included": row["length_target"] == TARGET_LENGTH,
        "exclusion_reason": None if row["length_target"] == TARGET_LENGTH else "length_not_prespecified_2048",
    } for row in sorted(group_candidates, key=lambda row: row["cohort_id"])]
    sources = json.loads((dataset / "source_split.json").read_text())
    manifest = {
        "status": "multisource_selection_frozen_before_features_and_generation",
        "dataset_protocol_sha256": _file_hash(dataset / "protocol.json"),
        "dataset_stats_sha256": _file_hash(dataset / "dataset_stats.json"),
        "source_files_sha256": {name: _file_hash(dataset / name)
                                for name in ("documents.jsonl", "questions.jsonl", "reviews.jsonl")},
        "source_group_ids": sorted(row["source_group_id"] for row in sources["documents"].values()),
        "n_source_document_clusters": len(sources["documents"]),
        "natural_course_material": False, "human_reviewed": False, "formal": False,
        "independence_scope": "distinct deterministic synthetic texts, not independently collected natural courses",
        "interval_scope": "document-cluster resampling within these 12 synthetic generator outputs only",
        "selection_rule": "all validation C1_same_document prefix/prefix pairs at actual length target 2048; no exclusions within this eligible set",
        "candidate_pair_count": len(candidates), "eligible_pair_count": len(selected_pairs),
        "included_pair_count": len(selected_pairs),
        "excluded_pair_count": len(candidates) - len(selected_pairs),
        "exclusion_counts": dict(Counter(row["exclusion_reason"] for row in candidates
                                         if row["exclusion_reason"] is not None)),
        "selected_pair_ids": selected_pairs, "selected_pair_ids_sha256": _hash(selected_pairs),
        "candidate_pairs": candidates,
        "group4_selection_rule": "all 12 same-document validation group-4 cohorts at length target 2048",
        "selected_group4_ids": [row["cohort_id"] for row in group4],
        "selected_group4_ids_sha256": _hash([row["cohort_id"] for row in group4]),
        "candidate_group4": group_candidates_out,
        "question_to_pair_mapping": [{"pair_id": row["pair_id"],
                                      "question_ids": [requests[request_id]["construction"]["question_id"]
                                                       for request_id in (row["request_id_a"], row["request_id_b"])]}
                                     for row in sorted(pair_rows, key=lambda row: row["pair_id"])],
        "fixed_policy": {"rK": 96, "rV": 128, "eta": 0.15,
                         "frozen_thresholds_sha256": THRESHOLDS_SHA256,
                         "threshold_or_rank_tuning_on_this_split": False},
        "fixed_inference": {"dtype": "BF16", "max_new_tokens": 128, "decode_micro_batch": 1,
                            "decoding": "greedy; apply_chat_template; enable_thinking=False; natural EOS"},
        "primary_statistics": {"unit": "source document text hash", "n_boot": 2000, "seed": 42,
                               "logical_saving": "one_minus_sum_submerge_over_sum_independent",
                               "quality": "reference-answer token-overlap QA-F1",
                               "noninferiority_margin": 0.02,
                               "logical_saving_gate": "cluster bootstrap 95% CI lower bound > 0",
                               "quality_gate": "SubMerge-minus-SVD QA-F1 cluster bootstrap 95% CI lower bound > -0.02",
                               "output_agreement": "minimum per-request token-F1 versus independent SVD >= 0.90"},
        "group4_role": "pre-specified larger-cohort sensitivity analysis, not an independent replication of the pair result",
        "human_answer_correctness_evaluated": False,
        "population_or_natural_course_inference_allowed": False,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {key: value for key, value in manifest.items() if key not in ("candidate_pairs", "candidate_group4")}


def _arm_records(root: Path, arm: str) -> list[dict]:
    summary = json.loads((root / arm / "summary.json").read_text())
    if summary["status"] != "course_qa_quality_arm_complete":
        raise ValueError(f"incomplete arm: {root / arm}")
    return read_jsonl(root / arm / "records.jsonl")


def _timing(records: list[dict]) -> dict:
    output = {}
    for field in ("prefill_ms", "reconstruct_overhead_ms", "tpot_ms"):
        values = [float(row[field]) for row in records if row.get(field) is not None]
        output[field] = {"n": len(values), "median": statistics.median(values) if values else None}
    return output


def _cohort_metrics(records: list[dict]) -> dict:
    members = [row for row in records if not row["is_master"]]
    return {
        "n_cohorts": len({row["cohort_id"] for row in records}),
        "n_nonmaster_members": len(members),
        "merged_member_layers": sum(sum(row["layer_mask"].values()) for row in members),
        "eligible_member_layers": sum(len(row["layer_mask"]) for row in members),
        "fallback_members": sum(not row["merge_hit"] for row in members),
    }


def _source_rows(comparison: dict, source_names: dict[str, str]) -> list[dict]:
    grouped = {}
    for row in comparison["records"]:
        grouped.setdefault(row["source_group_ids"][0], []).append(row)
    return [{
        "source_group_id": group, "document_id": source_names[group], "n_questions": len(rows),
        "independent_svd_bytes": int(sum(row["independent_bytes"] for row in rows)),
        "submerge_bytes": int(sum(row["submerge_bytes"] for row in rows)),
        "logical_saving_vs_svd": 1.0 - sum(row["submerge_bytes"] for row in rows) /
            sum(row["independent_bytes"] for row in rows),
        "fullkv_qa_f1": statistics.mean(row["fullkv_score"] for row in rows),
        "svd_qa_f1": statistics.mean(row["svd_score"] for row in rows),
        "submerge_qa_f1": statistics.mean(row["submerge_score"] for row in rows),
        "exact_token_match_vs_svd": statistics.mean(row["submerge_exact_vs_svd"] for row in rows),
    } for group, rows in sorted(grouped.items())]


def audit_run(run_root: Path, selection_path: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError("refuse to overwrite the multi-source audit")
    selection = json.loads(selection_path.read_text())
    expected = {"pairs": set(selection["selected_pair_ids"]),
                "group4": set(selection["selected_group4_ids"])}
    source_split_path = run_root / "dataset/source_split.json"
    source_split = json.loads(source_split_path.read_text())
    if _file_hash(run_root / "dataset/protocol.json") != selection["dataset_protocol_sha256"]:
        raise ValueError("dataset protocol changed after selection")
    source_names = {row["source_group_id"]: document_id
                    for document_id, row in source_split["documents"].items()}
    if set(source_names) != set(selection["source_group_ids"]):
        raise ValueError("source document identities changed after selection")
    results = {}
    for design in ("pairs", "group4"):
        quality_root = run_root / f"{design}_quality"
        comparison = json.loads((quality_root / "comparison.json").read_text())
        primary = comparison["primary"]
        if comparison["n_samples"] != 48 or primary["logical_saving_vs_svd"]["n_clusters"] != 12:
            raise ValueError(f"{design} does not preserve 48 requests and 12 source clusters")
        protocols = {arm: json.loads((quality_root / arm / "protocol.json").read_text())
                     for arm in comparison["arms"]}
        if any(set(protocol["selection_cohort_ids"]) != expected[design]
               for protocol in protocols.values()):
            raise ValueError(f"{design} executed cohorts differ from the frozen exhaustive selection")
        if any(protocol["rK"] != 96 or protocol["rV"] != 128 or protocol["eta"] != 0.15
               or protocol["max_new_tokens"] != 128 or protocol["test_tuning_allowed"] is not False
               for protocol in protocols.values()):
            raise ValueError(f"{design} changed the frozen operating point")
        records = {arm: _arm_records(quality_root, arm) for arm in comparison["arms"]}
        if any(row["human_score"] is not None for rows in records.values() for row in rows):
            raise ValueError("human answer review was not part of this experiment")
        plan_path = run_root / f"{design}_plan/plan_manifest.json"
        plan = json.loads(plan_path.read_text())
        if plan["frozen_thresholds_sha256"] != THRESHOLDS_SHA256 \
                or set(plan["cohort_ids"]) != expected[design]:
            raise ValueError(f"{design} replay plan differs from the frozen policy or selection")
        if protocols["submerge"]["plan_sha256"] != plan["plans_sha256"]:
            raise ValueError(f"{design} SubMerge arm did not use the frozen replay plan")
        results[design] = {
            "comparison": comparison,
            "cohorts": _cohort_metrics(records["submerge"]),
            "prototype_timing_not_end_to_end": {arm: _timing(rows) for arm, rows in records.items()},
            "per_source_document": _source_rows(comparison, source_names),
            "arm_summaries": {arm: json.loads((quality_root / arm / "summary.json").read_text())
                              for arm in comparison["arms"]},
            "records_sha256": {arm: _file_hash(quality_root / arm / "records.jsonl")
                               for arm in comparison["arms"]},
        }
    features = json.loads((run_root / "features/summary.json").read_text())
    if features["n_unique_requests"] != 48 or features["rank"] != 96 \
            or features["max_tokens"] != 16384:
        raise ValueError("feature extraction does not cover all 48 full-length prompts at rank 96")
    pair_primary = results["pairs"]["comparison"]["primary"]
    result = {
        "status": "course_qa_multisource_audit_pass",
        "selection_manifest_sha256": _file_hash(selection_path),
        "selection_integrity_pass": True,
        "formal": False, "natural_course_material": False, "human_answer_reviewed": False,
        "interval_scope": selection["interval_scope"],
        "primary_within_generator_gate_pass": bool(pair_primary["logical_saving_pass"]
                                                   and pair_primary["noninferiority_pass"]
                                                   and pair_primary["output_agreement_gate_pass"]),
        "results": results,
        "features": {key: features[key] for key in ("n_unique_requests", "n_prefill_feature_calls",
                                                    "total_prefill_feature_ms", "max_peak_memory_mib",
                                                    "feature_cache_bytes")},
        "timing_scope": "existing per-request PyTorch prototype fields only; no embedding/ANN, basis comparison, residual selection, RoPE, memory-copy, model-loading or full end-to-end decomposition",
        "quality_scope": "reference-answer QA-F1 and exact output agreement are separate; no human correctness judgment was collected",
        "external_or_physical_memory_claim_allowed": False,
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return {"status": result["status"],
            "primary_within_generator_gate_pass": result["primary_within_generator_gate_pass"],
            "pairs": pair_primary, "group4": results["group4"]["comparison"]["primary"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    sources = subparsers.add_parser("sources")
    sources.add_argument("--out_dir", required=True)
    sources.add_argument("--words_per_document", type=int, default=14000)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--dataset", required=True)
    freeze.add_argument("--out", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--run_root", required=True)
    audit.add_argument("--selection", required=True)
    audit.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "sources":
        result = generate_sources(Path(args.out_dir), args.words_per_document)
    elif args.command == "freeze":
        result = freeze_selection(Path(args.dataset), Path(args.out))
    else:
        result = audit_run(Path(args.run_root), Path(args.selection), Path(args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
