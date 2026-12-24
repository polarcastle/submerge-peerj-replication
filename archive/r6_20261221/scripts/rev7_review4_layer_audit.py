#!/usr/bin/env python
"""Export every frozen r4 layer-screening decision and its actual byte outcome."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.vllm_request_registry import load_prompt_registry
from submerge.workloads.course_qa import read_jsonl

LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


def calibration_scope(path: Path, new_document_ids: set[str], new_pair_ids: set[str]) -> dict:
    rows = read_jsonl(path)
    pair_ids = {row["pair_id"] for row in rows}
    document_ids = {document for row in rows for document in row["source_doc_ids"]}
    if len(rows) != 412 or len(pair_ids) != len(rows) \
            or any(row["split"] != "calibration" for row in rows):
        raise ValueError("unexpected frozen calibration scope")
    return {
        "source": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_pairs": len(rows),
        "pair_ids": sorted(pair_ids),
        "source_document_ids": sorted(document_ids),
        "new_document_id_overlap": sorted(document_ids & new_document_ids),
        "new_pair_id_overlap": sorted(pair_ids & new_pair_ids),
        "boundary": "No document/pair identifier overlap with the 12 multisource templates; this does not establish natural-source independence.",
    }


def audit_layers(source: Path, calibration_predictions: Path | None = None) -> tuple[dict, list[dict]]:
    rows = []
    new_document_ids = set()
    new_pair_ids = set()
    for index in range(6):
        root = source / f"micro_{index:02d}"
        manifest = json.loads((root / "plan/plan_manifest.json").read_text())
        if manifest["frozen_thresholds_sha256"] != "5398a6940a77594e189ce1c0131505dfd06a7ce2fa59bbe3ddf4b405472b5e49" \
                or manifest["labels_used"] is not False:
            raise ValueError("r4 layer audit used an unexpected threshold set")
        tau_s = manifest["rc_psm"]["tau_s"]
        tau_rho = manifest["rc_psm"]["tau_rho"]
        plans = read_jsonl(root / "plan/plans.jsonl")
        if len(plans) != 1:
            raise ValueError("each r4 micro-batch has one fuzzy pair")
        plan = plans[0]
        new_pair_ids.add(plan["cohort_id"])
        registry = load_prompt_registry(root / "registry_final.json")
        by_id = {registration.envelope.request_id: registration
                 for registration in registry.registrations}
        for request in read_jsonl(root / "dataset/requests.jsonl"):
            new_document_ids.add(request["source_doc_id"])
        prompt_tokens = {row["request_id"]: row["prompt_tokens"]
                         for row in read_jsonl(root / "workload.jsonl")}
        raw = [json.loads(path.read_text())
               for path in sorted((root / "hybrid/shadow").glob("block_*/layer_*.json"))]
        for member_id, member in plan["members"].items():
            if member["role"] != "member":
                continue
            member_hash = by_id[member_id].content_hash
            mask = {int(layer): bool(keep) for layer, keep in member["layer_mask"].items()}
            evidence = {int(layer): value for layer, value in member["evidence_by_layer"].items()}
            if set(mask) != set(LAYERS) or set(evidence) != set(LAYERS):
                raise ValueError("incomplete layer evidence")
            for layer in LAYERS:
                item = evidence[layer]
                similarity = float(item["similarity"])
                residual = float(item["projection_residual"])
                if not math.isfinite(similarity) or not math.isfinite(residual):
                    raise ValueError("non-finite r4 layer evidence")
                expected = similarity >= tau_s and residual <= tau_rho
                if mask[layer] != expected:
                    raise ValueError("frozen mask differs from the two frozen thresholds")
                matches = [record for record in raw if record["layer"]["layer_idx"] == layer
                           and record["layer"]["content_hash"] == member_hash]
                if len(matches) != 1:
                    raise ValueError("layer record does not uniquely match the member")
                state = matches[0]["layer"]
                merged = state["role"] == "cohort_member"
                if merged != mask[layer]:
                    raise ValueError("runtime role differs from the frozen mask")
                prefill_tokens = state["tokens"] - state["decode_steps"]
                if prefill_tokens != prompt_tokens[member_id]:
                    raise ValueError("layer token extent differs from the original prompt")
                independent_bytes = (prefill_tokens + 256) * (state["rank_k"] + state["rank_v"]) * 4 * 2
                actual_bytes = int(state["compressed_bytes"])
                reasons = []
                if similarity < tau_s:
                    reasons.append("similarity_below_tau_s")
                if residual > tau_rho:
                    reasons.append("projection_residual_above_tau_rho")
                rows.append({
                    "micro_batch": index, "cohort_id": plan["cohort_id"],
                    "master_request_id": plan["master_request_id"], "member_request_id": member_id,
                    "layer": layer, "similarity": similarity,
                    "projection_residual": residual, "tau_s": tau_s, "tau_rho": tau_rho,
                    "frozen_mask": mask[layer], "rejection_reasons": reasons,
                    "plan_decision": member["decision"], "runtime_role": state["role"],
                    "prefill_tokens": prefill_tokens,
                    "independent_prefill_bytes": independent_bytes,
                    "actual_prefill_bytes": actual_bytes,
                    "positive_byte_gain": independent_bytes > actual_bytes,
                    "byte_gain": independent_bytes - actual_bytes,
                    "spectral_gap": item["spectral_gap"],
                    "per_head_similarity": item["per_head_similarity"],
                    "per_head_residual": item["per_head_residual"],
                    "per_head_spectral_gap": item["per_head_spectral_gap"],
                    "orthogonality_error": item["orthogonality_error"],
                    "scope": "frozen policy screening plus actual prefill-state accounting; not a safety guarantee",
                })
    admitted = [row for row in rows if row["frozen_mask"]]
    risk = json.loads((ROOT / "evidence/risk_comparison/summary.json").read_text())
    summary = {
        "status": "review4_layer_policy_audit_complete",
        "n_fuzzy_cohorts": len(new_pair_ids), "n_member_layer_decisions": len(rows),
        "admitted_layers": len(admitted), "rejected_layers": len(rows) - len(admitted),
        "admitted_layers_with_positive_actual_byte_gain": sum(row["positive_byte_gain"] for row in admitted),
        "rejection_reason_counts": {
            reason: sum(reason in row["rejection_reasons"] for row in rows)
            for reason in ("similarity_below_tau_s", "projection_residual_above_tau_rho")},
        "frozen_thresholds_sha256": "5398a6940a77594e189ce1c0131505dfd06a7ce2fa59bbe3ddf4b405472b5e49",
        "thresholds_retuned_on_these_12_documents": False,
        "formal_gate": {
            "source": "evidence/risk_comparison/summary.json",
            "n_evaluation": risk["n_evaluation"], "n_safe": risk["n_safe_evaluation"],
            "n_unsafe": risk["n_unsafe_evaluation"],
            "formal_400_400_gate_satisfied": risk["formal_400_400_gate_satisfied"],
            "mcnemar_p": risk["rc_psm_vs_rev6_two_stage"]["mcnemar_rc_psm_vs_rev6_two_stage"]["p_value_exact"],
            "safe_recall_ci95": risk["rc_psm_vs_rev6_two_stage"]["safe_recall"]["ci95"],
            "fmr_ci95": risk["rc_psm_vs_rev6_two_stage"]["fmr"]["ci95"],
        },
        "calibration_scope": calibration_scope(calibration_predictions, new_document_ids, new_pair_ids)
            if calibration_predictions else None,
        "safety_certification_claimed": False,
        "physical_memory_saving_claimed": False,
    }
    if len(rows) != 48 or len(admitted) != 23:
        raise ValueError("the r4 layer decision count changed")
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "evidence/hybrid_native_eviction/full"))
    parser.add_argument("--calibration_predictions", default=None)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite the layer-policy audit")
    out.mkdir(parents=True, exist_ok=True)
    summary, rows = audit_layers(Path(args.source),
                                 Path(args.calibration_predictions) if args.calibration_predictions else None)
    with (out / "layer_rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
