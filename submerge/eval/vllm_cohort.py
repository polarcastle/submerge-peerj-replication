"""Controlled cohort certification and basis-transition merging for vLLM state stores."""
from __future__ import annotations

import json
import math
import os

from ..compress.accounting import merged_svd_breakdown
from ..merge.merger import CompressedReq, merge_member, pair_principal_angle_score
from ..merge.next_methods import alignment_summary, token_alignment


def cohort_eta_for_layer(layer_idx: int, default_eta: float) -> float:
    raw = os.environ.get("SUBMERGE_COHORT_ETA_BY_LAYER")
    if raw is None:
        return default_eta
    mapping = json.loads(raw)
    if not isinstance(mapping, dict) or str(layer_idx) not in mapping:
        raise ValueError("per-layer cohort eta plan lacks the active layer")
    eta = float(mapping[str(layer_idx)])
    if not math.isfinite(eta) or not 0 < eta <= 1:
        raise ValueError("invalid per-layer cohort eta")
    return eta


def _fallback(member, reason: str, **extra) -> dict:
    report = {"merged": False, "reason": reason, "policy_reject": True,
              "role": "independent_svd", "requires_output_quality_evaluation": True,
              **extra}
    member.merge_report = report
    return report


def merge_cohort_member(store, member_block: int, master_block: int,
                        *, tau: float, eta: float) -> dict:
    if not 0 < tau <= 1.0001 or not 0 < eta <= 1:
        raise ValueError("invalid cohort tau or residual budget")
    member = store.get(member_block)
    master = store.get(master_block)
    if not member.cohort_eligible or not master.cohort_eligible:
        return _fallback(member, "cohort_not_eligible")
    if member_block == master_block:
        raise ValueError("master and member must be distinct requests")
    if member.role == "cohort_member":
        return {**member.merge_report, "reason": "already_merged"}
    if member.role != "independent_svd":
        raise RuntimeError("a compressed request must not be merged twice")
    member_registration = member.identity.registration
    master_registration = master.identity.registration
    if member_registration is None or master_registration is None:
        return _fallback(member, "unregistered_prompt")
    decision = store.tracker.registry.evaluate_pair(
        member_registration.envelope.prompt_token_ids,
        master_registration.envelope.prompt_token_ids)
    if not decision["allow_merge"]:
        return _fallback(member, decision["reason"])
    score, _ = pair_principal_angle_score(
        CompressedReq(member_registration.envelope.request_id, "",
                      {store.layer_idx: member.compressor}),
        CompressedReq(master_registration.envelope.request_id, "",
                      {store.layer_idx: master.compressor}), [store.layer_idx])
    if not math.isfinite(score):
        return _fallback(member, "invalid_principal_angle")
    policy = member_registration.merge_policy
    if policy == "frozen_rc_psm":
        mask = dict(member_registration.layer_mask or ())
        if store.layer_idx not in mask:
            return _fallback(member, "frozen_layer_missing", score=score, tau=tau,
                             merge_policy=policy, plan_sha256=member_registration.plan_sha256)
        if not mask[store.layer_idx]:
            return _fallback(member, "frozen_rc_psm_reject", score=score, tau=tau,
                             merge_policy=policy, plan_sha256=member_registration.plan_sha256)
    elif score < tau:
        return _fallback(member, "below_tau", score=score, tau=tau)
    independent_bytes = int(member.compressor.num_bytes())
    independent_k, independent_v = member.compressor.reconstruct()
    independent_k = independent_k.clone()
    independent_v = independent_v.clone()
    alignment = os.environ.get("SUBMERGE_COHORT_ALIGNMENT")
    mapping = None
    if alignment is not None:
        if alignment != "exact_token_sequence_match_v1":
            raise ValueError("unsupported cohort alignment")
        mapping = token_alignment(list(master_registration.envelope.prompt_token_ids),
                                  list(member_registration.envelope.prompt_token_ids))
    merge_breakdown = {}
    member_bytes = merge_member(master.compressor, member.compressor, eta,
                                breakdown=merge_breakdown, basis_transition=True,
                                master_row_indices=mapping)
    bytes_breakdown = merged_svd_breakdown(merge_breakdown)
    if sum(bytes_breakdown.values()) != member_bytes:
        raise RuntimeError("vLLM merged-member seven-component accounting mismatch")
    merged_k, merged_v = member.compressor.reconstruct()
    key_error = ((merged_k - independent_k).float().norm()
                 / independent_k.float().norm().clamp_min(1e-12)).item()
    value_error = ((merged_v - independent_v).float().norm()
                   / independent_v.float().norm().clamp_min(1e-12)).item()
    member.accounting_bytes = int(member_bytes)
    member.role = "cohort_member"
    member.basis_version = master.basis_version
    master.role = "cohort_master"
    report = {
        "merged": True,
        "reason": decision["reason"],
        "policy_reject": False,
        "score": score,
        "tau": tau,
        "eta": eta,
        "merge_policy": policy,
        "plan_sha256": member_registration.plan_sha256,
        "basis_transition": True,
        "alignment": alignment or "positional_prefix_v0",
        "aligned_positions": sum(index >= 0 for index in mapping) if mapping is not None else 0,
        "unmatched_positions": sum(index < 0 for index in mapping) if mapping is not None else 0,
        "alignment_summary": alignment_summary(mapping) if mapping is not None else None,
        "member_bytes": int(member_bytes),
        "independent_bytes": independent_bytes,
        "positive_logical_gain": int(member_bytes) < independent_bytes,
        "logical_bytes_saved": independent_bytes - int(member_bytes),
        "bytes_breakdown": bytes_breakdown,
        "merge_induced_key_relative_error": key_error,
        "merge_induced_value_relative_error": value_error,
        "master_block_id": master_block,
        "member_block_id": member_block,
        "basis_version": member.basis_version,
        "requires_output_quality_evaluation": True,
    }
    member.merge_report = report
    master.merge_report = dict(report)
    return report


def merge_registered_cohort(store, *, tau: float, eta: float) -> dict:
    members = sorted((state for state in store.active_states()
                      if state.cohort_eligible
                      and state.identity.registration is not None
                      and state.identity.registration.envelope.request_id
                      != state.identity.registration.master_request_id),
                     key=lambda state: state.identity.block_id)
    if not members:
        return {"merged": False, "reason": "no_unique_registered_member",
                "policy_reject": True, "requires_output_quality_evaluation": True}
    reports = []
    for member in members:
        if member.role == "cohort_member":
            reports.append({**member.merge_report, "reason": "already_merged"})
            continue
        registration = member.identity.registration
        masters = [state for state in store.active_states()
                   if state.cohort_eligible
                   and state.identity.registration is not None
                   and state.identity.registration.envelope.request_id == registration.master_request_id
                   and state.identity.registration.cohort_id == registration.cohort_id
                   and state.identity.compatibility_key == member.identity.compatibility_key]
        if not masters:
            reports.append(_fallback(member, "master_mismatch"))
            continue
        master = max(masters, key=lambda state: state.basis_version)
        reports.append(merge_cohort_member(store, member.identity.block_id,
                                           master.identity.block_id, tau=tau, eta=eta))
    if len(reports) == 1:
        return reports[0]
    return {"merged": any(report.get("merged", False) for report in reports),
            "reason": "multi_member_cohort", "member_reports": reports,
            "policy_reject": not any(report.get("merged", False) for report in reports),
            "requires_output_quality_evaluation": True}
