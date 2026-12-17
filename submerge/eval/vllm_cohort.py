"""Controlled cohort certification and basis-transition merging for vLLM state stores."""
from __future__ import annotations

import math

from ..merge.merger import CompressedReq, merge_member, pair_principal_angle_score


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
    if score < tau:
        return _fallback(member, "below_tau", score=score, tau=tau)
    independent_k, independent_v = member.compressor.reconstruct()
    independent_k = independent_k.clone()
    independent_v = independent_v.clone()
    member_bytes = merge_member(master.compressor, member.compressor, eta,
                                basis_transition=True)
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
        "basis_transition": True,
        "member_bytes": int(member_bytes),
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
    members = [state for state in store.active_states()
               if state.cohort_eligible
               and state.identity.registration is not None
               and state.identity.registration.envelope.request_id
               != state.identity.registration.master_request_id]
    if len(members) != 1:
        return {"merged": False, "reason": "no_unique_registered_member",
                "policy_reject": True, "requires_output_quality_evaluation": True}
    member = members[0]
    master_id = member.identity.registration.master_request_id
    masters = [state for state in store.active_states()
               if state.cohort_eligible
               and state.identity.registration is not None
               and state.identity.registration.envelope.request_id == master_id
               and state.identity.registration.cohort_id == member.identity.registration.cohort_id
               and state.identity.compatibility_key == member.identity.compatibility_key]
    if not masters:
        return _fallback(member, "master_mismatch")
    master = max(masters, key=lambda state: state.basis_version)
    return merge_cohort_member(store, member.identity.block_id,
                               master.identity.block_id, tau=tau, eta=eta)
