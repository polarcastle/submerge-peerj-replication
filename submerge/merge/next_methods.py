"""Offline next-generation merge variants evaluated on identical captured states."""
from __future__ import annotations

import copy
import hashlib
import json
import statistics
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import torch

from ..compress.svd_compressor import SVDCompressor, right_singular_basis
from .merger import merge_member


def load_snapshot(path: str | Path) -> SVDCompressor:
    data = torch.load(Path(path), map_location="cpu", weights_only=False)
    latent_k = data["latent_k"]
    latent_v = data["latent_v"]
    reference_k = data["reference_k"]
    reference_v = data["reference_v"]
    if reference_k.ndim != 3 or reference_k.shape != reference_v.shape:
        raise ValueError("snapshot reference K/V must have matching [tokens,heads,dim] shapes")
    if tuple(latent_k.shape[:2]) != (reference_k.shape[1], reference_k.shape[0]):
        raise ValueError("snapshot latent and reference shapes do not match")
    compressor = SVDCompressor(int(data["layer_idx"]), int(latent_k.shape[0]),
        int(reference_k.shape[-1]), int(latent_k.shape[-1]), int(latent_v.shape[-1]))
    compressor.key_basis = data["key_basis"]
    compressor.value_basis_used = data["value_basis"]
    compressor.Z_K = latent_k
    compressor.Z_V = latent_v
    compressor.n_tokens = int(data["n_tokens"])
    compressor._reference_k = reference_k.permute(1, 0, 2).contiguous()
    return compressor


def independent_key(compressor: SVDCompressor) -> torch.Tensor:
    return compressor.reconstruct()[0].float()


def reference_key(compressor: SVDCompressor) -> torch.Tensor:
    original = getattr(compressor, "_reference_k", None)
    return original.float() if original is not None else independent_key(compressor)


def copy_with_key_state(compressor: SVDCompressor, key: torch.Tensor,
                        basis: torch.Tensor) -> SVDCompressor:
    result = copy.deepcopy(compressor)
    result.key_basis = basis.to(compressor.key_basis.dtype)
    result.Z_K = torch.bmm(key, result.key_basis.float()).to(compressor.Z_K.dtype)
    result.residual_k = None
    result.residual_v = None
    result.merged_correction = None
    result.n_tokens = key.shape[1]
    return result


def joint_basis(keys: list[torch.Tensor], rank: int) -> torch.Tensor:
    if not keys or keys[0].ndim != 3 or rank < 1:
        raise ValueError("joint basis expects [heads,tokens,dim] keys and positive rank")
    if any(key.shape[0] != keys[0].shape[0] or key.shape[2] != keys[0].shape[2]
           for key in keys):
        raise ValueError("all keys must have the same heads and feature dimension")
    bases = []
    for head in range(keys[0].shape[0]):
        moment = None
        for key in keys:
            current = key[head].float()
            value = current.T @ current / max(current.shape[0], 1)
            moment = value if moment is None else moment + value
        basis, _ = right_singular_basis(moment / len(keys), min(rank, moment.shape[0]))
        bases.append(basis)
    return torch.stack(bases)


def medoid_costs(coefficients: list[torch.Tensor],
                 bases: list[torch.Tensor] | None = None) -> list[float]:
    if len(coefficients) < 2:
        return [0.0] * len(coefficients)
    if bases is not None and len(bases) != len(coefficients):
        raise ValueError("bases and coefficients must have the same length")
    scale = sum(item.float().norm().item() ** 2 for item in coefficients) ** 0.5
    scale = max(scale, 1e-12)
    costs = []
    for master, reference in enumerate(coefficients):
        total = 0.0
        ref = reference.float()
        for member, current in enumerate(coefficients):
            if member == master:
                continue
            current = current.float()
            if bases is None:
                shared = current
                projection_loss = 0.0
            else:
                master_basis = bases[master].float()
                member_basis = bases[member].float()
                transition = torch.bmm(member_basis.transpose(1, 2), master_basis)
                shared = torch.bmm(current, transition)
                key = torch.bmm(current, member_basis.transpose(1, 2))
                projected = torch.bmm(shared, master_basis.transpose(1, 2))
                projection_loss = (key - projected).norm().item() ** 2
            count = min(ref.shape[1], shared.shape[1])
            difference = (ref[:, :count] - shared[:, :count]).norm().item() ** 2
            tail = shared[:, count:].norm().item() ** 2
            total += (difference + tail + projection_loss) ** 0.5 / scale
        costs.append(total)
    return costs


def choose_medoid(coefficients: list[torch.Tensor],
                  bases: list[torch.Tensor] | None = None) -> int:
    costs = medoid_costs(coefficients, bases)
    return min(range(len(costs)), key=lambda index: (costs[index], index))


def merged_metrics(before: SVDCompressor, after: SVDCompressor,
                   merged_bytes: int) -> dict:
    independent = independent_key(before)
    reference = reference_key(before)
    actual = after.reconstruct()[0].float()
    independent_denominator = independent.norm().clamp_min(1e-12).item()
    reference_denominator = reference.norm().clamp_min(1e-12).item()
    independent_bytes = int(before.num_bytes())
    squared_error = (actual - reference).norm().item() ** 2
    return {
        "relative_key_error": squared_error ** 0.5 / reference_denominator,
        "squared_key_error": squared_error,
        "reference_squared_norm": reference_denominator ** 2,
        "relative_to_independent_error": ((actual - independent).norm().item()
                                          / independent_denominator),
        "independent_reference_error": ((independent - reference).norm().item()
                                        / reference_denominator),
        "independent_bytes": independent_bytes,
        "merged_bytes": int(merged_bytes),
        "logical_saving_fraction": (independent_bytes - int(merged_bytes)) / independent_bytes,
        "positive_logical_gain": int(merged_bytes) < independent_bytes,
    }


def token_alignment(master_ids: list[int], member_ids: list[int]) -> list[int]:
    """Map each member row to an exact matching master row, or -1 when unmatched."""
    matcher = SequenceMatcher(None, master_ids, member_ids, autojunk=False)
    mapping = [-1] * len(member_ids)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[block.b + offset] = block.a + offset
    matched = [index for index in mapping if index >= 0]
    if any(index >= 0 and master_ids[index] != member_ids[j]
           for j, index in enumerate(mapping)):
        raise AssertionError("aligned rows must contain identical token IDs")
    if any(later <= earlier for earlier, later in zip(matched, matched[1:])):
        raise AssertionError("token alignment must be monotonic and one-to-one")
    return mapping


def alignment_summary(mapping: list[int]) -> dict:
    return {"matched_positions": sum(index >= 0 for index in mapping),
            "unmatched_positions": sum(index < 0 for index in mapping),
            "mapping_sha256": hashlib.sha256(json.dumps(mapping,
                separators=(",", ":")).encode()).hexdigest()}


def evaluate_pair(compressors: list[SVDCompressor], *, eta: float = 0.15,
                  variant: str = "current",
                  token_ids: tuple[list[int], list[int]] | None = None) -> dict:
    if len(compressors) != 2 or compressors[0].layer_idx != compressors[1].layer_idx:
        raise ValueError("evaluate_pair expects two states from the same layer")
    if variant not in ("current", "medoid", "longest", "joint", "joint_medoid",
                       "aligned", "aligned_longest"):
        raise ValueError("unknown merge variant")
    keys = [reference_key(compressor) for compressor in compressors]
    if variant in ("joint", "joint_medoid"):
        basis = joint_basis(keys, compressors[0].rK)
        states = [copy_with_key_state(compressor, key, basis)
                  for compressor, key in zip(compressors, keys)]
    else:
        states = [copy.deepcopy(compressor) for compressor in compressors]
    costs = medoid_costs([state.Z_K for state in states],
                         [state.key_basis for state in states])
    if variant in ("medoid", "joint_medoid"):
        master = choose_medoid([state.Z_K for state in states],
                               [state.key_basis for state in states])
    elif variant in ("longest", "aligned_longest"):
        master = max(range(2), key=lambda index: (states[index].n_tokens, -index))
    else:
        master = 0
    member = 1 - master
    mapping = None
    if variant in ("aligned", "aligned_longest"):
        if token_ids is None:
            raise ValueError("aligned variants require master/member token IDs")
        mapping = token_alignment(token_ids[master], token_ids[member])
        if len(mapping) != states[member].n_tokens:
            raise ValueError("token IDs and member compressor length differ")
    before = copy.deepcopy(states[member])
    breakdown = {}
    merged_bytes = merge_member(states[master], states[member], eta,
                                breakdown=breakdown, basis_transition=True,
                                master_row_indices=mapping)
    result = merged_metrics(before, states[member], merged_bytes)
    result.update({"variant": variant, "layer_idx": int(states[member].layer_idx),
                   "master_index": master, "member_index": member,
                   **(alignment_summary(mapping) if mapping is not None else {}),
                   "medoid_costs": costs,
                   "aligned_positions": (sum(index >= 0 for index in mapping)
                                          if mapping is not None else 0),
                   "unmatched_positions": (sum(index < 0 for index in mapping)
                                            if mapping is not None else 0),
                   "residual_rows": int(breakdown["residual_rows"]),
                   "residual_index_bytes": int(breakdown.get("residual_index", 0)),
                   "delta_rank": int(breakdown["delta_rank_rc"])})
    return result


def allocate_layer_rates(records: list[dict], *, budget_bytes: int) -> dict:
    """Greedily minimize absolute squared Key error under a fixed byte budget."""
    by_layer = defaultdict(list)
    for record in records:
        by_layer[int(record["layer_idx"])].append(record)
    options = {layer: sorted(rows, key=lambda row: (row["eta"], row["merged_bytes"]))
               for layer, rows in by_layer.items()}
    selected = {layer: 0 for layer in options}
    spent = sum(options[layer][0]["merged_bytes"] for layer in options)
    if spent > budget_bytes:
        raise ValueError("minimum-rate plan exceeds the fixed byte budget")
    while True:
        best = None
        for layer, rows in options.items():
            index = selected[layer]
            if index + 1 >= len(rows):
                continue
            before = rows[index]
            after = rows[index + 1]
            gain = before["squared_key_error"] - after["squared_key_error"]
            cost = after["merged_bytes"] - before["merged_bytes"]
            if gain <= 0 or spent + cost > budget_bytes:
                continue
            priority = (gain / max(cost, 1), gain, -cost, -layer)
            if best is None or priority > best[0]:
                best = (priority, layer, cost)
        if best is None:
            break
        _, layer, cost = best
        selected[layer] += 1
        spent += cost
    chosen = [options[layer][index] for layer, index in sorted(selected.items())]
    total_squared_error = sum(row["squared_key_error"] for row in chosen)
    baseline = []
    for layer, rows in options.items():
        fixed = [row for row in rows if row["eta"] == 0.15]
        if len(fixed) != 1:
            raise ValueError("each layer requires exactly one fixed eta=0.15 fallback")
        baseline.append(fixed[0])
    baseline_bytes = sum(row["merged_bytes"] for row in baseline)
    baseline_error = sum(row["squared_key_error"] for row in baseline)
    selection_path = "greedy_marginal_gain"
    if baseline_bytes <= budget_bytes and baseline_error < total_squared_error:
        chosen = sorted(baseline, key=lambda row: row["layer_idx"])
        spent = baseline_bytes
        total_squared_error = baseline_error
        selection_path = "fixed_eta_noninferiority_fallback"
    total_reference_norm = sum(row["reference_squared_norm"] for row in chosen)
    return {
        "layer_eta": {str(row["layer_idx"]): row["eta"] for row in chosen},
        "merged_bytes": spent,
        "budget_bytes": int(budget_bytes),
        "within_budget": spent <= budget_bytes,
        "selection_path": selection_path,
        "squared_key_error": total_squared_error,
        "aggregate_relative_key_error": (total_squared_error / max(total_reference_norm, 1e-12)) ** 0.5,
        "records": chosen,
    }


def independent_metrics(compressor: SVDCompressor) -> dict:
    actual = independent_key(compressor)
    reference = reference_key(compressor)
    error = (actual - reference).norm().item() ** 2
    return {"squared_key_error": error,
            "reference_squared_norm": reference.norm().clamp_min(1e-12).item() ** 2,
            "independent_bytes": int(compressor.num_bytes()),
            "merged_bytes": int(compressor.num_bytes())}


def principal_gate(compressors: list[SVDCompressor], tau: float) -> bool:
    if len(compressors) != 2:
        raise ValueError("principal gate expects two states")
    scores = []
    for left, right in zip(compressors[0].key_basis, compressors[1].key_basis):
        scores.append(((left.float().T @ right.float())
                       .pow(2).sum() / left.shape[-1]).item())
    return statistics.fmean(scores) >= tau


def build_gated_plan(states_by_layer: dict[int, list[SVDCompressor]],
                     token_ids: tuple[list[int], list[int]], *,
                     eta_grid: list[float], tau: float) -> dict:
    """Plan only gate-admitted layers; rejected layers retain independent SVD."""
    all_options = []
    admitted = []
    rejected = []
    for layer, states in sorted(states_by_layer.items()):
        if principal_gate(states, tau):
            admitted.append(layer)
            for eta in eta_grid:
                row = evaluate_pair(states, eta=eta, variant="aligned_longest", token_ids=token_ids)
                row["eta"] = eta
                all_options.append(row)
        else:
            rejected.append(layer)
    if not admitted:
        raise ValueError("no admitted layers; use independent SVD")
    baseline = [row for row in all_options if row["eta"] == 0.15]
    budget = sum(row["merged_bytes"] for row in baseline)
    allocated = allocate_layer_rates(all_options, budget_bytes=budget)
    selected = allocated.pop("records")
    selected_by_layer = {row["layer_idx"]: row for row in selected}
    baseline_by_layer = {row["layer_idx"]: row for row in baseline}
    gated_records = []
    fixed_records = []
    for layer, states in sorted(states_by_layer.items()):
        if layer in selected_by_layer:
            gated_records.append(selected_by_layer[layer])
            fixed_records.append(baseline_by_layer[layer])
        else:
            longest = max(range(2), key=lambda index: (states[index].n_tokens, -index))
            independent = independent_metrics(states[1 - longest])
            independent.update({"layer_idx": layer})
            gated_records.append(independent)
            fixed_records.append(independent)
    def summarize(records):
        return {"member_bytes": sum(row["merged_bytes"] for row in records),
                "squared_key_error": sum(row["squared_key_error"] for row in records),
                "aggregate_relative_key_error": (sum(row["squared_key_error"] for row in records)
                    / sum(row["reference_squared_norm"] for row in records)) ** 0.5}
    result = summarize(gated_records)
    full_eta = {str(layer): 0.15 for layer in states_by_layer}
    full_eta.update({str(row["layer_idx"]): row["eta"] for row in selected})
    first_states = next(iter(states_by_layer.values()))
    master = max(range(2), key=lambda index: (first_states[index].n_tokens, -index))
    member = 1 - master
    result.update({"layer_eta": full_eta,
                   "allocated_layer_eta": {str(row["layer_idx"]): row["eta"] for row in selected},
                   "admitted_layers": admitted, "rejected_layers": rejected,
                   "admitted_budget_bytes": budget,
                   "admitted_allocated_bytes": allocated["merged_bytes"],
                   "within_admitted_budget": allocated["within_budget"],
                   "selection_path": allocated["selection_path"],
                   "fixed_aligned_gated": summarize(fixed_records),
                   "mapping_summary": alignment_summary(token_alignment(token_ids[master], token_ids[member])),
                   "records": gated_records})
    return result
