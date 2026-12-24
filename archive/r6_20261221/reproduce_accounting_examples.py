#!/usr/bin/env python3
"""Build, serialize, reload, and decode corrected SubMerge accounting examples."""
import argparse
import io
import json
import random
import statistics
from pathlib import Path

import torch

from submerge.compress.svd_compressor import SVDCompressor
from submerge.merge.merger import merge_member

LAYERS = (3, 7)
HEADS = 2
HEAD_DIM = 64
RANK = 16


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def make_compressor(layer, tokens):
    compressor = SVDCompressor(layer, HEADS, HEAD_DIM, rK=RANK, rV=RANK)
    key = torch.randn(HEADS, tokens, HEAD_DIM, dtype=torch.bfloat16)
    value = torch.randn(HEADS, tokens, HEAD_DIM, dtype=torch.bfloat16)
    compressor.compress_prefill(key, value)
    return compressor


def decode_member(master, member):
    correction = member.merged_correction
    coefficients = torch.zeros_like(member.Z_K)
    master_coefficients = master.Z_K
    aligned = min(master_coefficients.shape[1], coefficients.shape[1])
    for head, (left, right) in enumerate(correction["factors"]):
        coefficients[head, :aligned] = (master_coefficients[head, :aligned].float()
                                         + left.float() @ right.float())
    tail = correction["tail"]
    if tail.numel():
        coefficients[:, aligned:] = tail
    coefficients = coefficients.to(member.Z_K.dtype)
    key = torch.bmm(coefficients.float(), member.key_basis.float().transpose(1, 2)).to(member.Z_K.dtype)
    indices = correction["residual_row_idx"]
    if indices:
        key[:, indices] = key[:, indices] + member.residual_k[:, indices]
    value = torch.bmm(member.Z_V.float(), member.value_basis_used.float().transpose(1, 2)).to(member.Z_V.dtype)
    return key, value


def serialize_roundtrip(master, members):
    payload = {
        "master": {
            "coefficients": master.Z_K,
            "key_basis": master.key_basis,
            "value_latent": master.Z_V,
            "private_value_basis": master.value_basis_used,
        },
        "members": [],
    }
    for member in members:
        correction = member.merged_correction
        payload["members"].append({
            "factors": correction["factors"],
            "tail": correction["tail"],
            "indices": correction["residual_row_idx"],
            "residual_values": member.residual_k[:, correction["residual_row_idx"]],
            "value_latent": member.Z_V,
            "private_value_basis": member.value_basis_used,
            "key_basis": member.key_basis,
            "n_tokens": member.n_tokens,
            "rV": member.rV,
            "head_dim": member.head_dim,
        })
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    container_bytes = len(buffer.getvalue())
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=False)
    master = restored["master"]
    key = torch.bmm(master["coefficients"].float(), master["key_basis"].float().transpose(1, 2)).to(
        master["coefficients"].dtype)
    value = torch.bmm(master["value_latent"].float(),
                      master["private_value_basis"].float().transpose(1, 2)).to(master["value_latent"].dtype)
    master_decoded = (key, value)
    errors = []
    for member in restored["members"]:
        coefficients = torch.zeros(HEADS, member["n_tokens"], member["rV"], dtype=torch.bfloat16)
        aligned = min(master["coefficients"].shape[1], member["n_tokens"])
        for head, (left, right) in enumerate(member["factors"]):
            coefficients[head, :aligned] = (master["coefficients"][head, :aligned].float()
                                             + left.float() @ right.float())
        if member["tail"].numel():
            coefficients[:, aligned:] = member["tail"]
        key = torch.bmm(coefficients.float(), member["key_basis"].float().transpose(1, 2)).to(
            coefficients.dtype)
        if member["indices"]:
            key[:, member["indices"]] += member["residual_values"]
        value = torch.bmm(member["value_latent"].float(),
                          member["private_value_basis"].float().transpose(1, 2)).to(member["value_latent"].dtype)
        errors.append((key, value))
    return container_bytes, master_decoded, errors


def raw_member_bytes(member):
    correction = member.merged_correction
    return (sum(nbytes(left) + nbytes(right) for left, right in correction["factors"])
            + nbytes(correction["tail"])
            + 4 * len(correction["residual_row_idx"])
            + nbytes(member.residual_k[:, correction["residual_row_idx"]])
            + nbytes(member.Z_V) + nbytes(member.value_basis_used))


def raw_payload_bytes(master, members):
    total = sum(nbytes(getattr(master, name))
                for name in ("Z_K", "key_basis", "Z_V", "value_basis_used"))
    total += sum(raw_member_bytes(member) for member in members)
    return total


def run_group(group_id, members_count, base_tokens):
    master = {layer: make_compressor(layer, base_tokens + 31) for layer in LAYERS}
    members = []
    for index in range(members_count - 1):
        tokens = max(32, base_tokens + 53 * (index + 1) - (37 if index % 2 else 0))
        members.append({layer: make_compressor(layer, tokens) for layer in LAYERS})
    independent_bytes = sum(c.num_bytes() for c in master.values())
    independent_bytes += sum(c.num_bytes() for member in members for c in member.values())
    independent_reconstruction = [
        {layer: member[layer].reconstruct() for layer in LAYERS} for member in members
    ]
    master_reconstruction = {layer: master[layer].reconstruct() for layer in LAYERS}
    components = {key: 0 for key in ("shared_basis_amortized", "master_cache", "deltaC_factors",
                                     "residual_delta", "residual_index", "value_latent",
                                     "private_value_basis")}
    merged_bytes = 0
    raw_total = 0
    container_total = 0
    decoded_by_layer = {}
    for layer in LAYERS:
        primary = master[layer]
        primary_total = primary.num_bytes()
        shared = nbytes(primary.key_basis)
        private = nbytes(primary.value_basis_used)
        components["shared_basis_amortized"] += shared
        components["private_value_basis"] += private
        components["master_cache"] += primary_total - shared - private
        merged_bytes += primary_total
        for member in members:
            compressor = member[layer]
            breakdown = {}
            stored = merge_member(primary, compressor, 0.15, breakdown=breakdown,
                                  basis_transition=True)
            merged_bytes += stored
            component_keys = ("deltaC_factors", "tail_bytes", "residual_delta", "residual_index",
                              "value_latent", "private_value_basis")
            assert raw_member_bytes(compressor) == sum(breakdown[key] for key in component_keys), (
                raw_member_bytes(compressor), {key: breakdown[key] for key in component_keys})
            assert raw_member_bytes(compressor) == stored
            for key in ("deltaC_factors", "tail_bytes", "residual_delta", "residual_index",
                        "value_latent", "private_value_basis"):
                target = "deltaC_factors" if key == "tail_bytes" else key
                components[target] += breakdown[key]
        layer_members = [member[layer] for member in members]
        raw_total += (raw_payload_bytes(primary, layer_members) if layer_members else primary_total)
        container_bytes, master_decoded, decoded_by_layer[layer] = serialize_roundtrip(
            primary, layer_members)
        container_total += container_bytes
        assert torch.equal(master_reconstruction[layer][0], master_decoded[0])
        assert torch.equal(master_reconstruction[layer][1], master_decoded[1])
    assert merged_bytes == sum(components.values())
    assert raw_total == merged_bytes, (raw_total, merged_bytes, components)
    key_errors = []
    value_errors = []
    for member_index, (member, baseline) in enumerate(zip(members, independent_reconstruction)):
        for layer in LAYERS:
            key, value = member[layer].reconstruct()
            restored_key, restored_value = decoded_by_layer[layer][member_index]
            assert torch.equal(key, restored_key)
            assert torch.equal(value, restored_value)
            key_errors.append(((key - baseline[layer][0]).norm() / baseline[layer][0].norm()).item())
            value_errors.append(((value - baseline[layer][1]).norm() / baseline[layer][1].norm()).item())
    total_tokens = sum(c.n_tokens for c in master.values()) + sum(
        c.n_tokens for member in members for c in member.values())
    total_tokens //= len(LAYERS)
    return {
        "group_id": group_id,
        "members": members_count,
        "tokens": total_tokens,
        "independent_bytes": independent_bytes,
        "merged_bytes": merged_bytes,
        "torch_container_bytes": container_total,
        "saving_fraction": 1 - merged_bytes / independent_bytes,
        "components": components,
        "key_relative_error_mean_vs_independent": statistics.mean(key_errors) if key_errors else 0.0,
        "key_relative_error_max_vs_independent": max(key_errors, default=0.0),
        "value_relative_error_max_vs_independent": max(value_errors, default=0.0),
        "serialization_decode_exact": True,
    }


def bootstrap(values, seed=42, iterations=2000):
    if not values:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        estimates.append(statistics.mean(rng.choice(values) for _ in values))
    estimates.sort()
    return [estimates[int(0.025 * iterations)], estimates[int(0.975 * iterations)]]


def build():
    torch.manual_seed(20261219)
    settings = [(1, 64), (2, 128), (2, 512), (4, 256), (4, 1024), (1, 256)]
    groups = [run_group(f"synthetic-{index}", count, tokens)
              for index, (count, tokens) in enumerate(settings)]
    merged = [group["saving_fraction"] for group in groups if group["members"] > 1]
    return {
        "status": "accounting_examples_pass",
        "scope": "Deterministic synthetic tensors; format, logical-byte and reconstruction checks only; no natural-traffic or task-quality claim",
        "layers_per_request": len(LAYERS),
        "kv_heads": HEADS,
        "head_dim": HEAD_DIM,
        "rK": RANK,
        "rV": RANK,
        "groups": groups,
        "merged_group_saving_fraction_mean": statistics.mean(merged),
        "merged_group_saving_fraction_descriptive_bootstrap95": bootstrap(merged),
        "reference_4b_private_value_basis": {
            "bytes_per_merged_member": 8 * 4 * 256 * 128 * 2,
            "KiB_per_token_at_4096": 8 * 4 * 256 * 128 * 2 / 4096 / 1024,
            "KiB_per_token_at_8192": 8 * 4 * 256 * 128 * 2 / 8192 / 1024,
            "note": "Arithmetic reference only; it is not subtracted from historical workload results",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = build()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    for group in result["groups"]:
        print(f"{group['group_id']}: m={group['members']}, independent={group['independent_bytes']} B, "
              f"merged={group['merged_bytes']} B, saving={group['saving_fraction']:.6f}, "
              f"max_key_error={group['key_relative_error_max_vs_independent']:.6f}, decode=PASS")
    print("accounting examples: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
