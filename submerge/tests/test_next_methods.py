import copy
import math

import pytest
import torch

from submerge.compress.svd_compressor import SVDCompressor
from submerge.merge.next_methods import (allocate_layer_rates, choose_medoid, evaluate_pair,
    joint_basis, load_snapshot, medoid_costs, reference_key, token_alignment, alignment_summary,
    build_gated_plan)


def make_state(seed, tokens=9):
    torch.manual_seed(seed)
    state = SVDCompressor(3, 2, 8, 3, 4)
    key = torch.randn(2, tokens, 8).bfloat16()
    value = torch.randn(2, tokens, 8).bfloat16()
    state.compress_prefill(key, value)
    state._reference_k = key.clone()
    return state


def test_load_snapshot_restores_state_and_original_key(tmp_path):
    expected = make_state(3)
    path = tmp_path / "snapshot.pt"
    torch.save({"layer_idx": 3, "n_tokens": expected.n_tokens,
        "key_basis": expected.key_basis, "value_basis": expected.value_basis_used,
        "latent_k": expected.Z_K, "latent_v": expected.Z_V,
        "reference_k": expected._reference_k.permute(1, 0, 2),
        "reference_v": torch.randn(expected.n_tokens, 2, 8).bfloat16()}, path)
    actual = load_snapshot(path)
    assert actual.layer_idx == 3
    assert actual.Z_K.shape == (2, 9, 3)
    assert actual.Z_V.shape == (2, 9, 4)
    assert torch.equal(reference_key(actual), expected._reference_k.float())
    assert torch.equal(actual.reconstruct()[0], expected.reconstruct()[0])


def test_joint_basis_is_orthonormal_and_deterministic():
    keys = [reference_key(make_state(4)), reference_key(make_state(5, 7))]
    basis = joint_basis(keys, 3)
    assert basis.shape == (2, 8, 3)
    identity = torch.eye(3).expand(2, 3, 3)
    assert torch.allclose(torch.bmm(basis.transpose(1, 2), basis), identity, atol=1e-5)
    assert torch.equal(basis, joint_basis(keys, 3))


def test_medoid_uses_coordinate_alignment_and_has_deterministic_ties():
    coefficients = [torch.randn(2, 6, 3), torch.randn(2, 6, 3)]
    basis = torch.eye(8)[:, :3].expand(2, 8, 3)
    assert choose_medoid(coefficients, [basis, basis]) == 0
    assert medoid_costs(coefficients, [basis, basis]) == \
        medoid_costs(coefficients, [basis, basis])
    assert choose_medoid([coefficients[0]]) == 0


def test_all_variants_have_finite_errors_complete_accounting_and_determinism():
    original = [make_state(10), make_state(11, 8)]
    for variant in ("current", "medoid", "longest", "joint", "joint_medoid"):
        first = evaluate_pair(copy.deepcopy(original), variant=variant, eta=0.25)
        second = evaluate_pair(copy.deepcopy(original), variant=variant, eta=0.25)
        assert first == second
        assert first["variant"] == variant
        assert first["master_index"] in (0, 1)
        assert first["member_index"] == 1 - first["master_index"]
        for field in ("relative_key_error", "relative_to_independent_error",
                      "independent_reference_error", "logical_saving_fraction"):
            assert math.isfinite(first[field])
        assert first["independent_bytes"] > 0
        assert first["merged_bytes"] > 0
        assert first["residual_rows"] >= 1
        assert first["delta_rank"] >= 1
        assert len(first["medoid_costs"]) == 2
        assert original[0].merged_correction is None
        assert original[1].merged_correction is None


def test_rate_allocation_respects_budget_and_uses_marginal_error_gain():
    records = []
    for layer, gains in ((3, [10.0, 4.0, 1.0]), (7, [10.0, 9.0, 0.0])):
        for index, eta in enumerate((0.05, 0.15, 0.30)):
            records.append({"layer_idx": layer, "eta": eta,
                "squared_key_error": gains[index], "reference_squared_norm": 100.0,
                "merged_bytes": 100 + 50 * index})
    result = allocate_layer_rates(records, budget_bytes=300)
    assert result["within_budget"]
    assert result["merged_bytes"] == 300
    assert result["layer_eta"] == {"3": 0.30, "7": 0.05}
    assert result["squared_key_error"] == 11.0
    assert allocate_layer_rates(records, budget_bytes=300) == result


def test_longest_control_uses_longer_request_as_master():
    states = [make_state(20, 8), make_state(21, 9)]
    result = evaluate_pair(states, variant="longest")
    assert result["master_index"] == 1
    assert result["member_index"] == 0


def test_rate_allocation_falls_back_when_greedy_plan_is_worse_than_fixed():
    records = []
    examples = ((3, [6.93, 4.83, 1.96], [94, 100, 113]),
                (7, [13.77, 9.47, 4.91], [119, 147, 177]),
                (11, [19.90, 1.70, 1.35], [82, 114, 124]))
    for layer, errors, byte_counts in examples:
        for eta, error, byte_count in zip((0.05, 0.15, 0.30), errors, byte_counts):
            records.append({"layer_idx": layer, "eta": eta, "squared_key_error": error,
                "reference_squared_norm": 100.0, "merged_bytes": byte_count})
    result = allocate_layer_rates(records, budget_bytes=371)
    assert result["selection_path"] == "fixed_eta_noninferiority_fallback"
    assert result["layer_eta"] == {"3": 0.15, "7": 0.15, "11": 0.15}
    assert result["squared_key_error"] == 16.0
    assert result["within_budget"]


def test_exact_token_alignment_handles_shifted_shared_document():
    master = [99, 1, 2, 3, 4, 88]
    member = [98, 97, 1, 2, 3, 4, 77]
    assert token_alignment(master, member) == [-1, -1, 1, 2, 3, 4, -1]
    states = [make_state(30, 6), make_state(31, 7)]
    result = evaluate_pair(states, variant="aligned", token_ids=(master, member))
    assert result["aligned_positions"] == 4
    assert result["unmatched_positions"] == 3
    assert result["residual_rows"] >= 3
    assert math.isfinite(result["relative_key_error"])


def test_aligned_packed_roundtrip_and_shorter_member_control():
    from types import SimpleNamespace
    from submerge.eval.pd_cohort_state import PackedCohortLayer, pack_cohort_layer
    from submerge.merge.merger import merge_member
    master = make_state(40, 6)
    member = make_state(41, 7)
    mapping = token_alignment([99, 1, 2, 3, 4, 88], [98, 97, 1, 2, 3, 4, 77])
    byte_count = merge_member(master, member, 0.25, master_row_indices=mapping)
    master_state = SimpleNamespace(compressor=master, identity=identity_for_alignment("master", 6))
    member_state = SimpleNamespace(compressor=member, identity=identity_for_alignment("member", 7),
        role="cohort_member", basis_version=1, accounting_bytes=byte_count,
        merge_report={"bytes_breakdown": {"deltaC_factors": 0, "residual_delta": 0,
            "residual_index": 0, "value_latent": 0, "private_value_basis": 0,
            "shared_basis_amortized": 0, "master_cache": 0}, "merge_policy": "test",
            "plan_sha256": None})
    expected = member.reconstruct()
    packed = PackedCohortLayer.from_bytes(pack_cohort_layer(master_state, member_state, layer_idx=3))
    actual = packed.reconstruct_member()
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert packed.metadata["alignment"] == "exact_token_sequence_match_v1"
    assert packed.tensors["master_row_indices"].numel() == 7


def identity_for_alignment(request_id, tokens):
    from types import SimpleNamespace
    registration = SimpleNamespace(envelope=SimpleNamespace(request_id=request_id,
        prompt_token_ids=tuple(range(tokens))), cohort_id="cohort-a", merge_policy="test",
        plan_sha256=None)
    return SimpleNamespace(registration=registration)


def test_alignment_repeated_blocks_tie_break_and_hash():
    mapping = token_alignment([1, 2], [1, 2, 1, 2])
    assert mapping == [0, 1, -1, -1]
    summary = alignment_summary(mapping)
    assert summary["matched_positions"] == 2
    assert summary["unmatched_positions"] == 2
    assert len(summary["mapping_sha256"]) == 64
    assert alignment_summary(mapping) == summary
    assert token_alignment([1, 2, 8, 1, 2], [1, 2, 7, 1, 2]) == [0, 1, -1, 3, 4]
    assert token_alignment([7], [8]) == [-1]


def test_alignment_rejects_nonidentical_matched_rows(monkeypatch):
    import difflib
    import submerge.merge.next_methods as module
    monkeypatch.setattr(module.SequenceMatcher, "get_matching_blocks",
        lambda self: [difflib.Match(0, 0, 1)])
    with pytest.raises(AssertionError, match="identical"):
        module.token_alignment([7], [8])


def test_gated_plan_uses_only_admitted_layers_and_member_fallback():
    states = {3: [make_state(50, 9), make_state(51, 10)],
              7: [make_state(52, 9), make_state(53, 10)]}
    for state in states[7]:
        state.layer_idx = 7
    ids = [list(range(9)), [99] + list(range(1, 9)) + [100]]
    result = build_gated_plan(states, (ids[0], ids[1]), eta_grid=[0.05, 0.15], tau=0.0)
    assert result["admitted_layers"] == [3, 7]
    assert result["admitted_allocated_bytes"] <= result["admitted_budget_bytes"]
    assert set(result["layer_eta"]) == {"3", "7"}
    assert len(result["records"]) == 2
    assert result["mapping_summary"]["matched_positions"] == 8
    with pytest.raises(ValueError, match="no admitted"):
        build_gated_plan(states, (ids[0], ids[1]), eta_grid=[0.05, 0.15], tau=1.1)
