"""rev7 RC-PSM 单元测试。"""
import math

import pytest
import torch

from submerge.compress.svd_compressor import SVDCompressor
from submerge.merge.merger import CompressedReq
from submerge.merge.rc_psm import (RCPSMConfig, calibrate_dual_thresholds,
                                   certify_member, certify_member_from_moments, merge_member_partial,
                                   normalized_spectral_gap, plan_positive_gain_layers,
                                   projection_residual, projection_residual_from_moment)

LAYERS = [3, 7]


@pytest.fixture(autouse=True)
def _preserve_global_torch_rng():
    with torch.random.fork_rng():
        yield


def _request(req_id, keys, rank=8, value_rank=8):
    comps = {}
    for layer, K in keys.items():
        H, T, d = K.shape
        comp = SVDCompressor(layer, H, d, rK=rank, rV=value_rank)
        comp.compress_prefill(K.bfloat16(), torch.randn(H, T, d).bfloat16())
        comps[layer] = comp
    return CompressedReq(req_id, req_id, comps)


def _low_rank_key(Q, T, seed, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    H, d, r = Q.shape
    Z = torch.randn(H, T, r, generator=g)
    K = Z @ Q.transpose(1, 2)
    if noise:
        K = K + noise * torch.randn(H, T, d, generator=g)
    return K


def test_projection_residual_matches_direct_computation():
    torch.manual_seed(1)
    K = torch.randn(2, 100, 32)
    Q = torch.linalg.qr(torch.randn(2, 32, 32)).Q[..., :8]
    rho, per_head, ortho = projection_residual(K, Q)
    direct = K - (K @ Q) @ Q.transpose(1, 2)
    expected = direct.norm() / K.norm()
    assert rho == pytest.approx(expected.item(), rel=1e-5, abs=1e-6)
    for h in range(2):
        assert per_head[h] == pytest.approx(
            (direct[h].norm() / K[h].norm()).item(), rel=1e-5, abs=1e-6)
    assert ortho < 1e-6


def test_projection_residual_from_cached_moment_matches_key_path():
    torch.manual_seed(101)
    K = torch.randn(2, 100, 32)
    Q = torch.linalg.qr(torch.randn(2, 32, 32)).Q[..., :8]
    moment = K.transpose(1, 2) @ K
    direct = projection_residual(K, Q)
    cached = projection_residual_from_moment(moment, Q)
    assert cached[0] == pytest.approx(direct[0], rel=1e-5, abs=1e-6)
    assert cached[1] == pytest.approx(direct[1], rel=1e-5, abs=1e-6)
    assert cached[2] == pytest.approx(direct[2])


def test_projection_residual_supports_unequal_lengths_and_rejects_nonorthogonal_basis():
    torch.manual_seed(2)
    Q = torch.linalg.qr(torch.randn(32, 32)).Q[:, :8]
    K = torch.randn(17, 32)
    rho, _, _ = projection_residual(K, Q)
    direct = K - K @ Q @ Q.T
    assert rho == pytest.approx((direct.norm() / K.norm()).item(), rel=1e-5)
    with pytest.raises(ValueError, match="orthonormal"):
        projection_residual(K, Q * 2.0)


def test_normalized_spectral_gap_and_boundary():
    values = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    gaps = normalized_spectral_gap(values, 2)
    assert gaps[0] == pytest.approx(5.0 / 9.0)
    assert normalized_spectral_gap(values, 4)[0] is None
    assert normalized_spectral_gap(values, 0)[0] is None


def test_certify_member_builds_layer_mask_from_original_keys():
    torch.manual_seed(3)
    H, d, r = 2, 32, 8
    Q = torch.linalg.qr(torch.randn(H, d, d)).Q[..., :r]
    Q_other = torch.linalg.qr(torch.randn(H, d, d)).Q[..., :r]
    master_keys = {3: _low_rank_key(Q, 180, 10), 7: _low_rank_key(Q, 160, 11)}
    member_keys = {3: _low_rank_key(Q, 190, 12, 0.001),
                   7: _low_rank_key(Q_other, 170, 13)}
    master = _request("master", master_keys, r)
    member = _request("member", member_keys, r)
    config = RCPSMConfig(tau_s=0.9, tau_rho=0.05)
    mask, evidence = certify_member(member, master, member_keys, config, LAYERS)
    assert mask == {3: True, 7: False}
    assert evidence[3].similarity > 0.99
    assert evidence[3].projection_residual < 0.03
    assert evidence[7].similarity < 0.9
    assert evidence[7].projection_residual > 0.5
    assert len(evidence[3].per_head_spectral_gap) == H
    moments = {layer: K.transpose(1, 2) @ K for layer, K in member_keys.items()}
    moment_mask, moment_evidence = certify_member_from_moments(
        member, master, moments, config, LAYERS)
    assert moment_mask == mask
    for layer in LAYERS:
        assert moment_evidence[layer].projection_residual == pytest.approx(
            evidence[layer].projection_residual, rel=1e-4, abs=1e-5)


def test_partial_merge_preserves_independent_layers():
    torch.manual_seed(4)
    H, d, r = 2, 32, 8
    Q = torch.linalg.qr(torch.randn(H, d, d)).Q[..., :r]
    Q_other = torch.linalg.qr(torch.randn(H, d, d)).Q[..., :r]
    master_keys = {3: _low_rank_key(Q, 300, 20), 7: _low_rank_key(Q, 280, 21)}
    member_keys = {3: master_keys[3] + 0.001 * torch.randn_like(master_keys[3]),
                   7: _low_rank_key(Q_other, 290, 23)}
    master = _request("master", master_keys, r)
    member = _request("member", member_keys, r)
    independent = {layer: member.compressors[layer].reconstruct()[0].clone()
                   for layer in LAYERS}
    config = RCPSMConfig(tau_s=0.9, tau_rho=0.05)
    mask, _ = certify_member(member, master, member_keys, config, LAYERS)
    result = merge_member_partial(master, member, LAYERS, mask, eta=0.25)
    assert result["merged_layers"] == [3]
    assert result["per_layer"][3]["role"] == "merged"
    assert result["per_layer"][7]["role"] == "independent"
    assert torch.equal(member.compressors[7].reconstruct()[0], independent[7])
    merged_error = ((member.compressors[3].reconstruct()[0].float()
                     - independent[3].float()).norm() / independent[3].float().norm()).item()
    assert merged_error < 0.1


def test_partial_merge_requires_complete_mask():
    torch.manual_seed(5)
    Q = torch.linalg.qr(torch.randn(1, 16, 16)).Q[..., :4]
    keys = {3: _low_rank_key(Q, 80, 30)}
    req = _request("r", keys, 4, 4)
    with pytest.raises(ValueError, match="cover"):
        merge_member_partial(req, req, [3], {}, eta=0.15)


def test_positive_gain_planner_never_overrides_safety():
    mask = {3: True, 7: True, 11: False}
    independent = {3: 1000, 7: 1000, 11: 1000}
    merged = {3: 600, 7: 900, 11: 100}
    costs = {3: 1.0, 7: 1.0, 11: 1.0}
    planned = plan_positive_gain_layers(mask, independent, merged, costs, 200.0)
    assert planned == {3: True, 7: False, 11: False}
    with pytest.raises(ValueError, match="same layers"):
        plan_positive_gain_layers(mask, {3: 1}, merged, costs)


def test_dual_threshold_calibration_uses_fmr_and_quality_constraints():
    samples = [
        {"similarity": 0.99, "projection_residual": 0.01, "safe": True,
         "quality_loss": 0.0, "byte_gain": 10.0},
        {"similarity": 0.98, "projection_residual": 0.02, "safe": True,
         "quality_loss": 0.01, "byte_gain": 8.0},
        {"similarity": 0.995, "projection_residual": 0.30, "safe": False,
         "quality_loss": 0.5, "byte_gain": 100.0},
        {"similarity": 0.10, "projection_residual": 0.80, "safe": False,
         "quality_loss": 0.2, "byte_gain": 1.0},
    ]
    result = calibrate_dual_thresholds(samples, max_fmr=0.0,
                                       max_mean_quality_loss=0.02)
    assert result["feasible"]
    assert result["n_accepted"] == 2
    assert result["safe_recall"] == 1.0
    assert result["fmr"] == 0.0
    config = RCPSMConfig(result["tau_s"], result["tau_rho"])
    assert config.tau_s <= 0.98 and 0.02 <= config.tau_rho < 0.30


def test_dual_threshold_calibration_can_fail_closed():
    samples = [
        {"similarity": 0.9, "projection_residual": 0.1, "safe": True},
        {"similarity": 0.9, "projection_residual": 0.1, "safe": False},
    ]
    result = calibrate_dual_thresholds(samples, max_fmr=0.0)
    assert result["n_accepted"] == 0
    assert result["safe_recall"] == 0.0
    config = RCPSMConfig(result["tau_s"], result["tau_rho"])
    accepted = [s for s in samples if s["similarity"] >= config.tau_s
                and s["projection_residual"] <= config.tau_rho]
    assert accepted == []


def test_config_rejects_uncalibrated_or_nonfinite_thresholds():
    with pytest.raises(ValueError):
        RCPSMConfig(tau_s=0.9, tau_rho=math.nan)
    with pytest.raises(ValueError):
        RCPSMConfig(tau_s=-0.1, tau_rho=0.1)
