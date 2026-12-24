import random
import statistics
from pathlib import Path

import numpy as np

from reproduce_submerge_next_holdout import verify_holdout_evidence
from scripts.rev7_submerge_next_holdout_pd_analyze import INTERVAL_METHOD, interval


def test_six_topic_holdout_reproduces_raw_quality_budget_and_intervals():
    root = Path(__file__).resolve().parents[2] / "evidence" / "submerge_next_holdout"
    result = verify_holdout_evidence(root)
    assert result["status"] == "submerge_next_holdout_reproduction_pass"
    assert result["n_pairs"] == 6
    assert result["n_requests"] == 12
    assert not result["all_pairs_native_quality_pass"]
    assert result["all_allocated_protocol_eta_match_plan"]
    assert result["interval_method"] == INTERVAL_METHOD
    components = result["online_member_components"]["aggregate_by_arm"]
    assert components["aligned_fixed"]["admitted_member_bytes"] == 32705384
    assert components["aligned_fixed"]["fallback_member_bytes"] == 178415616
    assert components["aligned_allocated"]["admitted_member_bytes"] == 32445640
    assert components["aligned_allocated"]["fallback_member_bytes"] == 178415616
    assert components["aligned_allocated"]["total_member_bytes"] == 210861256
    assert result["online_member_components"]["n_pairs_online_allocated_within_offline_budget"] == 1


def test_interval_uses_disclosed_linear_percentile_bootstrap():
    values = [0.0, 0.1, 0.2, 0.4, 0.8, 1.0]
    rng = random.Random(20261224)
    means = [statistics.fmean(values[rng.randrange(len(values))]
                              for _ in range(len(values))) for _ in range(10000)]
    expected = [float(value) for value in np.percentile(means, [2.5, 97.5], method="linear")]
    assert interval(values) == expected
    assert INTERVAL_METHOD["quantile_interpolation"] == "linear"
    assert INTERVAL_METHOD["resampling_unit"] == "prompt_pair_cluster"
