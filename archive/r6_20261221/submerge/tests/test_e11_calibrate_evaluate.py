"""rev7 E11 校准/评估驱动测试。"""
from scripts.rev7_e11_calibrate_evaluate import accept, calibrate, evaluate


def _records():
    records = []
    for i in range(4):
        records.append({"pair_id": f"s{i}", "pair_type": "H1", "safe": True,
                        "source_group_ids": [f"s{i}"], "policy_reject": False,
                        "similarity": 0.99 - i * 0.001, "projection_residual": 0.01,
                        "aligned_key_cosine": 0.95, "embedding_prompt": 0.95,
                        "embedding_question": 0.96, "common_prefix_fraction": 0.9,
                        "merge_induced_loss": 0.0, "total_loss_vs_fullkv": 0.01})
        records.append({"pair_id": f"u{i}", "pair_type": "H4", "safe": False,
                        "source_group_ids": [f"u{i}"], "policy_reject": False,
                        "similarity": 0.1 + i * 0.001, "projection_residual": 0.8,
                        "aligned_key_cosine": 0.1, "embedding_prompt": 0.1,
                        "embedding_question": 0.1, "common_prefix_fraction": 0.0,
                        "merge_induced_loss": 0.5, "total_loss_vs_fullkv": 0.5})
    return records


def test_calibrate_and_evaluate_all_criteria():
    records = _records()
    configs = calibrate(records, max_fmr=0.0)
    decisions, metrics = evaluate(records, configs)
    assert len(decisions) == len(records)
    assert len(metrics) == len(configs)
    for method in ("principal_angle", "residual_only", "rev6_two_stage", "rc_psm", "oracle"):
        assert all(row["safe"] == row[method] for row in decisions), method
    oracle = next(m for m in metrics if m["method"] == "oracle")
    assert oracle["fmr"] == 0.0 and oracle["safe_recall"] == 1.0


def test_policy_rejection_overrides_every_deployable_criterion():
    rec = _records()[0]
    rec["policy_reject"] = True
    configs = calibrate(_records(), max_fmr=0.0)
    for method, config in configs.items():
        if method != "oracle":
            assert accept(method, rec, config) is False
    assert accept("oracle", rec, configs["oracle"]) is False
