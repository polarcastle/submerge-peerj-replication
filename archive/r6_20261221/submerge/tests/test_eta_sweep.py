"""T12 η 扫描与误判率统计工具单元测试（增补手册 §3-T12）。

CPU/小尺寸合成数据。复用 test_cohort_harness 的合成负载/harness 助手构造真实
kv_dump（走 CohortHarness dump_kv 路径），端到端校验离线重算与在线记账对账。
"""
import json

import pytest
import torch

from submerge.analysis import eta_sweep as es
from submerge.compress.svd_compressor import SVDCompressor
from submerge.merge.merger import merge_member
from submerge.tests.test_cohort_harness import (D, H, LAYERS, R, T,
                                                _make_cohort, _make_harness)

torch.manual_seed(42)


# ---------------------------------------------------------------- 公共构造 ----

def _build_dump(tmp_path, cohort_id="cs", m=4, eta=0.15, **cohort_kw):
    """跑真实 harness（dump_kv）得到一个群组的 kv_dump 与在线 GroupResult。"""
    kv_data: dict = {}
    cohort = _make_cohort(cohort_id, f"doc_{cohort_id}", m, kv_data, **cohort_kw)
    h = _make_harness(kv_data, dump_kv=True, dump_dir=tmp_path / "kv")
    g = h.run_group(cohort, m, eta=eta)
    gmeta = tmp_path / f"groups_{cohort_id}.json"
    json.dump({"cohort_ids": [cohort_id]}, open(gmeta, "w"))
    return g, str(tmp_path / "kv"), str(gmeta)


def _make_pc_mc(seed=0, n_tokens=T):
    """真实 SVDCompressor 构造主/成员压缩机（同文档 + 小扰动）。"""
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(D, D, generator=g))[0][:, :R]
    K1 = (torch.randn(H, n_tokens, R, generator=g) @ Q.T).bfloat16()
    V1 = torch.randn(H, n_tokens, D, generator=g).bfloat16()
    K2 = (K1.float() + 0.01 * torch.randn(H, n_tokens, D, generator=g)).bfloat16()
    V2 = torch.randn(H, n_tokens, D, generator=g).bfloat16()
    pc = SVDCompressor(0, H, D, rK=R, rV=R)
    pc.compress_prefill(K1, V1)
    mc = SVDCompressor(0, H, D, rK=R, rV=R)
    mc.compress_prefill(K2, V2)
    return pc, mc


# ---------------------------------------------------------------- 解析预测 ----

def test_analytic_recompute_matches_manual_table():
    """Eq. (11) 复算函数与增补手册 §5.1(b)/§5.2 预测列逐点一致（防誊抄错误）。"""
    assert es.merge_share_g(8, 0.05) == pytest.approx(0.169, abs=1e-3)
    assert es.merge_share_g(32, 0.15) == pytest.approx(0.177, abs=1e-3)
    # 手册表（预测值，供对比）：m=2/4/8/16/32 → 11.95/10.68/10.04/9.72/9.56
    expected = {2: 11.95, 4: 10.68, 8: 10.04, 16: 9.72, 32: 9.56}
    for m, want in expected.items():
        assert es.analytic_ceff_kib(m, 0.15, beta=1.0) == pytest.approx(want, abs=0.01)
    # §5.2 E8 表抽查：m=8,η=0.05 → 9.51；m=32,η=0.20 → 9.85
    assert es.analytic_ceff_kib(8, 0.05) == pytest.approx(9.51, abs=0.01)
    assert es.analytic_ceff_kib(32, 0.20) == pytest.approx(9.85, abs=0.01)
    # β 回填口径：β=0.96 时高于 β=1（独立请求摊薄）
    assert es.analytic_ceff_kib(8, 0.15, beta=0.96) > es.analytic_ceff_kib(8, 0.15)


# ---------------------------------------------------------------- 离线重算 ----

def test_select_rows_match_merger_online():
    """select_residual_rows 与 merge_member 内部行选逐行一致（同一 FP32 dev）。"""
    pc, mc = _make_pc_mc(seed=1)
    bd: dict = {}
    merge_member(pc, mc, 0.15, breakdown=bd)
    idx = es.select_residual_rows(bd["dev"], 0.15)
    assert idx == bd["residual_row_idx"]
    assert len(idx) == bd["residual_rows"] == max(round(0.15 * T), 4 + 64)
    # 短序列退化：sink+窗口超出 η 预算时 n_res = len(idx_base)
    dev_short = torch.rand(H, 40)
    idx_short = es.select_residual_rows(dev_short, 0.15)
    assert len(idx_short) == 40                       # 4+64 窗覆盖全长
    assert sorted(idx_short) == idx_short


def test_encode_member_offline_matches_merge_member_bytes():
    """η=0.15 处离线 encode_member_offline 与 merge_member 在线记账逐字节一致。"""
    pc, mc = _make_pc_mc(seed=2)
    C_pre = mc.Z_K.clone()          # 合并前成员 Z^K（kv_dump 口径）
    C1 = pc.Z_K.clone()
    bd: dict = {}
    online_bytes = merge_member(pc, mc, 0.15, breakdown=bd)
    off = es.encode_member_offline(C_pre, C1, bd["dev"], 0.15, head_dim=D, rV=R)
    assert off["total_bytes"] == online_bytes
    assert off["deltaC_factors"] == bd["deltaC_factors"] + bd["tail_bytes"]
    assert off["residual_delta"] == bd["residual_delta"]
    assert off["residual_index"] == bd["residual_index"]
    assert off["value_latent"] == bd["value_latent"]
    assert off["private_value_basis"] == bd["private_value_basis"]
    assert off["delta_rank_rc"] == bd["delta_rank_rc"] == max(1, round(0.15 * R))
    assert off["residual_row_idx"] == bd["residual_row_idx"]
    # 落盘 BF16 dev 重选：行数不变（记账只依赖行数；BF16 舍入只可能换行不数）
    off_bf16 = es.encode_member_offline(C_pre, C1, bd["dev"].bfloat16(), 0.15,
                                        head_dim=D, rV=R)
    assert off_bf16["total_bytes"] == online_bytes
    assert off_bf16["residual_rows"] == off["residual_rows"]


def test_resweep_reconciliation_with_harness_dump(tmp_path):
    """端到端对账（手册 §5.2 硬要求）：离线 resweep η=0.15 == 在线 run_group 记账。"""
    g, dump_dir, gmeta = _build_dump(tmp_path, "crec", 4)
    out = es.resweep_eta(dump_dir, gmeta, [4], [0.15], rV=R)
    (row,) = out["detail"]
    assert row["group_total_bytes"] == g.group_total_bytes
    assert row["group_total_tokens"] == g.group_total_tokens
    assert row["ceff_group_kib"] == pytest.approx(
        g.kv_equiv_bytes_per_token() / 1024, abs=1e-9)
    five = g.bytes_breakdown_sum()
    for k in es.BYTE_COMPONENTS:
        assert row[f"comp_{k}_bytes"] == five[k], k
    # 与落盘基准档行索引对账（行数一致）
    merged = [st for st in g.members if st.group_role == "merged"]
    assert row["n_merged"] == len(merged) == 3
    (agg,) = out["aggregate"]
    assert agg["beta_measured_cohort"] == pytest.approx(3 / 4)
    assert abs(agg["ceff_cohort_pooled_kib"]
               - g.kv_equiv_bytes_per_token() / 1024) < 0.05  # §5.2 红线 0.05 KiB
    assert agg["ceff_analytic_beta1_kib"] == pytest.approx(
        es.analytic_ceff_kib(4, 0.15, beta=1.0), abs=1e-12)
    assert "预测" in agg["analytic_source"]          # §6.3 预测值标注规范


def test_resweep_fallback_member_matches_online(tmp_path):
    """含回退成员（粗筛拒）时离线/在线一致，私有 Value 基对称分列。"""
    g, dump_dir, gmeta = _build_dump(tmp_path, "cfb", 4, coarse_reject_idx=3)
    out = es.resweep_eta(dump_dir, gmeta, [4], [0.15], rV=R)
    (row,) = out["detail"]
    assert row["n_fallback"] == 1 and row["n_merged"] == 2
    assert row["group_total_bytes"] == g.group_total_bytes
    five = g.bytes_breakdown_sum()
    for k in es.BYTE_COMPONENTS:
        assert row[f"comp_{k}_bytes"] == five[k], k
    # 回退成员字节 = 逐请求 Value 基口径的独立压缩解析式
    indep = es.independent_compressed_bytes(T, len(LAYERS), H, D, R, R)
    st_fb = next(st for st in g.members if st.group_role == "fallback")
    assert st_fb.req_bytes == indep


def test_eta_sweep_reuses_same_qs_and_c1(tmp_path):
    """同一 Q_s/C^(1) 复用：跨 η 仅 δC/Δ 两分量变化，其余分量逐字节相同。"""
    _g, dump_dir, gmeta = _build_dump(tmp_path, "cvar", 4)
    out = es.resweep_eta(dump_dir, gmeta, [4], [0.05, 0.15, 0.30], rV=R)
    rows = {r["eta"]: r for r in out["detail"]}
    for k in ("comp_shared_basis_amortized_bytes", "comp_master_cache_bytes",
              "comp_value_latent_bytes", "comp_private_value_basis_bytes"):
        assert len({rows[e][k] for e in rows}) == 1, k
    # δC 固定秩 round(η·r)：0.05→1、0.15→2、0.30→5（r=R=16）
    assert rows[0.05]["deltaC_rank_rc"] == 1
    assert rows[0.15]["deltaC_rank_rc"] == 2
    assert rows[0.30]["deltaC_rank_rc"] == 5
    assert (rows[0.30]["comp_deltaC_factors_bytes"]
            > rows[0.05]["comp_deltaC_factors_bytes"])


def test_ceff_measured_and_analytic_monotonicity(tmp_path):
    """实测允许非单调；解析模型在 η 与 m 上保持既定单调方向。"""
    _g, dump_dir, gmeta = _build_dump(tmp_path, "cmono", 4)
    etas = [0.05, 0.10, 0.15, 0.20]
    out = es.resweep_eta(dump_dir, gmeta, [2, 4], etas, rV=R)
    for m in (2, 4):
        seq = [a["ceff_cohort_pooled_kib"] for a in out["aggregate"] if a["m"] == m]
        assert [a["eta"] for a in out["aggregate"] if a["m"] == m] == etas
        assert all(b >= a - 1e-12 for a, b in zip(seq, seq[1:])), seq
    # 实测包含逐成员私有基与校正成本，允许随 m 非单调；解析摊薄仍单调不增
    for e in etas:
        seq = [a["ceff_cohort_pooled_kib"] for a in out["aggregate"] if a["eta"] == e]
        assert all(x > 0 for x in seq)
        analytic = [a["ceff_analytic_beta1_kib"] for a in out["aggregate"] if a["eta"] == e]
        assert analytic[0] >= analytic[1] - 1e-12


def test_nested_truncation_and_full_workload_columns(tmp_path):
    """嵌套截取（m=2 = master + 首成员）与全负载口径列（independent 块）。"""
    g, dump_dir, _ = _build_dump(tmp_path, "cnest", 4)
    toks = {st.member_idx: st.input_len for st in g.members}
    gmeta = tmp_path / "groups_full.json"
    json.dump({"cohort_ids": ["cnest"],
               "independent": {"n_requests": 64, "n_tokens": 6400,
                               "bytes": 6400 * 14000}}, open(gmeta, "w"))
    out = es.resweep_eta(dump_dir, str(gmeta), [2, 4], [0.15], rV=R)
    det = {r["m"]: r for r in out["detail"]}
    assert det[2]["n_merged"] == 1 and det[4]["n_merged"] == 3
    assert det[2]["group_total_tokens"] == toks[0] + toks[1]  # master=成员 0
    agg = {a["m"]: a for a in out["aggregate"]}
    assert agg[2]["ceff_full_kib"] is not None
    assert agg[2]["beta_measured_full"] == pytest.approx(1 / (2 + 64))
    # 全负载 c_eff 介于纯群组与纯独立压缩之间（独立请求更贵）
    assert agg[2]["ceff_full_kib"] > agg[2]["ceff_cohort_pooled_kib"]
    assert agg[2]["ceff_abs_dev_beta_measured_kib"] >= 0.0


# ---------------------------------------------------------------- E9 统计 ----

def test_wilson_ci_known_values():
    """Wilson 95% CI 已知值校验（0/96 上界 = 0.038477，z=1.96 标准 Wilson）。

    注：任务书中 "0/96 上界≈0.0376" 对应的是 Clopper-Pearson 精确区间
    （0.037697），非 Wilson；两者都输出，Wilson 为主口径（手册指定）。
    """
    lo, hi = es.wilson_ci(0, 96)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert hi == pytest.approx(0.038477, abs=1e-6)
    lo_cp, hi_cp = es.clopper_pearson_ci(0, 96)
    assert lo_cp == 0.0 and hi_cp == pytest.approx(0.037697, abs=1e-5)
    lo2, hi2 = es.wilson_ci(96, 96)                   # 对称性
    assert lo2 == pytest.approx(1 - 0.038477, abs=1e-6)
    assert hi2 == pytest.approx(1.0, abs=1e-12)
    lo3, hi3 = es.wilson_ci(48, 96)                   # 中点已知值
    assert (lo3, hi3) == pytest.approx((0.4019, 0.5981), abs=1e-3)


def test_false_merge_stats_confusion_and_reconciliation(tmp_path):
    """混淆矩阵、三率、对账断言（fmr + ftr = 1）与 CSV 落盘。"""
    decs, labs = [], []
    for i in range(96):                                # dissimilar：2 对误判合并
        decs.append({"pair_id": f"d{i}", "s_bar": 0.998 if i < 2 else 0.6,
                     "decision": "merged" if i < 2 else "fallback"})
        labs.append({"pair_id": f"d{i}", "label": "dissimilar"})
    for i in range(60):                                # similar：3 对漏判
        decs.append({"pair_id": f"s{i}", "merge_hit": i >= 3})
        labs.append({"pair_id": f"s{i}", "false_merge_label": "similar"})
    decs.append({"pair_id": "master_x", "group_role": "master"})  # 非判定记录跳过
    dl = tmp_path / "decisions.jsonl"
    lb = tmp_path / "labels.jsonl"
    dl.write_text("\n".join(json.dumps(r) for r in decs))
    lb.write_text("\n".join(json.dumps(r) for r in labs))
    out_csv = tmp_path / "e9_main.csv"
    res = es.false_merge_stats(str(dl), str(lb), str(out_csv))
    assert res["n_pairs"] == 156 and res["n_dissimilar"] == 96
    assert res["false_merge_rate"] == pytest.approx(2 / 96)
    assert res["fallback_trigger_rate"] == pytest.approx(94 / 96)
    assert res["false_merge_rate"] + res["fallback_trigger_rate"] == 1.0  # 对账
    assert res["miss_rate"] == pytest.approx(3 / 60)
    cm = res["confusion_matrix"]
    assert cm == {"similar": {"merged": 57, "fallback": 3},
                  "dissimilar": {"merged": 2, "fallback": 94}}
    assert res["false_merge_s_bars"] == [0.998, 0.998]  # 误判对逐个 s̄ 列出
    m = res["metrics"]["false_merge_rate"]
    assert m["k"] == 2 and m["n"] == 96
    assert m["ci95_wilson"][0] < 2 / 96 < m["ci95_wilson"][1]
    text = out_csv.read_text()
    assert "false_merge_rate" in text and "confusion" in text


def test_false_merge_stats_missing_label_raises(tmp_path):
    dl = tmp_path / "d.jsonl"
    lb = tmp_path / "l.jsonl"
    dl.write_text(json.dumps({"pair_id": "p0", "decision": "merged"}) + "\n")
    lb.write_text(json.dumps({"pair_id": "p0", "label": "similar"}) + "\n"
                  + json.dumps({"pair_id": "pX", "label": "similar"}) + "\n")
    res = es.false_merge_stats(str(dl), str(lb))       # 多余标签忽略
    assert res["n_pairs"] == 1 and res["miss_rate"] == 0.0
    dl.write_text(json.dumps({"pair_id": "p0", "decision": "merged"}) + "\n"
                  + json.dumps({"pair_id": "p9", "decision": "fallback"}) + "\n")
    with pytest.raises(ValueError, match="无 ground truth 标签"):
        es.false_merge_stats(str(dl), str(lb))


# ---------------------------------------------------------------- 误判质量界 ----

class _FakeDecodeHarness:
    """按 (request_id, state) 查表返回解码文本的假 harness。"""

    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def decode_member(self, member, state, **kwargs):
        self.calls.append((member["request_id"], state))
        return self.outputs[(member["request_id"], state)]


def test_mismerge_quality_bound_forced_split():
    """真实误判与强制合成检查分列；token-F1 差的最坏值/均值手算校验。"""
    gold = "alpha beta gamma delta"
    outs = {
        ("a", "merged"): "alpha beta",                 # F1=2/3 → drop=1/3
        ("a", "independent"): gold,
        ("b", "merged"): gold,                         # drop=0
        ("b", "independent"): gold,
        ("c", "merged"): "delta",                      # F1=0.4 → drop=0.6（forced）
        ("c", "independent"): gold,
    }
    harness = _FakeDecodeHarness(outs)
    pairs = [
        {"pair_id": "real1", "forced": False,
         "members": [{"request_id": "a", "gold_answers": [gold]},
                     {"request_id": "b", "gold_answers": [gold]}]},
        {"pair_id": "forced1", "forced": True, "s_bar": 0.5,
         "members": [{"request_id": "c", "gold_answers": [gold]}]},
    ]
    res = es.mismerge_quality_bound(pairs, harness)
    assert res["real"]["n_members"] == 2 and res["forced"]["n_members"] == 1
    assert res["real"]["worst_token_f1_drop"] == pytest.approx(1 / 3)
    assert res["real"]["mean_token_f1_drop"] == pytest.approx(1 / 6)
    assert res["forced"]["worst_token_f1_drop"] == pytest.approx(0.6)
    assert res["forced"]["min_arm_token_f1"] == pytest.approx(0.4)
    # 有真实误判时 worst 取真实臂；仅强制合成时取 forced 臂
    assert res["mismerge_quality_worst"] == pytest.approx(1 / 3)
    res2 = es.mismerge_quality_bound([pairs[1]], _FakeDecodeHarness(outs))
    assert res2["mismerge_quality_worst"] == pytest.approx(0.6)
    assert res2["real"]["worst_token_f1_drop"] is None
    assert len(harness.calls) == 6                     # 每成员两臂各一次


def test_token_f1_edge_cases():
    assert es.token_f1("", "") == 1.0                  # 双空定义
    assert es.token_f1("alpha beta", "alpha beta") == pytest.approx(1.0)
    assert es.token_f1("alpha beta", "gamma delta") == 0.0
    # normalize：大小写/标点/冠词不敏感（LongBench 官方口径）
    assert es.token_f1("The Alpha, beta!", "an alpha beta") == pytest.approx(1.0)


def test_select_rows_pools_heads_and_preserves_mandatory_rows():
    dev = torch.zeros(2, 1000)
    dev[0, 100] = 10.0
    dev[1, 500] = 9.0
    idx = es.select_residual_rows(dev, 0.07)
    mandatory = set(range(4)) | set(range(1000 - 64, 1000))
    assert mandatory <= set(idx)
    assert {100, 500} <= set(idx)
    assert len(idx) == 70
    assert idx == es.select_residual_rows(dev, 0.07)
