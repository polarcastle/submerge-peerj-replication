"""T11 群组调度与并发 harness 单元测试（增补手册 §3-T11 要点 5）。

CPU/小尺寸合成数据，不依赖 4B 模型：prefill_fn / embed_fn 注入合成路径，
压缩/合并/记账走真实 SVDCompressor + CompressedKVLayer + merge_member 代码。
CohortRequest 按手册 §3-T10 schema 以本地 dataclass 合成（不 import
submerge.workloads.cohort——T10 并行开发中，本测试只依赖其接口 schema）。
"""
import json
import time
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from submerge.compress.svd_compressor import SVDCompressor
from submerge.cache.submerge_cache import CompressedKVLayer
from submerge.eval.cohort_harness import (CohortHarness, FullKVCohortHarness, admit_by_budget,
                                          full_cache_num_bytes, private_value_basis_num_bytes,
                                          spectral_energy_per_token, _json_safe)
from transformers.cache_utils import DynamicCache

torch.manual_seed(42)
LAYERS = [3, 7]
H, D, R, T = 2, 64, 16, 600
CFG = {"tau": 0.997, "tau_e": 0.8, "eta": 0.15, "eps": 0.9, "eps_c": 0.9}


# ---------------------------------------------------------------- 合成负载 ----

@dataclass
class _Req:
    """手册 §3-T10 CohortRequest schema 的合成最小子集。"""
    request_id: str
    cohort_id: str
    doc_id: str
    member_idx: int
    role: str = "cohort"
    prompt_text: str = ""
    question_text: str = ""
    gold_answers: list = field(default_factory=list)
    task: str = "synthetic"
    arrival_ts: float = 0.0
    group_size_tags: list = field(default_factory=list)
    gen_meta: dict = field(default_factory=dict)


class _FakeCache:
    """最小 cache 替身：真实 CompressedKVLayer + SVDCompressor，无 GDN 层。"""

    def __init__(self, comps: dict[int, SVDCompressor]):
        self.layers = {l: CompressedKVLayer(c) for l, c in comps.items()}
        for lay in self.layers.values():
            lay.is_initialized = True
        self.full_attn_layers = sorted(comps)

    def num_bytes(self) -> int:
        return sum(self.layers[l].num_bytes() for l in self.full_attn_layers)

    def get_seq_length(self) -> int:
        return self.layers[self.full_attn_layers[0]].get_seq_length()

    def kv_equiv_bytes_per_token(self) -> float:
        return self.num_bytes() / max(self.get_seq_length(), 1)


def _fake_embed(text: str):
    """按 doc key（文本以 'doc_key|...' 编码）给确定单位向量：同文档 cosine=1。"""
    key = text.split("|")[0]
    g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    v = torch.randn(128, generator=g).double()
    return (v / v.norm()).numpy()


def _gen_kv(seed: int, n_tokens: int = T, base=None, noise: float = 0.0):
    """生成 {layer: (K, V)}；base 给定则在其上加小扰动（同文档复制+小扰动）。"""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for l in LAYERS:
        if base is None:
            Q = torch.linalg.qr(torch.randn(D, D, generator=g))[0][:, :R]
            K = torch.randn(H, n_tokens, R, generator=g) @ Q.T
        else:
            K = base[l] + noise * torch.randn(H, n_tokens, D, generator=g)
        V = torch.randn(H, n_tokens, D, generator=g)
        out[l] = (K.bfloat16(), V.bfloat16())
    return out


def _make_cohort(cohort_id: str, doc_id: str, m: int, kv_data: dict,
                 base_seed: int = 1000, noise: float = 0.005,
                 fine_reject_idx: int | None = None,
                 coarse_reject_idx: int | None = None) -> list[_Req]:
    """合成群组：默认成员 = 同文档复制+小扰动（强制命中）；
    fine_reject_idx 成员换独立子空间（粗筛过、精判拒）；
    coarse_reject_idx 成员换 doc_id（粗筛拒）。"""
    base_kv = _gen_kv(base_seed)
    base = {l: K.float() for l, (K, V) in base_kv.items()}  # {layer: K} 供扰动复用
    reqs = []
    for i in range(m):
        rid = f"{cohort_id}_m{i:02d}"
        if fine_reject_idx is not None and i == fine_reject_idx:
            kv = _gen_kv(base_seed + 777)
            q_doc = doc_id  # 嵌入仍同文档 → 粗筛过
        elif coarse_reject_idx is not None and i == coarse_reject_idx:
            kv = _gen_kv(base_seed + 888)
            q_doc = f"{doc_id}_other"  # 嵌入正交 → 粗筛拒
        else:
            kv = _gen_kv(base_seed + i, base=base, noise=noise)
            q_doc = doc_id
        if i == 0:
            # 成员 0 的 K 放大 1.5×（谱能量 ×2.25，不改子空间），保证组合成测试中
            # 组锚确定落在成员 0（谱能量选择路径由 test_spectral_energy_* 专门覆盖）
            kv = {l: ((K.float() * 1.5).bfloat16(), V) for l, (K, V) in kv.items()}
        kv_data[rid] = kv
        # 粗筛口径 = 完整 prompt_text（request-level embedding，见 harness 注释），
        # doc key 只编码进 prompt_text 供 _fake_embed 解析；question_text 刻意不带
        # doc key——若 harness 退回 question-only 嵌入，本测试组将全员粗筛失败
        reqs.append(_Req(request_id=rid, cohort_id=cohort_id, doc_id=doc_id,
                         member_idx=i, prompt_text=f"{q_doc}|prompt {rid}",
                         question_text=f"q{i}"))
    return reqs


def _make_prefill_fn(kv_data: dict):
    def _prefill(req):
        t0 = time.perf_counter()
        rid = req["request_id"] if isinstance(req, dict) else req.request_id
        comps = {}
        for l in LAYERS:
            K, V = kv_data[rid][l]
            c = SVDCompressor(l, H, D, rK=R, rV=R)
            c.compress_prefill(K, V)
            comps[l] = c
        return _FakeCache(comps), (time.perf_counter() - t0) * 1000, None
    return _prefill


def _make_harness(kv_data: dict, out_jsonl=None, dump_kv=False, dump_dir=None, forced=False,
                  include_prefill_token=False, layer_mask_fn=None):
    return CohortHarness(
        None, None, merger=dict(CFG), merge_config_path=None,
        cache_factory=None, embed_fn=_fake_embed,
        prefill_fn=_make_prefill_fn(kv_data),
        out_jsonl=out_jsonl, dump_kv=dump_kv,
        dump_dir=str(dump_dir) if dump_dir else "unused",
        min_free_gib=0.0 if dump_kv else 120.0, forced=forced,
        include_prefill_token=include_prefill_token, layer_mask_fn=layer_mask_fn)


# ---------------------------------------------------------------- 测试 ----

def test_forced_reference_merge_flag_is_logged(tmp_path):
    kv_data: dict = {}
    cohort = _make_cohort("forced", "docForced", 1, kv_data)
    out = tmp_path / "forced.jsonl"
    h = _make_harness(kv_data, out_jsonl=out, forced=True)
    h.run_group(cohort, 1)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert records and all(r["forced"] is True for r in records)


def test_include_prefill_token_is_opt_in():
    assert _make_harness({}).include_prefill_token is False
    assert _make_harness({}, include_prefill_token=True).include_prefill_token is True


def test_m1_degenerate_equals_independent_compression():
    """m=1 退化检查：组行为与独立压缩逐字节一致。"""
    kv_data: dict = {}
    cohort = _make_cohort("c0", "docA", 1, kv_data)
    h = _make_harness(kv_data)
    g = h.run_group(cohort, 1)
    assert g.master_idx == 0 and len(g.members) == 1
    st = g.members[0]
    assert st.group_role == "master" and not st.merge_hit
    assert st.s_bar is None and st.coarse_recall_pass is None
    # 独立压缩参照：同一数据重新压缩的字节数
    ref = 0
    for l in LAYERS:
        K, V = kv_data[st.request.request_id][l]
        c = SVDCompressor(l, H, D, rK=R, rV=R)
        c.compress_prefill(K, V)
        ref += c.num_bytes()
    assert g.group_total_bytes == ref == st.req_bytes
    # 七分量：共享 Key 基与逐请求 Value 基分别列出
    basis_bytes = sum(c.key_basis.numel() * c.key_basis.element_size()
                      for c in st.req.compressors.values())
    assert st.breakdown["shared_basis_amortized"] == basis_bytes
    private_value_bytes = private_value_basis_num_bytes(st.cache)
    assert st.breakdown["private_value_basis"] == private_value_bytes
    assert st.breakdown["master_cache"] == ref - basis_bytes - private_value_bytes
    assert sum(st.breakdown.values()) == st.req_bytes
    assert g.kv_equiv_bytes_per_token() == ref / T


def test_forced_hit_seven_component_reconciliation():
    """合成群组（同文档复制+小扰动）强制命中；七分量之和=总量（组与成员两级）。"""
    kv_data: dict = {}
    cohort = _make_cohort("c1", "docB", 3, kv_data)
    h = _make_harness(kv_data)
    g = h.run_group(cohort, 3, eta=0.15)
    merged = [st for st in g.members if st.group_role == "merged"]
    assert len(merged) == 2, [st.group_role for st in g.members]
    for st in merged:
        assert st.merge_hit and st.coarse_recall_pass
        assert st.s_bar is not None and st.s_bar >= 0.997, st.s_bar
        assert sum(st.breakdown.values()) == st.req_bytes      # 成员级对账
        # value_latent = 成员各自 Z^V 字节（逐层求和）
        zv = sum(c.Z_V.numel() * 2 for c in st.req.compressors.values())
        assert st.breakdown["value_latent"] == zv
        assert st.deltaC_rank_rc == max(1, round(0.15 * R))
    # 组级对账：七分量之和 = 组总等效字节
    five = g.bytes_breakdown_sum()
    assert sum(five.values()) == g.group_total_bytes
    assert all(v >= 0 for v in five.values())
    assert five["shared_basis_amortized"] > 0 and five["deltaC_factors"] > 0
    assert five["residual_delta"] > 0 and five["value_latent"] > 0


def test_fallback_paths_coarse_and_fine_reject():
    """粗筛拒（跨文档）与精判拒（同文档独立子空间）都回退独立压缩。"""
    kv_data: dict = {}
    cohort = _make_cohort("c2", "docC", 4, kv_data,
                          fine_reject_idx=2, coarse_reject_idx=3)
    h = _make_harness(kv_data)
    g = h.run_group(cohort, 4)
    by_idx = {st.member_idx: st for st in g.members}
    # 精判拒：粗筛过但 s_bar < τ → fallback，bytes = 独立压缩 num_bytes
    st_fine = by_idx[2]
    assert st_fine.coarse_recall_pass is True
    assert st_fine.s_bar is not None and st_fine.s_bar < 0.997
    assert st_fine.group_role == "fallback" and not st_fine.merge_hit
    # 粗筛拒：嵌入正交 → 不做精判
    st_coarse = by_idx[3]
    assert st_coarse.coarse_recall_pass is False and st_coarse.s_bar is None
    assert st_coarse.group_role == "fallback"
    # 回退成员字节 = 其 cache num_bytes（无残差不过计）；分量全额入 master_cache
    for st in (st_fine, st_coarse):
        assert st.req_bytes == st.cache.num_bytes()
        assert st.breakdown["master_cache"] == st.req_bytes - private_value_basis_num_bytes(st.cache)
        assert sum(st.breakdown.values()) == st.req_bytes
    assert sum(g.bytes_breakdown_sum().values()) == g.group_total_bytes


def test_decision_overhead_nonneg_and_wallclock():
    """decision overhead 计时字段非负，且与 wall-clock 对账误差 <20%（含裕量）。"""
    kv_data: dict = {}
    cohort = _make_cohort("c3", "docD", 3, kv_data)
    h = _make_harness(kv_data)
    res = h.measure_decision_overhead(cohort, 3)
    assert res["m"] == 3 and len(res["members"]) == 3
    stage_sum = 0.0
    for row in res["members"]:
        assert row["prefill_ms"] is not None and row["prefill_ms"] >= 0
        assert row["embedding_ms"] is not None and row["embedding_ms"] >= 0
        if row["group_role"] != "master":
            assert row["principal_angle_ms"] is not None
            assert row["principal_angle_ms"] >= 0
            assert row["merge_ms"] is not None and row["merge_ms"] >= 0
            stage_sum += row["principal_angle_ms"] + (row["merge_ms"] or 0.0)
        stage_sum += row["prefill_ms"] + row["embedding_ms"]
    # 随 m 序列：m=3 → 前缀 k=2,3 两条
    assert [r["k"] for r in res["ratio_vs_m"]] == [2, 3]
    for r in res["ratio_vs_m"]:
        assert r["decision_over_prefill"] is not None
        assert r["decision_over_prefill"] >= 0
    wall = res["wall_ms"]
    diff = abs(stage_sum - wall) / max(wall, 1e-9)
    assert diff < 0.2 or abs(stage_sum - wall) < 50.0, \
        f"stage_sum={stage_sum:.2f}ms wall={wall:.2f}ms diff={diff:.2%}"


def test_admit_by_budget_pure():
    assert admit_by_budget([100, 100, 100], 250) == 2
    assert admit_by_budget([100, 100], 200) == 2
    assert admit_by_budget([100, 100], 199) == 1
    assert admit_by_budget([100], 10) == 1       # 首组超预算也准入
    assert admit_by_budget([], 1000) == 0


def test_concurrency_probe_admission_matches_num_bytes(tmp_path):
    """并发探针：预算截断处准入数量与 num_bytes 逻辑口径推算一致。"""
    kv_data: dict = {}
    cohorts = [_make_cohort(f"cc{i}", f"docP{i}", 2, kv_data, base_seed=2000 + i * 10)
               for i in range(3)]
    h = _make_harness(kv_data, out_jsonl=str(tmp_path / "probe.jsonl"))
    # 先单跑一组拿 num_bytes 逻辑口径，再设预算 = 1.5 组 → 恰准入 1 组
    g0 = h.run_group(cohorts[0], 2)
    logical1 = g0.logical_bytes_at_seq_len(T)   # seq_len=T 时即 group_total_bytes
    assert abs(logical1 - g0.group_total_bytes) < 1e-6
    budget_gib = logical1 * 1.5 / 2**30
    res = h.concurrency_probe(cohorts, 2, seq_len=T, kv_budget_gib=budget_gib)
    assert res["admitted_groups"] == 1, res
    assert res["resident_sequences"] == 2
    assert res["decode_skipped"] is True        # model=None 合成路径不解码
    # 预算放宽到 2.5 组 → 准入 2 组 4 序列
    res2 = h.concurrency_probe(cohorts, 2, seq_len=T, kv_budget_gib=logical1 * 2.5 / 2**30)
    assert res2["admitted_groups"] == 2 and res2["resident_sequences"] == 4


def test_kv_dump_layout(tmp_path):
    """dump_kv：落盘 C^(i)/Q_s/残差范数/基准档行索引，形状与 meta 口径正确。"""
    kv_data: dict = {}
    cohort = _make_cohort("cd", "docDump", 2, kv_data)
    h = _make_harness(kv_data, dump_kv=True, dump_dir=tmp_path / "kv")
    g = h.run_group(cohort, 2)
    gdir = tmp_path / "kv" / "cd"
    qs = torch.load(gdir / "qs.pt", weights_only=False)
    assert set(qs) == {str(l) for l in LAYERS}
    assert qs[str(LAYERS[0])].shape == (H, D, R)
    c1 = torch.load(gdir / "master_C.pt", weights_only=False)
    assert c1[str(LAYERS[0])].shape == (H, T, R)
    merged = next(st for st in g.members if st.group_role == "merged")
    ci = torch.load(gdir / f"member_{merged.member_idx:02d}_C.pt", weights_only=False)
    assert ci[str(LAYERS[0])].shape == (H, T, R)
    resid = torch.load(gdir / f"member_{merged.member_idx:02d}_resid.pt",
                       weights_only=False)
    entry = resid[str(LAYERS[0])]
    assert entry["dev"].shape == (H, T)
    assert len(entry["idx"]) >= 1 and max(entry["idx"]) < T
    meta = json.load(open(gdir / "meta.json"))
    assert meta["format"] == "submerge_kv_dump_v1"
    assert meta["m"] == 2 and meta["master_idx"] == g.master_idx
    assert len(meta["members"]) == 2
    roles = {mm["member_idx"]: mm["group_role"] for mm in meta["members"]}
    assert sorted(roles.values()) == ["master", "merged"]


def test_resume_from_log(tmp_path):
    """断点续跑：组全部成员落盘后，重开 harness 直接从日志重建（无重复 append）。"""
    kv_data: dict = {}
    cohort = _make_cohort("cr", "docR", 2, kv_data)
    jsonl = tmp_path / "resume.jsonl"
    h1 = _make_harness(kv_data, out_jsonl=str(jsonl))
    g1 = h1.run_group(cohort, 2)
    n_lines = sum(1 for _ in open(jsonl))
    h2 = _make_harness(kv_data, out_jsonl=str(jsonl))
    g2 = h2.run_group(cohort, 2)
    assert not g2.has_caches()                    # 日志重建路径无缓存
    assert g2.group_total_bytes == g1.group_total_bytes
    assert g2.master_idx == g1.master_idx
    assert sum(1 for _ in open(jsonl)) == n_lines  # 无重复 append
    # 成员级口径一致
    for st2 in g2.members:
        assert sum(st2.breakdown.values()) == st2.req_bytes


def test_spectral_energy_master_selection():
    """组锚 = 组内谱能量（每 token）最大者；放大某成员能量应改选它。"""
    kv_data: dict = {}
    cohort = _make_cohort("ce", "docE", 2, kv_data, noise=0.005)
    # 成员 1 的 K 放大 2 倍 → 谱能量 ×4，应被选为组锚
    rid1 = cohort[1].request_id
    for l in LAYERS:
        K, V = kv_data[rid1][l]
        kv_data[rid1][l] = ((K.float() * 2).bfloat16(), V)
    h = _make_harness(kv_data)
    g = h.run_group(cohort, 2)
    assert g.master_idx == 1
    by_idx = {st.member_idx: st for st in g.members}
    assert by_idx[1].spectral_energy > by_idx[0].spectral_energy
    assert by_idx[0].group_role == "merged"      # 成员 0 并入成员 1 的基


def test_partial_layer_merge_preserves_independent_layers_and_accounts_bytes(tmp_path):
    kv_data: dict = {}
    cohort = _make_cohort("cp", "docPartial", 2, kv_data)
    out = tmp_path / "partial.jsonl"
    h = _make_harness(kv_data, out_jsonl=out,
                      layer_mask_fn=lambda member, master: {3: True, 7: False})
    g = h.run_group(cohort, 2)
    member = next(st for st in g.members if st.member_idx == 1)
    assert member.group_role == "merged" and member.merge_hit
    assert member.layer_mask == {3: True, 7: False}
    assert member.layer_bytes[3]["role"] == "merged"
    assert member.layer_bytes[7]["role"] == "independent"
    assert sum(x["stored_bytes"] for x in member.layer_bytes.values()) == member.req_bytes
    assert member.breakdown["master_cache"] == member.layer_bytes[7]["master_cache"]
    assert member.breakdown["private_value_basis"] == private_value_basis_num_bytes(member.cache)
    assert sum(member.breakdown.values()) == member.req_bytes

    K, V = kv_data[member.request.request_id][7]
    reference = SVDCompressor(7, H, D, rK=R, rV=R)
    reference.compress_prefill(K, V)
    actual = member.req.compressors[7]
    assert torch.equal(actual.Z_K, reference.Z_K)
    assert torch.equal(actual.key_basis, reference.key_basis)
    assert torch.equal(actual.reconstruct()[0], reference.reconstruct()[0])

    master = next(st for st in g.members if st.group_role == "master")
    basis = master.req.compressors[3].key_basis
    assert master.breakdown["shared_basis_amortized"] == basis.numel() * basis.element_size()
    assert sum(g.bytes_breakdown_sum().values()) == g.group_total_bytes
    records = [json.loads(line) for line in out.read_text().splitlines()]
    member_rec = next(r for r in records if r["member_idx"] == 1)
    assert member_rec["layer_mask"] == {"3": True, "7": False}
    assert member_rec["layer_bytes"]["7"]["role"] == "independent"
    assert member_rec["decision_overhead"]["layer_mask_fn_ms"] >= 0


def test_partial_layer_all_false_falls_back_and_unshares_master_basis():
    kv_data: dict = {}
    cohort = _make_cohort("cz", "docZero", 2, kv_data)
    h = _make_harness(kv_data, layer_mask_fn=lambda member, master: {3: False, 7: False})
    g = h.run_group(cohort, 2)
    member = next(st for st in g.members if st.member_idx == 1)
    master = next(st for st in g.members if st.group_role == "master")
    assert member.group_role == "fallback" and not member.merge_hit
    assert member.layer_mask == {3: False, 7: False}
    assert member.req_bytes == member.cache.num_bytes()
    assert master.breakdown["shared_basis_amortized"] == 0
    assert master.breakdown["master_cache"] == master.req_bytes - private_value_basis_num_bytes(master.cache)
    assert sum(g.bytes_breakdown_sum().values()) == g.group_total_bytes


def test_partial_layer_mask_never_overrides_request_level_rejection():
    kv_data: dict = {}
    cohort = _make_cohort("cReject", "docReject", 2, kv_data, fine_reject_idx=1)
    calls = []

    def mask(member, master):
        calls.append(member.member_idx)
        return {3: True, 7: True}

    h = _make_harness(kv_data, layer_mask_fn=mask)
    g = h.run_group(cohort, 2)
    member = next(st for st in g.members if st.member_idx == 1)
    assert member.coarse_recall_pass is True and member.s_bar < h.tau
    assert member.group_role == "fallback" and calls == []
    assert sum(g.bytes_breakdown_sum().values()) == g.group_total_bytes


def test_partial_layer_mask_requires_complete_layer_coverage():
    kv_data: dict = {}
    cohort = _make_cohort("cBadMask", "docBadMask", 2, kv_data)
    h = _make_harness(kv_data, layer_mask_fn=lambda member, master: {3: True})
    with pytest.raises(ValueError, match="cover every full-attention layer"):
        h.run_group(cohort, 2)


def test_frozen_master_request_id_overrides_energy_selection():
    kv_data: dict = {}
    cohort = _make_cohort("cFrozenMaster", "docFrozenMaster", 2, kv_data)
    h = _make_harness(kv_data)
    g = h.run_group(cohort, 2, master_request_id=cohort[1].request_id)
    assert g.master_idx == 1
    by_idx = {st.member_idx: st for st in g.members}
    assert by_idx[1].group_role == "master"
    assert by_idx[0].group_role == "merged"
    h_bad = _make_harness(kv_data)
    with pytest.raises(ValueError, match="exactly one cohort member"):
        h_bad.run_group(cohort, 2, master_request_id="missing")


def test_concurrency_probe_replays_frozen_master_map(tmp_path):
    kv_data: dict = {}
    cohort = _make_cohort("cProbeMaster", "docProbeMaster", 2, kv_data)
    out = tmp_path / "probe_master.jsonl"
    h = _make_harness(kv_data, out_jsonl=out)
    result = h.concurrency_probe([cohort], 2, seq_len=T, decode_tokens=2,
                                 master_request_ids={"cProbeMaster": cohort[1].request_id})
    assert result["decode_skipped"] is True
    records = [json.loads(line) for line in out.read_text().splitlines()]
    master = next(r for r in records if r["is_master"])
    assert master["sample_id"] == cohort[1].request_id


def _full_cache(length=5):
    cache = DynamicCache()
    generator = torch.Generator().manual_seed(123)
    cache.update(torch.randn(1, 2, length, 3, generator=generator),
                 torch.randn(1, 2, length, 3, generator=generator), 0)
    cache.full_attn_layers = [0]
    cache._submerge_full_kv = True
    return cache


def test_full_cache_num_bytes_counts_native_kv():
    cache = _full_cache()
    expected = 2 * cache.layers[0].keys.numel() * cache.layers[0].keys.element_size()
    assert full_cache_num_bytes(cache) == expected
    cache.layers.append(SimpleNamespace(conv_states={0: torch.zeros(4)},
                                       recurrent_states={0: torch.zeros(2)}))
    assert full_cache_num_bytes(cache) == expected
    assert full_cache_num_bytes(cache, include_gdn=True) == expected + 6 * 4


def test_fullkv_cohort_forces_independent_fallback_with_native_bytes():
    caches = {}

    def prefill(req):
        cache = _full_cache()
        caches[req.request_id] = cache
        return cache, 1.0, None

    h = FullKVCohortHarness(None, None, merge_config_path=None, prefill_fn=prefill)
    cohort = [_Req(request_id=f"full_{i}", cohort_id="full", doc_id="doc", member_idx=i)
              for i in range(2)]
    group = h.run_group(cohort, 2)
    assert group.master_idx == 0
    assert group.merge_hit_rate() == 0.0
    assert all(st.group_role in ("master", "fallback") for st in group.members)
    assert group.group_total_bytes == 2 * full_cache_num_bytes(caches["full_0"])
    assert all(st.req_bytes == full_cache_num_bytes(st.cache) for st in group.members)
    assert all(st.breakdown["master_cache"] == st.req_bytes for st in group.members)


def test_tenant_and_system_scope_mismatches_always_fall_back(tmp_path):
    for index, (field, rejected) in enumerate((("tenant_id", "tenant_b"),
                                               ("system_scope_id", "scope_b"))):
        kv_data: dict = {}
        cohort = _make_cohort(f"cIsolation{index}", "docIsolation", 2, kv_data)
        setattr(cohort[1], field, rejected)
        out = tmp_path / f"isolation_{index}.jsonl"
        h = _make_harness(kv_data, out_jsonl=out)
        group = h.run_group(cohort, 2)
        member = next(st for st in group.members if st.member_idx == 1)
        assert member.policy_reject is True
        assert member.group_role == "fallback" and not member.merge_hit
        assert member.coarse_recall_pass is False and member.s_bar is None
        assert member.req_bytes == member.cache.num_bytes()
        records = [json.loads(line) for line in out.read_text().splitlines()]
        member_rec = next(r for r in records if r["member_idx"] == 1)
        assert member_rec["policy_reject"] is True


def test_json_safe_handles_tensor_and_numpy_values():
    payload = {"similarity": torch.tensor(0.75),
               "layers": [np.float32(0.5), {"value": torch.tensor([1, 2])}]}
    safe = _json_safe(payload)
    json.dumps(safe)
    assert safe["similarity"] == 0.75
    assert safe["layers"][0] == 0.5
    assert safe["layers"][1]["value"] == [1, 2]

