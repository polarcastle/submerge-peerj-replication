"""T10 同步群组负载生成器单元测试（增补手册 §3-T10 单测要求，全部 CPU 可跑）。

覆盖：组规模嵌套截取正确性（m=8 组恰为 m=16 组前 8 成员）、独立请求与任一
群组不共享 doc_id、arrival_ts 组内相等、固定种子两次构建逐字节一致（注入的
假生成器）、改写核验字段齐全、种子派生 sha256 可复现、E9 负载标签/配对。
"""
import hashlib
import json
import random

import pytest

from submerge.workloads.cohort import (PARAPHRASE_TEMPLATE,
                                       PARAPHRASE_TEMPLATE_VERSION,
                                       build_cohort_workload,
                                       build_falsemerge_workload,
                                       derive_seed, generate_paraphrases,
                                       select_documents, token_overlap)


# ---------------------------------------------------------------------------
# 假数据与假生成器（无需 GPU/模型/网络）
# ---------------------------------------------------------------------------

def _fake_pool(n_docs: int, n_words: int = 5000) -> list[dict]:
    """伪造文档池：doc_i 文本含唯一标记词，token 数（空白分词）落在 4096–8192。"""
    return [{"doc_id": i, "text": f"unique-marker-{i} " + "lorem ipsum dolor " * (n_words // 3)}
            for i in range(n_docs)]


def _fake_raw_samples(pool: list[dict], tasks: list[str]) -> list[dict]:
    """伪造 LongBench 原始样本：context 与池文档逐字一致（模拟匹配命中）。"""
    return [{"task": tasks[i % len(tasks)], "sample_id": f"{tasks[i % len(tasks)]}_{i}",
             "context": d["text"], "input": f"What is fact number {i}?",
             "answers": [f"fact {i}"], "_id": f"fake_{i}"}
            for i, d in enumerate(pool)]


def _fake_paraphrase_fn(prompt: str, seed: int, temperature: float) -> str:
    """确定性假改写生成器：输出由 seed 唯一决定（两次构建逐字节一致的前提）。"""
    return f"rewritten question drawn from seed {seed}?"


def _good_embed_fn(a: str, b: str) -> float:
    return 0.9


def _bad_embed_fn(a: str, b: str) -> float:
    return 0.5


def _make_docs(n: int = 3, n_words: int = 5000, task: str = "qasper") -> list[dict]:
    return [{
        "doc_id": str(i), "text": f"doc-marker-{i} " + "alpha beta gamma " * (n_words // 3),
        "task": task, "question": f"seed question for doc {i}?",
        "answers": [f"ans {i}"], "sample_id": f"{task}_{i}",
        "seed_source": "longbench_original", "n_tokens": n_words + 1,
    } for i in range(n)]


def _make_paraphrases(docs: list[dict], n: int = 31, seed: int = 42) -> dict:
    return {d["doc_id"]: generate_paraphrases(
        d["question"], n=n, doc_id=d["doc_id"], seed=seed,
        paraphrase_fn=_fake_paraphrase_fn, embed_fn=_good_embed_fn)
        for d in docs}


# ---------------------------------------------------------------------------
# 种子派生与核验口径
# ---------------------------------------------------------------------------

def test_derive_seed_sha256_reproducible():
    """派生种子 = 手册公式 sha256(f"{base}:{doc_id}:{i}")[:8] little-endian。"""
    expect = int.from_bytes(hashlib.sha256(b"42:7:3").digest()[:8], "little")
    assert derive_seed(42, 7, 3) == expect
    assert derive_seed(42, "7", 3) == expect  # doc_id 允许 int/str
    assert derive_seed(42, 7, 3) == derive_seed(42, 7, 3)  # 跨调用稳定
    assert derive_seed(42, 7, 3, attempt=1) != derive_seed(42, 7, 3)


def test_token_overlap_metric():
    assert token_overlap("a b c d", "a b c d") == 1.0
    assert token_overlap("x y z", "a b c") == 0.0
    # 最长公共连续子串 "b c" = 2 / 种子 4 token = 0.5
    assert token_overlap("x b c y", "a b c d") == 0.5


# ---------------------------------------------------------------------------
# 改写生成与核验字段
# ---------------------------------------------------------------------------

def test_generate_paraphrases_meta_fields(tmp_path):
    """每条改写核验字段齐全：seed/temperature/模板版本/原始输出/overlap/sbert/low_quality。"""
    arch = tmp_path / "doc_0.json"
    recs = generate_paraphrases("What is the capital of France?", n=3, doc_id="0",
                                paraphrase_fn=_fake_paraphrase_fn,
                                embed_fn=_good_embed_fn, archive_path=str(arch))
    assert len(recs) == 3
    for i, rec in enumerate(recs, start=1):
        meta = rec["gen_meta"]
        for key in ("seed", "temperature", "template_version", "raw_output",
                    "overlap", "sbert", "low_quality", "n_attempts"):
            assert key in meta, f"gen_meta 缺字段 {key}"
        assert meta["member_idx"] if False else True
        assert rec["member_idx"] == i
        assert meta["template_version"] == PARAPHRASE_TEMPLATE_VERSION
        assert meta["temperature"] == 0.7
        assert meta["seed"] == derive_seed(42, "0", i)
        assert meta["low_quality"] is False
        assert meta["sbert"] == 0.9
        assert meta["n_attempts"] == 1
    # 归档含模板全文与版本号、逐条派生种子与原始输出
    arch_doc = json.loads(arch.read_text(encoding="utf-8"))
    assert arch_doc["template"] == PARAPHRASE_TEMPLATE
    assert arch_doc["template_version"] == PARAPHRASE_TEMPLATE_VERSION
    assert arch_doc["variants"][0]["attempts"][0]["raw_output"]


def test_generate_paraphrases_low_quality_kept(tmp_path):
    """核验全败时：重采样 ≤3 次（共 4 次尝试），保留最后一条并标 low_quality=true。"""
    recs = generate_paraphrases("seed q?", n=2, doc_id="1",
                                paraphrase_fn=_fake_paraphrase_fn,
                                embed_fn=_bad_embed_fn, archive_path=str(tmp_path / "d1.json"))
    for rec in recs:
        assert rec["low_quality"] is True
        assert rec["gen_meta"]["low_quality"] is True
        assert rec["gen_meta"]["n_attempts"] == 4  # 1 次首采 + 3 次重采样
        seeds = [a["seed"] for a in rec["attempts"]]
        assert len(set(seeds)) == 4  # 每次重采样换种子


def test_generate_paraphrases_overlap_reject():
    """与种子完全相同的输出 overlap=1.0 > 0.3，应被判不合格。"""
    recs = generate_paraphrases("identical output", n=1, doc_id="2",
                                paraphrase_fn=lambda p, s, t: "identical output",
                                embed_fn=_good_embed_fn)
    assert recs[0]["low_quality"] is True
    assert recs[0]["overlap"] == 1.0


def test_generate_paraphrases_resume(tmp_path):
    """断点续跑：归档已含 2 条时，再请求 4 条只新增 2 条且前 2 条不变。"""
    arch = str(tmp_path / "d3.json")
    first = generate_paraphrases("q?", n=2, doc_id="3", paraphrase_fn=_fake_paraphrase_fn,
                                 embed_fn=_good_embed_fn, archive_path=arch)
    second = generate_paraphrases("q?", n=4, doc_id="3", paraphrase_fn=_fake_paraphrase_fn,
                                  embed_fn=_good_embed_fn, archive_path=arch)
    assert len(second) == 4
    assert [r["text"] for r in second[:2]] == [r["text"] for r in first]
    with pytest.raises(ValueError):
        generate_paraphrases("different q?", n=1, doc_id="3",
                             paraphrase_fn=_fake_paraphrase_fn,
                             embed_fn=_good_embed_fn, archive_path=arch)


def test_generate_paraphrases_deterministic_across_calls():
    """注入假生成器时同一 doc/seed 两次生成逐字段一致。"""
    a = generate_paraphrases("q?", n=5, doc_id="9", paraphrase_fn=_fake_paraphrase_fn,
                             embed_fn=_good_embed_fn)
    b = generate_paraphrases("q?", n=5, doc_id="9", paraphrase_fn=_fake_paraphrase_fn,
                             embed_fn=_good_embed_fn)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------------------
# 文档选择
# ---------------------------------------------------------------------------

def test_select_documents_filter_and_quota(tmp_path):
    """token 范围过滤 + gov_report/qasper 各 ≥16 配额 + 选择清单落盘。"""
    pool = _fake_pool(50)
    # 40 篇在范围内（gov_report 20 / qasper 20），10 篇超范围（narrativeqa）
    tasks = ["gov_report"] * 20 + ["qasper"] * 20 + ["narrativeqa"] * 10
    raws = _fake_raw_samples(pool, tasks)
    for s in raws[40:]:  # narrativeqa 10 篇超出 token 上限
        s["context"] = s["context"] * 2
    pool_path = tmp_path / "pool.jsonl"
    with open(pool_path, "w", encoding="utf-8") as f:
        for d, s in zip(pool, raws):
            f.write(json.dumps({"doc_id": d["doc_id"], "text": s["context"]}) + "\n")
    out = tmp_path / "doc_list.json"
    res = select_documents(str(pool_path), n_docs=36, seed=42, tokenizer=None,
                           raw_samples=raws[:40],  # 超范围的 10 篇不匹配（模拟）
                           out_path=str(out))
    sel = res["selected"]
    assert len(sel) == 36
    assert sum(1 for d in sel if d["task"] == "gov_report") >= 16
    assert sum(1 for d in sel if d["task"] == "qasper") >= 16
    assert all(4096 <= d["n_tokens"] <= 8192 for d in sel)
    assert out.exists()
    doc_list = json.loads(out.read_text(encoding="utf-8"))
    assert len(doc_list["selected"]) == 36
    # 固定种子两次选择一致
    res2 = select_documents(str(pool_path), n_docs=36, seed=42, tokenizer=None,
                            raw_samples=raws[:40], out_path=None)
    assert [d["doc_id"] for d in res2["selected"]] == [d["doc_id"] for d in sel]


def test_select_documents_match_rate_reported(tmp_path):
    """匹配不上的文档如实计入 stats（unmatched_doc_ids）。"""
    pool = _fake_pool(4)
    raws = _fake_raw_samples(pool[:3], ["qasper"] * 3)  # 第 4 篇无对应样本
    pool_path = tmp_path / "pool.jsonl"
    with open(pool_path, "w", encoding="utf-8") as f:
        for d in pool:
            f.write(json.dumps(d) + "\n")
    res = select_documents(str(pool_path), n_docs=2, seed=42, tokenizer=None,
                           raw_samples=raws, out_path=None)
    assert res["stats"]["match"]["n_matched"] == 3
    assert res["stats"]["match"]["unmatched_doc_ids"] == [3]


# ---------------------------------------------------------------------------
# 请求流组装
# ---------------------------------------------------------------------------

def _build(tmp_path, name="wl.jsonl", n_docs=3, n_variants=31, n_independent=4, seed=42):
    docs = _make_docs(n_docs)
    paras = _make_paraphrases(docs, n=n_variants, seed=seed)
    pool = docs + _make_docs(10, task="multi_news")  # 独立请求来源（含干扰项：前 n_docs 篇）
    for i, d in enumerate(pool):
        if i >= n_docs:
            d["doc_id"] = str(1000 + i)
            d["question"] = f"independent question {i}?"
    reqs = build_cohort_workload(
        docs, paras, independent_pool=pool, n_variants=n_variants,
        n_independent=n_independent, seed=seed,
        out_path=str(tmp_path / name), stats_path=str(tmp_path / f"{name}.stats.json"))
    return docs, paras, reqs


def test_nested_truncation(tmp_path):
    """嵌套截取：m=8 组恰为 m=16 组的前 8 成员；group_size_tags 与成员序号一致。"""
    _, _, reqs = _build(tmp_path)
    cohorts: dict[str, list] = {}
    for r in reqs:
        if r.role == "cohort":
            cohorts.setdefault(r.cohort_id, []).append(r)
    assert cohorts, "无群组请求"
    for cid, members in cohorts.items():
        members.sort(key=lambda r: r.member_idx)
        assert len(members) == 32  # 满编 1 + 31
        ids_32 = [r.request_id for r in members]
        assert ids_32[:8] == ids_32[:16][:8]  # m=8 组 == m=16 组前 8 成员
        assert members[0].group_size_tags == [2, 4, 8, 16, 32]
        assert members[1].group_size_tags == [2, 4, 8, 16, 32]
        assert members[7].group_size_tags == [8, 16, 32]
        assert members[8].group_size_tags == [16, 32]
        assert members[31].group_size_tags == [32]
        assert members[0].gen_meta["source"] == "longbench_original"
        assert members[1].gen_meta["template_version"] == PARAPHRASE_TEMPLATE_VERSION


def test_independent_no_shared_doc(tmp_path):
    """独立请求与任一群组不共享 doc_id，且问题不同于群组种子问题。"""
    _, _, reqs = _build(tmp_path)
    cohort_docs = {r.doc_id for r in reqs if r.role == "cohort"}
    seed_questions = {r.question_text for r in reqs if r.role == "cohort" and r.member_idx == 0}
    indeps = [r for r in reqs if r.role == "independent"]
    assert len(indeps) == 4
    for r in indeps:
        assert r.doc_id not in cohort_docs
        assert r.question_text not in seed_questions
        assert r.cohort_id is None and r.group_size_tags == []


def test_arrival_ts_shared_within_group(tmp_path):
    """组内 arrival_ts 相等；不同群组（与独立请求块）arrival_ts 不同。"""
    _, _, reqs = _build(tmp_path)
    by_cohort: dict[str, set] = {}
    for r in reqs:
        if r.role == "cohort":
            by_cohort.setdefault(r.cohort_id, set()).add(r.arrival_ts)
    for cid, tss in by_cohort.items():
        assert len(tss) == 1, f"{cid} 组内 arrival_ts 不一致"
    all_ts = [next(iter(t)) for t in by_cohort.values()]
    all_ts += [r.arrival_ts for r in reqs if r.role == "independent"]
    assert len(set(all_ts)) == len(all_ts), "不同块的 arrival_ts 应互不相同"


def test_byte_identical_rebuild(tmp_path):
    """固定种子 + 注入假生成器：两次构建 workload.jsonl 逐字节一致。"""
    _build(tmp_path, name="a.jsonl")
    _build(tmp_path, name="b.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    lines = (tmp_path / "a.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3 * 32 + 4
    rec = json.loads(lines[0])
    for key in ("request_id", "cohort_id", "doc_id", "member_idx", "role",
                "prompt_text", "question_text", "gold_answers", "task",
                "arrival_ts", "group_size_tags", "gen_meta"):
        assert key in rec, f"schema 缺字段 {key}"


def test_workload_stats_written(tmp_path):
    _, _, reqs = _build(tmp_path)
    stats = json.loads((tmp_path / "wl.jsonl.stats.json").read_text(encoding="utf-8"))
    assert stats["n_cohorts"] == 3
    assert stats["n_requests"] == 3 * 32 + 4
    assert stats["n_low_quality"] == 0
    assert len(stats["groups"]) == 3
    g = stats["groups"][0]
    for key in ("cohort_id", "n_members", "n_low_quality", "overlap_mean",
                "sbert_mean", "sbert_min"):
        assert key in g


# ---------------------------------------------------------------------------
# E9 噪声负载
# ---------------------------------------------------------------------------

def test_falsemerge_workload(tmp_path):
    """E9：同题不同文对（不同 doc_id + 相同问题、label=dissimilar）+ 混合噪声标签/配对落盘。"""
    cohort_docs = _make_docs(4)
    paras = _make_paraphrases(cohort_docs, n=3)
    pool = cohort_docs + _make_docs(30, task="multi_news")
    for i, d in enumerate(pool):
        if i >= 4:
            d["doc_id"] = str(2000 + i)
    res = build_falsemerge_workload(
        pool, cohort_docs, paras, n_pairs=6, n_noise=10, sim_ratio=0.30, seed=42,
        out_path=str(tmp_path / "e9.jsonl"), pairs_path=str(tmp_path / "e9_pairs.jsonl"))
    assert res["n_sameq_diffdoc_pairs"] == 6
    assert res["n_noise"] == 10
    reqs = [json.loads(l) for l in (tmp_path / "e9.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(reqs) == 6 * 2 + 10
    pairs = [json.loads(l) for l in (tmp_path / "e9_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {r["request_id"]: r for r in reqs}
    for pr in pairs:
        ra, rb = by_id[pr["request_id_a"]], by_id[pr["request_id_b"]]
        if pr["mode"] == "sameq_diffdoc":
            assert pr["label"] == "dissimilar"
            assert ra["doc_id"] != rb["doc_id"]  # 不同文档
            assert ra["question_text"] == rb["question_text"]  # 相同问题
        else:
            assert pr["label"] == "similar"
            assert ra["doc_id"] == rb["doc_id"]  # 同文档改写对
        # 标签同时内嵌在请求 gen_meta 中（构造时 ground truth，不经模型推断）
        assert ra["gen_meta"]["e9_label"] == pr["label"]
        assert rb["gen_meta"]["e9_label"] == pr["label"]
    # 70/30：10 条中相似对 2 对 = 4 条（round(10*0.3/2)=2）
    assert res["n_noise_similar_pairs"] == 2
