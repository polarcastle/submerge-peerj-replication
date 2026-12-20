#!/usr/bin/env python
"""E7 同步群组负载构造（增补手册 §4.1/§4.2/§4.3，T10 驱动脚本；§5.1 步骤 0）。

流程：
  1. 加载 tokenizer（MODEL_PATH，仅 CPU 计数用），读取 data/workload_docs.jsonl
     260 篇文档池，匹配回 LongBench 原样本（恢复 task/原问题/gold 答案），
     报告匹配率；
  2. select_documents：task ∈ {gov_report,qasper,narrativeqa}、context token
     ∈ [4096,8192]、种子 42 抽 --n_docs 篇（gov_report/qasper 各 ≥16，不足放宽
     narrativeqa 并记录）→ <out>/doc_list.json；
  3. generate_paraphrases：Qwen3.5-4B 自身按 cohort_para_v1 模板逐条采样
     （temperature=0.7，sha256 派生种子），弱化版双口径核验
     （SBERT≥0.75 且 token 重叠率 ≤0.3，重采样 ≤3 次，不合格保留并标
     low_quality=true），逐文档落盘 <out>/paraphrase_archive/doc_<id>.json
     （--resume 默认开启：已归档的变体自动跳过）；
  4. build_cohort_workload → <out>/workload.jsonl + workload_stats.json；
  5. build_falsemerge_workload → <out>/workload_e9.jsonl + e9_pairs.jsonl
     （默认同时写 results/e9_falsemerge/e9_pairs.jsonl——该目录为增补新增产物，
     不触碰 E1–E6 冻结集）。

用法（手册 §5.1 步骤 0）:
  python scripts/e7_build_workload.py --n_docs 48 --n_variants 31 --n_independent 64 \
    --seed 42 --out data/cohort/
小规模 smoke:
  python scripts/e7_build_workload.py --n_docs 2 --n_variants 3 --n_independent 4 \
    --e9_pairs 4 --e9_noise 10 --out /tmp/cohort_smoke/
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 数据/嵌入模型已缓存，避免镜像 HEAD 重试风暴

from submerge.constants import MODEL_PATH, SEED  # noqa: E402
from submerge.workloads.cohort import (build_cohort_workload,  # noqa: E402
                                       build_falsemerge_workload,
                                       generate_paraphrases, select_documents)

#: 改写模板的 Material excerpt：文档开头字符数（过长会泄漏文档内容抬高 KV 相似度，
#: 见手册 §5.3 失败排查；2000 字符 ≈ 500 token，供模型把握题材即可）
CONTEXT_HEAD_CHARS = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_docs", type=int, default=48)
    ap.add_argument("--n_variants", type=int, default=31)
    ap.add_argument("--n_independent", type=int, default=64)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="data/cohort/")
    ap.add_argument("--doc_pool", default="data/workload_docs.jsonl")
    ap.add_argument("--rebuild_pool", action="store_true",
                    help="强制重建 LongBench 文档池（默认已存在则复用）")
    ap.add_argument("--e9_pairs", type=int, default=96)
    ap.add_argument("--e9_noise", type=int, default=200)
    ap.add_argument("--sim_ratio", type=float, default=0.30)
    ap.add_argument("--pairs_out", default=None,
                    help="E9 配对 ground truth 落盘路径；默认 <out>/e9_pairs.jsonl，"
                         "且 out 为 data/cohort/ 时同步写 results/e9_falsemerge/e9_pairs.jsonl")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--select_only", action="store_true",
                    help="只做匹配与文档选择（不加载模型、不生成改写），用于快速核查")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arch_dir = out / "paraphrase_archive"
    arch_dir.mkdir(parents=True, exist_ok=True)

    # ---- 步骤 1：tokenizer + 文档池匹配 ------------------------------------
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)

    # 池来源核查：基座 data/workload_docs.jsonl 实为 WikiText-2 chunk
    # （build_workload.py 的 WikiText 兜底产物），无 LongBench task/原问题/gold
    # 可恢复。匹配率过低时按手册原意从 LongBench 重建文档池并显式记录偏差。
    from submerge.workloads.cohort import build_longbench_pool
    doc_pool = args.doc_pool
    probe = select_documents(doc_pool, n_docs=1, seed=args.seed, tokenizer=None,
                             out_path=None)
    if probe["stats"]["match"]["match_rate"] < 0.5:
        doc_pool = str(out / "doc_pool_longbench.jsonl")
        if args.rebuild_pool or not Path(doc_pool).exists():
            build_longbench_pool(out_path=doc_pool)
        print(f"[T10][偏差] {args.doc_pool} 匹配率 "
              f"{probe['stats']['match']['match_rate']:.1%}（实为 WikiText-2 chunk），"
              f"改用 LongBench 重建池 {doc_pool}（记入手册 §8.4 偏差说明）")

    print(f"[T10] 文档池匹配: {doc_pool}")
    t0 = time.time()
    sel = select_documents(
        doc_pool, n_docs=args.n_docs, seed=args.seed, tokenizer=tok,
        out_path=str(out / "doc_list.json"))
    stats = sel["stats"]
    m = stats["match"]
    print(f"[T10] 匹配率: {m['n_matched']}/{m['n_pool']} = {m['match_rate']:.1%}；"
          f"逐任务: {m['per_task']}")
    if m["unmatched_doc_ids"]:
        print(f"[T10] 未匹配 doc_id（如实记录，不使用）: {m['unmatched_doc_ids']}")
    print(f"[T10] token∈[4096,8192] 可用数: {stats['available_in_range']}")
    print(f"[T10] 选中 {stats['n_docs_selected']}/{stats['n_docs_requested']} 篇: "
          f"{stats['task_counts']}（{time.time()-t0:.1f}s）")
    for note in stats["relaxations"]:
        print(f"[T10][放宽记录] {note}")
    if args.select_only:
        print("[T10] --select_only，止步于文档选择")
        return

    # ---- 步骤 2：加载生成模型，逐文档生成改写（断点续跑在归档层）------------
    from submerge.eval.harness import load_model
    print(f"[T10] 加载生成模型: {MODEL_PATH}")
    model, _ = load_model(MODEL_PATH)

    docs = sel["selected"]
    paraphrases: dict[str, list[dict]] = {}
    for k, doc in enumerate(docs):
        doc_id = str(doc["doc_id"])
        arch_path = arch_dir / f"doc_{doc_id}.json"
        if args.resume and arch_path.exists():
            arch = json.loads(arch_path.read_text(encoding="utf-8"))
            if len(arch.get("variants", [])) >= args.n_variants:
                paraphrases[doc_id] = arch["variants"][:args.n_variants]
                print(f"[T10] doc {doc_id} 已归档 {len(arch['variants'])} 条，跳过 "
                      f"({k+1}/{len(docs)})")
                continue
        t1 = time.time()
        recs = generate_paraphrases(
            doc["question"], n=args.n_variants, doc_id=doc_id,
            context_head=doc["text"][:CONTEXT_HEAD_CHARS],
            model=model, tokenizer=tok, seed=args.seed,
            archive_path=str(arch_path))
        paraphrases[doc_id] = recs
        n_lq = sum(1 for r in recs if r["low_quality"])
        print(f"[T10] doc {doc_id} ({doc['task']}): {len(recs)} 条改写, "
              f"low_quality={n_lq}, {time.time()-t1:.1f}s ({k+1}/{len(docs)})")

    # ---- 步骤 3：群组请求流 --------------------------------------------------
    # 独立请求与 E9 的文档来源限定在 token∈[4096,8192] 的已匹配文档：
    # 手册对独立请求未设 token 约束，但叙事级超长文档（narrativeqa 可达数万
    # token）会破坏 8K 场景的口径一致性，此处收紧并如实记录（stats 可查）。
    lo, hi = 4096, 8192
    pool_in_range = [d for d in sel["matched_pool"] if lo <= d["n_tokens"] <= hi]
    print(f"[T10] 独立请求/E9 文档来源（token∈[{lo},{hi}]）: {len(pool_in_range)} 篇")
    requests = build_cohort_workload(
        docs, paraphrases, independent_pool=pool_in_range,
        n_variants=args.n_variants, n_independent=args.n_independent, seed=args.seed,
        out_path=str(out / "workload.jsonl"),
        stats_path=str(out / "workload_stats.json"))
    wl_stats = json.loads((out / "workload_stats.json").read_text(encoding="utf-8"))
    print(f"[T10] workload.jsonl: {wl_stats['n_requests']} 条 "
          f"（群组 {wl_stats['n_cohort_requests']} + 独立 {wl_stats['n_independent']}），"
          f"low_quality 率 = {wl_stats['low_quality_rate']}")

    # ---- 步骤 4：E9 噪声负载 -------------------------------------------------
    pairs_out = args.pairs_out or str(out / "e9_pairs.jsonl")
    e9 = build_falsemerge_workload(
        pool_in_range, docs, paraphrases, n_pairs=args.e9_pairs,
        n_noise=args.e9_noise, sim_ratio=args.sim_ratio, seed=args.seed,
        out_path=str(out / "workload_e9.jsonl"), pairs_path=pairs_out)
    if out.resolve() == Path("data/cohort").resolve():
        e9_pairs_results = Path("results/e9_falsemerge/e9_pairs.jsonl")
        e9_pairs_results.parent.mkdir(parents=True, exist_ok=True)
        e9_pairs_results.write_text(Path(pairs_out).read_text(encoding="utf-8"),
                                    encoding="utf-8")
        print(f"[T10] E9 配对标签同步落盘: {e9_pairs_results}")
    print(f"[T10] workload_e9.jsonl: {e9['n_requests']} 条 "
          f"（同题不同文 {e9['n_sameq_diffdoc_pairs']} 对 + "
          f"噪声 {e9['n_noise']} 条，其中相似对 {e9['n_noise_similar_pairs']} 对）")
    if e9["doc_reuse_in_pairs"]:
        print("[T10][记录] 文档池不足 2×n_pairs，同题不同文配对存在文档复用")
    print("[T10] DONE")


if __name__ == "__main__":
    main()
