"""T10 同步群组负载生成器（增补实验手册 §3-T10、§4.1/§4.2/§4.3）。

职责：
  1. 把基座 §4.4 落盘的 260 篇 LongBench 背景文档池（data/workload_docs.jsonl，
     仅 doc_id + text）匹配回 LongBench 原样本，恢复 task / 原问题 / gold 答案；
  2. select_documents：按 task ∈ {gov_report, qasper, narrativeqa}、
     context token 数 ∈ [4096, 8192] 过滤，固定种子抽 48 篇
     （gov_report/qasper 各 ≥16，不足放宽 narrativeqa 并如实记录）；
  3. generate_paraphrases：Qwen3.5-4B 按 cohort_para_v1 模板生成改写，
     逐条 sha256 派生种子（禁用内建 hash），弱化版双口径核验
     （token 重叠率 ≤0.3 且 SBERT ≥0.75，重采样 ≤3 次，仍不合格保留并标
     gen_meta.low_quality=true），原始输出全量归档；
  4. build_cohort_workload：48 群组 × 32 成员满编（成员 0 = LongBench 原问题）
     + 独立请求对照，组内共享 arrival_ts、组间固定种子打乱，落盘 workload.jsonl；
  5. build_falsemerge_workload：E9 负载（同题不同文 96 对 + 70/30 混合噪声 200 条），
     ground-truth 标签/配对构造时落盘，不经模型推断。

可测试性：paraphrase_fn / embed_fn / raw_samples / tokenizer 全部可注入，
单元测试无需 GPU / 模型 / 网络。
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from ..eval.datasets import (DATASET2PROMPT, LONGBENCH_TASKS,
                             _iter_longbench_lines, available_longbench_tasks)

# ---------------------------------------------------------------------------
# 改写模板（增补手册 §4.1，版本号 cohort_para_v1；措辞逐字固定，改动必须升版本号）
# ---------------------------------------------------------------------------

PARAPHRASE_TEMPLATE_VERSION = "cohort_para_v1"
PARAPHRASE_TEMPLATE = (
    "You are a student who has just studied the teaching material below.\n"
    "Rewrite the teacher's question so that it keeps exactly the same intent,\n"
    "constraints, and expected answer, but uses clearly different wording,\n"
    "sentence structure, and phrasing. Do not reuse any span of 8 or more\n"
    "consecutive words from the original. Output only the rewritten question.\n"
    "\n"
    "Teacher's question: {q_seed}\n"
    "Material excerpt: {context_head}"
)

#: 核验口径（手册 T10 实现要点 2）：SBERT ≥ 0.75 且 token 重叠率 ≤ 0.3
SBERT_MIN = 0.75
OVERLAP_MAX = 0.3
#: 不合格重采样次数上限（首次采样之外最多再试 3 次，即至多 4 次尝试）
MAX_RESAMPLES = 3

#: 组规模档位（嵌套截取：规模 m 的实验组 = 成员 0..m-1）
M_TAGS = [2, 4, 8, 16, 32]

#: 生成停止规则（与基座 harness 一致）：任一特殊 token（id ≥ 248044）
SPECIAL_TOKEN_MIN_ID = 248044

#: 选择过滤口径（手册 §4.1）
SELECT_TASKS = ("gov_report", "qasper", "narrativeqa")
TOK_RANGE = (4096, 8192)

#: LongBench 原 input 为空的任务（模板无 {input} 占位）所用的种子问题兜底。
#: 种子来源在 doc_list.json 与 gen_meta.source 中如实记录。
TASK_DEFAULT_QUESTION = {
    "gov_report": "Write a one-page summary of the report.",
    "multi_news": "Write a one-page summary of all the news.",
}
_GENERIC_DEFAULT_QUESTION = "Summarize the document."


# ---------------------------------------------------------------------------
# 请求 schema（手册 T10 CohortRequest）
# ---------------------------------------------------------------------------

@dataclass
class CohortRequest:
    request_id: str           # f"{cohort_id}_m{member_idx:02d}" 或 "indep_{i:04d}"
    cohort_id: str | None     # 群组 id；独立请求为 None
    doc_id: str               # 背景文档 id（对应 260 篇池的落盘记录）
    member_idx: int           # 组内序号，0 = 种子问题（默认主请求候选）
    role: str                 # "cohort" | "independent" | "sameq_diffdoc" | "noise"
    prompt_text: str          # 文档 + 提问 拼装后的完整请求文本
    question_text: str        # 仅提问段（供 E9 口径与核验用）
    gold_answers: list[str]   # 沿用 LongBench 原样本标注
    task: str                 # LongBench 子任务名
    arrival_ts: float         # 群组内所有成员取同一时刻
    group_size_tags: list[int] = field(default_factory=list)
    gen_meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 种子派生（手册 §4.1：sha256 派生，跨进程逐字节可复现；禁用内建 hash）
# ---------------------------------------------------------------------------

def derive_seed(base_seed: int, doc_id, idx: int, attempt: int = 0) -> int:
    """seed_i = int.from_bytes(sha256(f"{base}:{doc_id}:{i}").digest()[:8], "little")。

    重采样（attempt ≥ 1）追加 ":r{attempt}" 后缀——手册只规定了首次采样的
    派生式，重采样"换种子"的派生方式为本实现的补充约定，全程随归档落盘。
    """
    key = f"{base_seed}:{doc_id}:{idx}"
    if attempt > 0:
        key = f"{key}:r{attempt}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


# ---------------------------------------------------------------------------
# 260 篇池 → LongBench 原样本匹配
# ---------------------------------------------------------------------------

def _normalize_text(s: str) -> str:
    return " ".join((s or "").split())


def _text_hash(s: str) -> str:
    return hashlib.sha256(_normalize_text(s).encode()).hexdigest()


def load_longbench_raw(tasks: list[str] | None = None,
                       hf_home: str | Path | None = None) -> list[dict]:
    """读取 LongBench 原始样本（context/input/answers），供文档池匹配。

    复用 eval/datasets.py 的本地缓存定位逻辑（jsonl 或 data.zip），不经过
    prompt 模板与截断。缺失任务静默跳过（可用性由 available_longbench_tasks 报告）。
    """
    wanted = list(tasks) if tasks is not None else list(LONGBENCH_TASKS)
    available = set(available_longbench_tasks(hf_home))
    raws: list[dict] = []
    for task in wanted:
        if task not in available:
            continue
        for i, raw in enumerate(_iter_longbench_lines(task, hf_home)):
            raws.append({
                "task": task,
                "sample_id": f"{task}_{i}",
                "context": raw.get("context", "") or "",
                "input": raw.get("input", "") or "",
                "answers": [str(a) for a in raw.get("answers", [])],
                "_id": raw.get("_id"),
            })
    return raws


def match_docs_to_longbench(pool_docs: list[dict], raw_samples: list[dict] | None = None,
                            hf_home: str | Path | None = None) -> tuple[list[dict | None], dict]:
    """把文档池逐篇匹配回 LongBench 原样本（规范化后全文 sha256 一致即命中）。

    返回 (matched, stats)：matched 与 pool_docs 对齐，元素为 None（未命中）或
    {task, sample_id, question, answers, _id, seed_source}；stats 含匹配率与
    逐任务计数。raw_samples 可注入（测试用），None 时从本地 HF 缓存读取全任务。
    """
    if raw_samples is None:
        raw_samples = load_longbench_raw()
    index: dict[str, dict] = {}
    for s in raw_samples:
        index.setdefault(_text_hash(s["context"]), s)
    matched: list[dict | None] = []
    per_task: dict[str, int] = {}
    unmatched_ids: list = []
    for d in pool_docs:
        hit = index.get(_text_hash(d["text"]))
        if hit is None:
            matched.append(None)
            unmatched_ids.append(d["doc_id"])
            continue
        q = hit["input"].strip()
        if q:
            seed_source = "longbench_original"
        else:
            q = TASK_DEFAULT_QUESTION.get(hit["task"], _GENERIC_DEFAULT_QUESTION)
            seed_source = "task_default_instruction"
        matched.append({
            "task": hit["task"],
            "sample_id": hit["sample_id"],
            "question": q,
            "answers": hit["answers"],
            "_id": hit["_id"],
            "seed_source": seed_source,
        })
        per_task[hit["task"]] = per_task.get(hit["task"], 0) + 1
    n_pool = len(pool_docs)
    stats = {
        "n_pool": n_pool,
        "n_matched": n_pool - len(unmatched_ids),
        "match_rate": (n_pool - len(unmatched_ids)) / n_pool if n_pool else 0.0,
        "per_task": per_task,
        "unmatched_doc_ids": unmatched_ids,
    }
    return matched, stats


# ---------------------------------------------------------------------------
# 文档选择（手册 §4.1）
# ---------------------------------------------------------------------------

def _count_tokens(text: str, tokenizer) -> int:
    """对 context 计费（手册 §4.1）；tokenizer 为 None 时退化为空白分词计数（测试用）。"""
    if tokenizer is None:
        return len(text.split())
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(text))


def build_longbench_pool(tasks: list[str] | tuple = ("gov_report", "qasper", "narrativeqa"),
                         out_path: str = "data/cohort/doc_pool_longbench.jsonl",
                         hf_home: str | Path | None = None) -> str:
    """从 LongBench 原样本构建文档池（{doc_id, text} jsonl，text=context）。

    背景：基座 build_workload.py 落盘的 data/workload_docs.jsonl 实际全部是
    WikiText-2 train chunk（其 load_background_docs 误用 s.get("context")——
    load_longbench 样本无 context 字段，LongBench 分支恒为空，走了 WikiText
    兜底），无 task/原问题/gold 可恢复，不满足增补手册 §4.1 的前提
    （"260 篇 LongBench 背景文档"）。本函数按手册原意直接从 LongBench 重建
    文档池；池中文档与原样本天然一一对应，匹配步可恢复 task/原问题/gold。
    空 context 样本跳过。返回 out_path。
    """
    raws = load_longbench_raw(list(tasks), hf_home)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for r in raws:
            if not r["context"].strip():
                continue
            f.write(json.dumps({"doc_id": n, "text": r["context"]},
                               ensure_ascii=False) + "\n")
            n += 1
    return str(p)


def select_documents(doc_pool_path: str, tasks: list[str] | tuple = SELECT_TASKS,
                     tok_range: tuple[int, int] = TOK_RANGE,
                     n_docs: int = 48, seed: int = 42, tokenizer=None,
                     min_per_task: int = 16, raw_samples: list[dict] | None = None,
                     hf_home: str | Path | None = None,
                     out_path: str | None = None) -> dict:
    """从 260 篇池筛选群组背景文档，返回选择结果并落盘 doc_list.json。

    口径（手册 §4.1）：task ∈ tasks（默认 gov_report/qasper/narrativeqa）、
    context token 数 ∈ tok_range；固定种子抽样 n_docs 篇；n_docs 足够时
    gov_report/qasper 各不少于 min_per_task 篇，不足先由 narrativeqa 补，
    再不足放宽到池中其余已匹配任务——所有放宽与缺口如实记入 stats 与
    doc_list.json，不静默。

    返回 dict：
      selected: 选中文档 [{doc_id, text, task, question, answers, sample_id,
                          n_tokens, seed_source}]；
      matched_pool: 全部已匹配文档（同字段，供独立请求 / E9 取用）；
      stats: 匹配率、逐任务可用数、放宽记录等。
    """
    pool_docs = [json.loads(l) for l in open(doc_pool_path, encoding="utf-8") if l.strip()]
    matched, match_stats = match_docs_to_longbench(pool_docs, raw_samples, hf_home)

    matched_pool: list[dict] = []
    for d, m in zip(pool_docs, matched):
        if m is None:
            continue
        matched_pool.append({
            "doc_id": str(d["doc_id"]),
            "text": d["text"],
            "task": m["task"],
            "question": m["question"],
            "answers": m["answers"],
            "sample_id": m["sample_id"],
            "seed_source": m["seed_source"],
            "n_tokens": _count_tokens(d["text"], tokenizer),
        })

    lo, hi = tok_range
    eligible = [d for d in matched_pool if d["task"] in set(tasks) and lo <= d["n_tokens"] <= hi]
    avail_in_range: dict[str, int] = {}
    for d in eligible:
        avail_in_range[d["task"]] = avail_in_range.get(d["task"], 0) + 1

    rng = random.Random(seed)
    by_task: dict[str, list[dict]] = {}
    for d in eligible:
        by_task.setdefault(d["task"], []).append(d)
    for lst in by_task.values():
        rng.shuffle(lst)

    relaxations: list[str] = []
    selected: list[dict] = []
    used_ids: set[str] = set()

    def _take(lst: list[dict], k: int) -> list[dict]:
        got = [d for d in lst if d["doc_id"] not in used_ids][:k]
        used_ids.update(d["doc_id"] for d in got)
        return got

    enforce_quota = n_docs >= 2 * min_per_task
    if enforce_quota:
        for t in ("gov_report", "qasper"):
            got = _take(by_task.get(t, []), min_per_task)
            selected.extend(got)
            if len(got) < min_per_task:
                relaxations.append(
                    f"{t} 可用 {len(got)} 篇 < 要求 {min_per_task} 篇（token∈{tok_range} 过滤后）")
        # 剩余名额：narrativeqa 优先（手册指定的放宽方向），其后其余 eligible
        rest = [d for t in tasks if t not in ("gov_report", "qasper")
                for d in by_task.get(t, [])]
        rest += [d for t in ("gov_report", "qasper") for d in by_task.get(t, [])]
        rng.shuffle(rest)
        selected.extend(_take(rest, n_docs - len(selected)))
        if any(t == "narrativeqa" for t in tasks) and not by_task.get("narrativeqa") \
                and len(selected) < n_docs:
            relaxations.append("narrativeqa 在池中无可用文档，无法按手册方向放宽")
        if len(selected) < n_docs:
            # 最后手段：放宽到池中其余已匹配任务（仍受 token 范围约束），如实记录
            rest2 = [d for d in matched_pool
                     if d["task"] not in set(tasks) and lo <= d["n_tokens"] <= hi]
            rng.shuffle(rest2)
            got = _take(rest2, n_docs - len(selected))
            if got:
                relaxations.append(
                    f"放宽到指定任务之外：{sorted(set(d['task'] for d in got))} 补 {len(got)} 篇")
                selected.extend(got)
    else:
        # 小规模（smoke）模式：不施加 min_per_task 配额
        pool = [d for lst in by_task.values() for d in lst]
        rng.shuffle(pool)
        selected.extend(_take(pool, n_docs))
        relaxations.append(f"n_docs={n_docs} < 2×min_per_task，未施加逐任务配额（smoke 模式）")

    if len(selected) < n_docs:
        relaxations.append(f"选中文档不足：{len(selected)}/{n_docs}")

    task_counts: dict[str, int] = {}
    for d in selected:
        task_counts[d["task"]] = task_counts.get(d["task"], 0) + 1

    stats = {
        "seed": seed,
        "tasks": list(tasks),
        "tok_range": list(tok_range),
        "n_docs_requested": n_docs,
        "n_docs_selected": len(selected),
        "task_counts": task_counts,
        "available_in_range": avail_in_range,
        "relaxations": relaxations,
        "match": match_stats,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        doc_list = {
            "seed": seed, "tasks": list(tasks), "tok_range": list(tok_range),
            "selected": [{k: d[k] for k in
                          ("doc_id", "task", "n_tokens", "sample_id", "seed_source")}
                         for d in selected],
            "stats": stats,
        }
        p.write_text(json.dumps(doc_list, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"selected": selected, "matched_pool": matched_pool, "stats": stats}


# ---------------------------------------------------------------------------
# 改写核验（弱化版双口径，手册 T10 实现要点 2）
# ---------------------------------------------------------------------------

def token_overlap(variant: str, seed_question: str) -> float:
    """token 重叠率 = 与种子问题的最长公共子串（连续）/ 种子问题 token 数。

    token 取小写后的空白分词（核验口径须与 tokenizer 无关，保证跨环境一致）。
    """
    a = variant.lower().split()
    b = seed_question.lower().split()
    if not b:
        return 0.0
    m = SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b))
    return m.size / len(b)


_SBERT_MODEL = None


def sbert_embed_fn(text_a: str, text_b: str) -> float:
    """默认 SBERT 相似度：BAAI/bge-base-en-v1.5 归一化嵌入点积（惰性加载）。"""
    global _SBERT_MODEL
    if _SBERT_MODEL is None:
        import numpy as np  # noqa: F401
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _SBERT_MODEL = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)
    vecs = _SBERT_MODEL.encode([text_a, text_b], normalize_embeddings=True,
                               show_progress_bar=False)
    return float((vecs[0] * vecs[1]).sum())


def _clean_output(raw: str) -> str:
    """取原始输出的第一个非空行，去引号（与基座 build_workload.py 的清洗一致）。"""
    for line in (raw or "").strip().splitlines():
        line = line.strip().strip('"').strip()
        if line:
            return line
    return ""


def make_model_paraphrase_fn(model, tokenizer, max_new_tokens: int = 96):
    """用 Qwen3.5-4B 自身构造 paraphrase_fn(prompt, seed, temperature) -> str。

    生成式调用统一 apply_chat_template(..., enable_thinking=False)；
    停止规则：任一特殊 token（id ≥ 248044）；逐调用 torch.manual_seed(seed)。
    """
    import torch

    def gen(prompt: str, seed: int, temperature: float) -> str:
        torch.manual_seed(seed)
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, enable_thinking=False,
            tokenize=True, return_dict=True)["input_ids"]
        if isinstance(ids[0], int):
            ids = [ids]
        ids = torch.tensor(ids, device=model.device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=list(range(SPECIAL_TOKEN_MIN_ID, len(tokenizer))),
        )
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        out = model.generate(ids, **gen_kwargs)
        return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    return gen


def generate_seed_questions(docs: list[dict], model, tokenizer,
                            seed: int = 42) -> list[str]:
    """【备用路径，E7/E8 默认不调用】为缺 LongBench 原问题的文档生成种子问题。

    手册 §4.1 规定成员 0 直接用 LongBench 原始问题；本函数仅作兜底，
    复用基座 §4.4 的种子问题生成路径（Qwen3.5-4B 自身，greedy）。
    """
    qa_prompt = (
        "Read the following document and ask one specific question that can be answered "
        "from the document. Output only the question, no explanation.\n\nDocument:\n{doc}"
    )
    gen = make_model_paraphrase_fn(model, tokenizer, max_new_tokens=60)
    out = []
    for i, d in enumerate(docs):
        prompt = qa_prompt.format(doc=d["text"][:24000])
        out.append(_clean_output(gen(prompt, derive_seed(seed, d["doc_id"], 0), 0.0)))
    return out


def generate_paraphrases(seed_question: str, n: int = 31, doc_id="0",
                         context_head: str = "", model=None, tokenizer=None,
                         temperature: float = 0.7, seed: int = 42,
                         template_version: str = PARAPHRASE_TEMPLATE_VERSION,
                         paraphrase_fn=None, embed_fn=None,
                         archive_path: str | None = None,
                         overlap_max: float = OVERLAP_MAX,
                         sbert_min: float = SBERT_MIN,
                         max_resamples: int = MAX_RESAMPLES) -> list[dict]:
    """为一个种子问题生成 n 条改写变体（成员 1..n），含核验与归档。

    参数注入：paraphrase_fn(prompt, seed, temperature) -> str（默认用
    model+tokenizer 走 make_model_paraphrase_fn）；embed_fn(a, b) -> float
    （默认 SBERT bge-base-en-v1.5）。两者注入后单测无需 GPU。

    每条变体：首次采样种子按手册公式 sha256(f"{seed}:{doc_id}:{i}") 派生；
    核验（SBERT ≥ sbert_min 且 token 重叠率 ≤ overlap_max）不合格则换种子
    重采样 ≤ max_resamples 次；仍不合格保留最后一条并标 low_quality=true。
    全部尝试（含不合格的原始输出）记录于返回值的 attempts 字段并写入
    archive_path（JSON；已存在则校验种子问题一致后续跑，实现断点续跑）。

    返回 list[dict]（member_idx 1..n）：text / low_quality / overlap / sbert /
    attempts / gen_meta（seed、temperature、模板版本号、原始输出等）。
    """
    if paraphrase_fn is None:
        if model is None or tokenizer is None:
            raise ValueError("需要 paraphrase_fn 或 (model, tokenizer)")
        paraphrase_fn = make_model_paraphrase_fn(model, tokenizer)
    if embed_fn is None:
        embed_fn = sbert_embed_fn

    prompt = PARAPHRASE_TEMPLATE.format(q_seed=seed_question, context_head=context_head)
    variants: list[dict] = []
    arch_path = Path(archive_path) if archive_path else None
    if arch_path and arch_path.exists():
        arch = json.loads(arch_path.read_text(encoding="utf-8"))
        if arch.get("seed_question") != seed_question:
            raise ValueError(f"归档种子问题不一致，拒绝续跑: {arch_path}")
        if arch.get("template_version") != template_version:
            raise ValueError(f"归档模板版本不一致，拒绝续跑: {arch_path}")
        variants = list(arch.get("variants", []))

    for i in range(len(variants) + 1, n + 1):
        attempts: list[dict] = []
        chosen = None
        for attempt in range(max_resamples + 1):
            sd = derive_seed(seed, doc_id, i, attempt)
            raw = paraphrase_fn(prompt, sd, temperature)
            text = _clean_output(raw)
            ov = token_overlap(text, seed_question)
            sb = float(embed_fn(seed_question, text))
            ok = (ov <= overlap_max) and (sb >= sbert_min)
            attempts.append({"attempt": attempt, "seed": sd, "raw_output": raw,
                             "overlap": ov, "sbert": sb, "pass": ok})
            if ok:
                chosen = attempts[-1]
                break
        low_quality = chosen is None
        if low_quality:
            chosen = attempts[-1]  # 仍不合格：保留最后一条并标记（不静默丢弃）
        text = _clean_output(chosen["raw_output"])
        rec = {
            "member_idx": i,
            "text": text,
            "low_quality": low_quality,
            "overlap": chosen["overlap"],
            "sbert": chosen["sbert"],
            "attempts": attempts,
            "gen_meta": {
                "seed": derive_seed(seed, doc_id, i, 0),
                "temperature": temperature,
                "template_version": template_version,
                "raw_output": chosen["raw_output"],
                "overlap": chosen["overlap"],
                "sbert": chosen["sbert"],
                "low_quality": low_quality,
                "n_attempts": len(attempts),
            },
        }
        variants.append(rec)
        if arch_path:
            arch_path.parent.mkdir(parents=True, exist_ok=True)
            arch = {
                "doc_id": str(doc_id),
                "seed_question": seed_question,
                "template_version": template_version,
                "template": PARAPHRASE_TEMPLATE,
                "temperature": temperature,
                "base_seed": seed,
                "n_requested": n,
                "variants": variants,
            }
            arch_path.write_text(json.dumps(arch, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    return variants[:n]


# ---------------------------------------------------------------------------
# prompt 拼装
# ---------------------------------------------------------------------------

def build_prompt(task: str, context: str, question: str) -> str:
    """文档 + 提问 拼装：LongBench 官方模板优先。

    模板含 {input} 时直接代入；不含 {input} 的任务（gov_report/multi_news，
    其官方指令固定）把成员问题作为最终指令行插入答案标记之前，保证同一
    文档的不同改写成员 prompt 确实不同（cohort 场景语义要求）。该构造规则
    对组内全部成员一致适用，并在此如实记录。
    """
    template = DATASET2PROMPT[task]
    base = template.format(context=context, input=question)
    if "{input}" in template:
        return base
    stripped = base.rstrip()
    for marker in ("Summary:", "Answer:"):
        if stripped.endswith(marker):
            head = stripped[: -len(marker)].rstrip()
            return f"{head}\n\n{question}\n\n{marker}"
    return f"{base}\n\n{question}"


def _cohort_id_of(doc: dict) -> str:
    try:
        return f"{doc['task']}_{int(doc['doc_id']):03d}"
    except (TypeError, ValueError):
        return f"{doc['task']}_{doc['doc_id']}"


def _tags_for_member(member_idx: int, m_tags: list[int]) -> list[int]:
    """成员 j 参与所有 m > j 的规模档（嵌套截取：规模 m 组 = 成员 0..m-1）。"""
    return [m for m in m_tags if member_idx < m]


# ---------------------------------------------------------------------------
# 请求流组装
# ---------------------------------------------------------------------------

def build_cohort_workload(docs: list[dict], paraphrases: dict[str, list[dict]],
                          independent_pool: list[dict] | None = None,
                          n_variants: int | None = None,
                          n_independent: int = 64, seed: int = 42,
                          out_path: str | None = "data/cohort/workload.jsonl",
                          stats_path: str | None = "data/cohort/workload_stats.json",
                          m_tags: list[int] | None = None) -> list[CohortRequest]:
    """组装同步群组请求流（手册 §4.1）：每文档一个群组，满编 1+n_variants 成员。

    docs: select_documents 的 selected（含 question/answers/task/text/doc_id）；
    paraphrases: {str(doc_id): generate_paraphrases 的返回值}；
    independent_pool: 独立请求来源文档（自动剔除与群组共享 doc_id 者，
        每条取其自己的 LongBench 原问题——不同文档 + 不同问题）。

    结构：组内成员 0..m-1 构成规模 m 的实验组（嵌套）；组内成员共享同一
    arrival_ts；以"群组块/独立请求"为单位按固定种子打乱流顺序，组内成员
    保持连续与同步到达语义。落盘 workload.jsonl 与 workload_stats.json。
    """
    m_tags = list(m_tags) if m_tags is not None else list(M_TAGS)
    rng = random.Random(seed)
    blocks: list[list[CohortRequest]] = []
    group_stats: list[dict] = []

    for doc in docs:
        doc_id = str(doc["doc_id"])
        cohort_id = _cohort_id_of(doc)
        recs = list(paraphrases.get(doc_id, []))
        if n_variants is not None:
            if len(recs) < n_variants:
                raise ValueError(f"doc {doc_id} 改写不足: {len(recs)}/{n_variants}")
            recs = recs[:n_variants]
        members: list[CohortRequest] = []
        # 成员 0 = LongBench 原问题（自带 gold 答案）
        members.append(CohortRequest(
            request_id=f"{cohort_id}_m00",
            cohort_id=cohort_id, doc_id=doc_id, member_idx=0, role="cohort",
            prompt_text=build_prompt(doc["task"], doc["text"], doc["question"]),
            question_text=doc["question"],
            gold_answers=list(doc["answers"]), task=doc["task"],
            arrival_ts=0.0,  # 占位，块打乱后统一赋值
            group_size_tags=_tags_for_member(0, m_tags),
            gen_meta={"source": doc.get("seed_source", "longbench_original"),
                      "template_version": None, "low_quality": False},
        ))
        for rec in recs:
            j = rec["member_idx"]
            meta = dict(rec["gen_meta"])
            meta["source"] = "paraphrase"
            members.append(CohortRequest(
                request_id=f"{cohort_id}_m{j:02d}",
                cohort_id=cohort_id, doc_id=doc_id, member_idx=j, role="cohort",
                prompt_text=build_prompt(doc["task"], doc["text"], rec["text"]),
                question_text=rec["text"],
                gold_answers=list(doc["answers"]), task=doc["task"],
                arrival_ts=0.0,
                group_size_tags=_tags_for_member(j, m_tags),
                gen_meta=meta,
            ))
        blocks.append(members)
        ovs = [r["overlap"] for r in recs]
        sbs = [r["sbert"] for r in recs]
        group_stats.append({
            "cohort_id": cohort_id, "doc_id": doc_id, "task": doc["task"],
            "n_members": len(members),
            "n_low_quality": sum(1 for r in recs if r["low_quality"]),
            "overlap_mean": sum(ovs) / len(ovs) if ovs else None,
            "overlap_max": max(ovs) if ovs else None,
            "sbert_mean": sum(sbs) / len(sbs) if sbs else None,
            "sbert_min": min(sbs) if sbs else None,
        })

    # 独立请求：不同文档 + 不同问题（不与任一群组共享 doc_id）
    cohort_doc_ids = {str(d["doc_id"]) for d in docs}
    indep_shortfall = 0
    if n_independent > 0:
        pool = [d for d in (independent_pool or [])
                if str(d["doc_id"]) not in cohort_doc_ids]
        rng.shuffle(pool)
        if len(pool) < n_independent:
            indep_shortfall = n_independent - len(pool)
        for k, d in enumerate(pool[:n_independent]):
            blocks.append([CohortRequest(
                request_id=f"indep_{k:04d}",
                cohort_id=None, doc_id=str(d["doc_id"]), member_idx=0,
                role="independent",
                prompt_text=build_prompt(d["task"], d["text"], d["question"]),
                question_text=d["question"],
                gold_answers=list(d["answers"]), task=d["task"],
                arrival_ts=0.0, group_size_tags=[],
                gen_meta={"source": d.get("seed_source", "longbench_original"),
                          "template_version": None, "low_quality": False},
            )])

    # 组间（与独立请求）按固定种子打乱；组内成员连续、共享 arrival_ts
    rng.shuffle(blocks)
    requests: list[CohortRequest] = []
    for ts, block in enumerate(blocks):
        for req in block:
            req.arrival_ts = float(ts)
            requests.append(req)

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for req in requests:
                f.write(json.dumps(req.to_dict(), ensure_ascii=False) + "\n")
    if stats_path is not None:
        n_lq = sum(g["n_low_quality"] for g in group_stats)
        n_var_total = sum(g["n_members"] - 1 for g in group_stats)
        stats = {
            "seed": seed,
            "n_cohorts": len(docs),
            "n_cohort_requests": sum(g["n_members"] for g in group_stats),
            "n_independent": sum(1 for r in requests if r.role == "independent"),
            "independent_shortfall": indep_shortfall,
            "n_requests": len(requests),
            "n_variants_total": n_var_total,
            "n_low_quality": n_lq,
            "low_quality_rate": (n_lq / n_var_total) if n_var_total else None,
            "m_tags": m_tags,
            "groups": group_stats,
        }
        p = Path(stats_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return requests


def build_falsemerge_workload(matched_pool: list[dict], cohort_docs: list[dict],
                              paraphrases: dict[str, list[dict]],
                              n_pairs: int = 96, n_noise: int = 200,
                              sim_ratio: float = 0.30, seed: int = 42,
                              out_path: str | None = "data/cohort/workload_e9.jsonl",
                              pairs_path: str | None = None,
                              ) -> dict:
    """E9 噪声负载（手册 §4.2）：同题不同文组 + 70/30 混合噪声流。

    (i) sameq_diffdoc：n_pairs 对不同文档配对，两条请求使用相同问题文本
        （取文档 A 的 LongBench 原问题，手册允许"相同或高相似"），
        标签 similar=false（文档不同即内容不重叠）；
    (ii) noise：n_noise 条，sim_ratio 比例由同文档改写对构成（复用 cohort
        群组资源），其余为独立请求（不同文档不同问题）；固定种子打乱成单一
        请求流。标签：改写对 similar=true，独立 dissimilar。

    ground-truth 标签/配对全部在构造时落盘 pairs_path（不经模型推断）。
    """
    rng = random.Random(seed)
    requests: list[CohortRequest] = []
    pairs: list[dict] = []

    def _mk(req_id: str, doc: dict, question: str, role: str,
            label: str, pair_id: str | None) -> CohortRequest:
        return CohortRequest(
            request_id=req_id, cohort_id=None, doc_id=str(doc["doc_id"]),
            member_idx=0, role=role,
            prompt_text=build_prompt(doc["task"], doc["text"], question),
            question_text=question,
            gold_answers=list(doc["answers"]), task=doc["task"],
            arrival_ts=0.0, group_size_tags=[],
            gen_meta={"source": doc.get("seed_source", "longbench_original"),
                      "template_version": None, "low_quality": False,
                      "e9_label": label, "pair_id": pair_id},
        )

    # (i) 同题不同文
    pool = list(matched_pool)
    rng.shuffle(pool)
    doc_reuse = len(pool) < 2 * n_pairs
    pi = 0
    pair_iter_docs = pool
    made = 0
    while made < n_pairs:
        if pi + 1 >= len(pair_iter_docs):
            pair_iter_docs = list(matched_pool)
            rng.shuffle(pair_iter_docs)
            pi = 0
        da, db = pair_iter_docs[pi], pair_iter_docs[pi + 1]
        pi += 2
        if da["doc_id"] == db["doc_id"]:
            continue
        pid = f"sdd_p{made:03d}"
        ra = _mk(f"{pid}_a", da, da["question"], "sameq_diffdoc", "dissimilar", pid)
        rb = _mk(f"{pid}_b", db, da["question"], "sameq_diffdoc", "dissimilar", pid)
        requests.extend([ra, rb])
        pairs.append({"pair_id": pid, "mode": "sameq_diffdoc", "label": "dissimilar",
                      "request_id_a": ra.request_id, "request_id_b": rb.request_id,
                      "doc_id_a": str(da["doc_id"]), "doc_id_b": str(db["doc_id"])})
        made += 1

    # (ii) 混合噪声流
    n_sim_pairs = int(round(n_noise * sim_ratio / 2))
    cohort_with_vars = [d for d in cohort_docs
                        if paraphrases.get(str(d["doc_id"]))]
    noise: list[CohortRequest] = []
    if cohort_with_vars and n_sim_pairs > 0:
        chosen = [cohort_with_vars[rng.randrange(len(cohort_with_vars))]
                  for _ in range(n_sim_pairs)] \
            if len(cohort_with_vars) < n_sim_pairs else rng.sample(cohort_with_vars, n_sim_pairs)
        for k, d in enumerate(chosen):
            recs = paraphrases[str(d["doc_id"])]
            rec = recs[rng.randrange(len(recs))]
            pid = f"noise_sim{k:03d}"
            ra = _mk(f"{pid}_a", d, d["question"], "noise", "similar", pid)
            rb = _mk(f"{pid}_b", d, rec["text"], "noise", "similar", pid)
            rb.gen_meta.update({"source": "paraphrase",
                                "template_version": rec["gen_meta"]["template_version"],
                                "low_quality": rec["low_quality"]})
            noise.extend([ra, rb])
            pairs.append({"pair_id": pid, "mode": "mixed_noise", "label": "similar",
                          "request_id_a": ra.request_id, "request_id_b": rb.request_id,
                          "doc_id_a": str(d["doc_id"]), "doc_id_b": str(d["doc_id"])})
    n_indep = n_noise - len(noise)
    indep_pool = list(matched_pool)
    rng.shuffle(indep_pool)
    for k in range(min(n_indep, len(indep_pool))):
        d = indep_pool[k]
        noise.append(_mk(f"noise_ind{k:04d}", d, d["question"], "noise",
                         "dissimilar", None))
    rng.shuffle(noise)
    requests.extend(noise)

    for ts, req in enumerate(requests):
        req.arrival_ts = float(ts)

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for req in requests:
                f.write(json.dumps(req.to_dict(), ensure_ascii=False) + "\n")
    if pairs_path is not None:
        p = Path(pairs_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for pr in pairs:
                f.write(json.dumps(pr, ensure_ascii=False) + "\n")
    return {
        "n_sameq_diffdoc_pairs": sum(1 for pr in pairs if pr["mode"] == "sameq_diffdoc"),
        "n_noise": len(noise),
        "n_noise_similar_pairs": sum(1 for pr in pairs if pr["mode"] == "mixed_noise"),
        "doc_reuse_in_pairs": doc_reuse,
        "n_requests": len(requests),
    }
