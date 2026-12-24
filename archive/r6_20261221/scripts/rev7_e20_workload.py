#!/usr/bin/env python
"""E20 负载构造：生成"前缀相同"与"内容重叠但前缀不同"两类请求，供 rev7_prefix_oracle.py 使用。

背景：`submerge/workloads/cohort.py` 与 `hardmerge.py` 的模板都是"文档在前、问题在后"，
因此共享内容在 prompt 中构成**逐 token 相同前缀**，前缀缓存（RadixAttention）可以直接复用。
若只在这类负载上评估，SubMerge 的收益会与前缀复用混同。本脚本额外构造打破前缀的变体。

变体（同一文档、同一问题）：
  prefix   Doc + Q                      共享内容 = 完全相同前缀（现有布局，对照组）
  lead     不同长度引导段 + Doc + Q      前缀不同，文档完整且顺序不变
  shift    Doc 的不同偏移窗口 + Q        内容高度重叠，但没有任何长公共前缀
  shuffle  Doc 段落重排 + Q             内容完全重叠，token 顺序完全不同（最严格）

输出：JSONL，字段与 `rev7_prefix_oracle.py` 的 `_load_requests` 对齐（prompt/request_id），
并附 variant/source_doc_id/shared_with 供分组分析。

用法：
  python3 scripts/rev7_e20_workload.py --self_test
  python3 scripts/rev7_e20_workload.py --docs docs.jsonl --out results_rev7/e20_prefix/workload
    输入 docs.jsonl 每行：{"doc_id": "...", "text": "...", "question": "..."}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

TEMPLATE = ("Read the following document and answer the question using only that document. "
            "Give only the requested answer.\n\nDocument:\n{context}\n\nQuestion: {question}\nAnswer:")
LEADS = [
    "You are assisting with a reading task.",
    "You are assisting with a reading task. Work carefully and cite nothing outside the text.",
    "You are assisting with a reading task. The passage below was selected for this session. "
    "Read it once, then respond briefly and precisely to the final question.",
]


def build_prompt(context: str, question: str, lead: str = "") -> str:
    body = TEMPLATE.format(context=context, question=question)
    return f"{lead}\n\n{body}" if lead else body


def paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) < 3:  # 无空行时按句子聚块，保证 shuffle 有意义
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        size = max(1, len(sents) // 6)
        parts = [" ".join(sents[i:i + size]) for i in range(0, len(sents), size)]
    return parts


def shift_window(text: str, fraction: float) -> str:
    """取从 fraction 处开始的等长窗口（尾部不足则回绕），保持长度与原窗口可比。"""
    n = len(text)
    if n == 0:
        return text
    start = int(n * fraction)
    span = int(n * 0.75)
    if start + span <= n:
        return text[start:start + span]
    return text[start:] + " " + text[: max(0, start + span - n)]


def common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: str, b: str) -> float:
    sa, sb = word_set(a), word_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


QUESTION_VARIANTS = (
    "{q}",
    "Based on the document, {q_lower}",
    "{q} Respond in one sentence.",
    "Using only the passage above, {q_lower}",
)


def paraphrase_question(question: str, index: int) -> str:
    """表面改写：只改提问措辞，不动文档部分，用于构造"同前缀、不同请求"的对照对。"""
    template = QUESTION_VARIANTS[index % len(QUESTION_VARIANTS)]
    q_lower = question[:1].lower() + question[1:] if question else question
    return template.format(q=question, q_lower=q_lower)


def make_group(doc_id: str, text: str, question: str, seed: int = 42) -> list[dict]:
    """同一文档生成同前缀对照对 + 3 类 non-prefix 请求，两两可配对比较。

    prefix/prefix2 共享完整文档前缀（对应现有 cohort 的同文档不同改写成员）；
    lead/shift/shuffle 与 prefix 内容重叠但前缀不同。
    """
    rng = random.Random(seed)
    out = [{
        "request_id": f"{doc_id}__prefix",
        "prompt": build_prompt(text, question),
        "variant": "prefix",
        "source_doc_id": doc_id,
        "shared_with": f"{doc_id}__prefix2",
    }, {
        "request_id": f"{doc_id}__prefix2",
        "prompt": build_prompt(text, paraphrase_question(question, seed + 1)),
        "variant": "prefix2",
        "source_doc_id": doc_id,
        "shared_with": f"{doc_id}__prefix",
    }]

    lead = LEADS[rng.randrange(len(LEADS))]
    out.append({
        "request_id": f"{doc_id}__lead",
        "prompt": build_prompt(text, question, lead=lead),
        "variant": "lead",
        "source_doc_id": doc_id,
        "shared_with": f"{doc_id}__prefix",
    })

    base = build_prompt(text, question)
    shifted = build_prompt(shift_window(text, 0.25), question)
    out.append({
        "request_id": f"{doc_id}__shift",
        "prompt": shifted,
        "variant": "shift",
        "source_doc_id": doc_id,
        "shared_with": f"{doc_id}__prefix",
        "window_fraction": 0.25,
    })

    parts = paragraphs(text)
    shuffled = parts[:]
    rng.shuffle(shuffled)
    out.append({
        "request_id": f"{doc_id}__shuffle",
        "prompt": build_prompt("\n\n".join(shuffled), question),
        "variant": "shuffle",
        "source_doc_id": doc_id,
        "shared_with": f"{doc_id}__prefix",
        "paragraph_order": [hashlib.sha1(p.encode("utf8")).hexdigest()[:10] for p in shuffled],
    })
    assert base  # 保留对照构造，便于调试
    return out


def self_test() -> None:
    text = "\n\n".join(
        f"Paragraph {i} of the synthetic document discusses topic {i} in some detail, "
        f"with enough sentences to be split into separate blocks for reordering. "
        f"It mentions figures such as {100 + i} and places like City{i}." for i in range(12))
    group = make_group("doc0", text, "What is the main subject?", seed=1)
    by_variant = {g["variant"]: g for g in group}
    assert set(by_variant) == {"prefix", "prefix2", "lead", "shift", "shuffle"}
    base = by_variant["prefix"]["prompt"]

    # 对照：同一 prefix 变体与自身完全同前缀
    assert common_prefix_chars(base, base) == len(base)

    # prefix2：同文档、改写提问，必须保留长公共前缀（前缀缓存可复用的情形）
    p2 = by_variant["prefix2"]["prompt"]
    shared = common_prefix_chars(base, p2)
    assert shared > 0.5 * len(base), shared / len(base)
    assert base != p2

    # lead：公共前缀应远短于全文，但文档内容完整保留
    lead = by_variant["lead"]["prompt"]
    assert common_prefix_chars(base, lead) < 0.05 * len(base)
    assert jaccard(base, lead) > 0.9

    # shuffle：词集合完全一致，顺序不同
    shuf = by_variant["shuffle"]["prompt"]
    assert shuf != base, "shuffle variant must differ from the original prompt"
    assert word_set(base) == word_set(shuf)
    assert common_prefix_chars(base, shuf) < 0.2 * len(base)

    # shift：窗口不同导致公共前缀短，但内容仍显著重叠
    shift = by_variant["shift"]["prompt"]
    assert shift != base, "shift variant must differ from the original prompt"
    assert common_prefix_chars(base, shift) < 0.2 * len(base)
    assert jaccard(base, shift) > 0.5

    # 关键判别：prefix 对与三类 non-prefix 对的"前缀复用可得性"必须可分
    for variant in ("lead", "shift", "shuffle"):
        other = by_variant[variant]["prompt"]
        prefix_frac = common_prefix_chars(base, other) / max(1, min(len(base), len(other)))
        assert prefix_frac < 0.25, (variant, prefix_frac)
    print("self_test ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=None, help="JSONL: doc_id/text/question")
    ap.add_argument("--out", default="results_rev7/e20_prefix/workload")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.docs:
        raise SystemExit("--docs is required unless --self_test")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups, rows = 0, 0
    with (out_dir / "requests.jsonl").open("w", encoding="utf8") as fh:
        for line in Path(args.docs).open(encoding="utf8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            doc_id = str(rec.get("doc_id") or rec.get("id") or f"doc{groups:04d}")
            group = make_group(doc_id, rec["text"], rec.get("question") or
                               "What is the document about?", seed=args.seed + groups)
            for g in group:
                fh.write(json.dumps(g, ensure_ascii=False) + "\n")
                rows += 1
            groups += 1
    summary = {"n_docs": groups, "n_requests": rows,
               "variants": ["prefix", "lead", "shift", "shuffle"],
               "seed": args.seed,
               "usage": ("python3 scripts/rev7_prefix_oracle.py --workload "
                         f"{out_dir}/requests.jsonl --arms full,compress,prefix,prefix_merge "
                         "--fill_pool --out results_rev7/e20_prefix/run"),
               "note": "prefix 变体复现现有负载布局；lead/shift/shuffle 打破逐 token 相同前缀，"
                       "用于分离前缀缓存收益与子空间合并收益。"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
