#!/usr/bin/env python
"""相似提问负载构造（实验说明书 Sec. 4.4，后备路径：主题种子 + 受控改写合成）。

说明书 FAQ#5：LMSYS/WildChat 不可下载时，用"主题种子 + 受控改写"合成，
α 分档与 ≥200 请求要求不变，报告中注明合成路径。

设计（贴近方法目标场景：同一长文档上的相似提问，如客服/文档问答）：
  1. 背景文档：LongBench gov_report/qasper 的 context（2K–8K token）；
  2. 组内相似问题：模型对每个文档生成 1 个种子问题（QA_PROMPT），再用改写模板
     （temperature=0.7，固定种子）生成 5 个语义相同措辞不同的变体 → 组 m=2–6；
  3. 独立请求：不同文档 + 不同问题（互不相同主题）；
  4. 产出（问题生成一次，落盘复用）：
     data/workload_docs.jsonl     背景文档
     data/workload_groups.json    相似组 [{doc_id, questions:[...]}]
     data/workload_singles.json   独立问题 [{doc_id, question}]
  请求流组装（α 三档、≥200 请求、打乱固定种子）在 e3_merge.py 中据此完成并落盘
  data/workload_alpha{0,031,069}.jsonl。

用法: python scripts/build_workload.py [--n_group_docs 60] [--n_single_docs 160]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 数据已全部缓存，避免镜像 HEAD 重试风暴

import torch

from submerge.constants import MODEL_PATH, SEED

QA_PROMPT = (
    "Read the following document and ask one specific question that can be answered "
    "from the document. Output only the question, no explanation.\n\nDocument:\n{doc}"
)
REWRITE_PROMPT = (
    "Rewrite the following question into a new question with the same meaning but "
    "completely different wording, sentence structure, and phrasing. Do not change "
    "the intent or the answer. Do not add or remove constraints. Output only the "
    "rewritten question, no explanation.\nOriginal question: {q}"
)
REQUEST_TEMPLATE = (
    "Read the following document and answer the question. Only give me the answer "
    "and do not output any other words.\n\nDocument:\n{doc}\n\nQuestion: {q}\nAnswer:"
)


def load_background_docs(min_chars=6000, max_docs=260) -> list[str]:
    """LongBench gov_report/qasper context；不足时 WikiText-2 兜底（报告中注明）。"""
    docs: list[str] = []
    try:
        from submerge.eval.datasets import load_longbench
        for task in ("gov_report", "qasper", "multi_news", "qmsum"):
            for s in load_longbench(tasks=[task], tokenizer=None) or []:
                ctx = s.get("context") or ""
                if len(ctx) > min_chars:
                    docs.append(ctx)
    except Exception as e:  # noqa: BLE001
        print(f"[workload] LongBench docs unavailable: {e}")
    if len(docs) < 40:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        cur = ""
        for t in ds["text"]:
            cur += t + "\n"
            if len(cur) > 12000:
                docs.append(cur)
                cur = ""
            if len(docs) >= max_docs:
                break
        print("[workload] 背景文档含 WikiText-2 兜底（报告中注明）")
    return docs[:max_docs]


@torch.inference_mode()
def generate_texts(model, tok, prompts, max_new=80, temperature=0.7, seed=SEED):
    outs = []
    for i, p in enumerate(prompts):
        torch.manual_seed(seed + i)  # v5 generate 不再接受 generator kwarg，改用全局种子
        ids = tok.apply_chat_template([{"role": "user", "content": p}],
                                      add_generation_prompt=True, enable_thinking=False,
                                      tokenize=True, return_dict=True)["input_ids"]
        ids = torch.tensor([ids] if isinstance(ids[0], int) else ids).cuda()
        gen_kwargs = dict(max_new_tokens=max_new, do_sample=temperature > 0,
                          pad_token_id=tok.eos_token_id)
        if temperature > 0:
            gen_kwargs.update(temperature=temperature, top_p=0.9)
        out = model.generate(ids, **gen_kwargs)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        outs.append(text.split("\n")[0].strip().strip('"'))
        if (i + 1) % 20 == 0:
            print(f"[workload] gen {i+1}/{len(prompts)}")
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_group_docs", type=int, default=60)
    ap.add_argument("--n_single_docs", type=int, default=200)
    ap.add_argument("--n_rewrite", type=int, default=5)
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    docs = load_background_docs()
    need = args.n_group_docs + args.n_single_docs
    assert len(docs) >= min(need, 40), f"背景文档不足: {len(docs)}"
    print(f"[workload] docs={len(docs)}")
    with open(out_dir / "workload_docs.jsonl", "w") as f:
        for i, d in enumerate(docs):
            f.write(json.dumps({"doc_id": i, "text": d}, ensure_ascii=False) + "\n")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()

    # 1) 组种子问题（每文档 1 个，文档截 6K token 控制耗时）
    group_docs = docs[: args.n_group_docs]
    single_docs = docs[args.n_group_docs: args.n_group_docs + args.n_single_docs]
    seed_prompts = []
    for d in group_docs:
        ids_len = len(tok(d[:24000]).input_ids)  # 粗截字符，约 6K token
        seed_prompts.append(QA_PROMPT.format(doc=d[:24000]))
    seed_qs = generate_texts(model, tok, seed_prompts, max_new=60, temperature=0.7)
    # 2) 改写
    rw_prompts = [REWRITE_PROMPT.format(q=q) for q in seed_qs for _ in range(args.n_rewrite)]
    rws = generate_texts(model, tok, rw_prompts, max_new=80, temperature=0.7)
    groups = []
    for i, (doc, q) in enumerate(zip(group_docs, seed_qs)):
        variants = [r for r in rws[i * args.n_rewrite:(i + 1) * args.n_rewrite]
                    if len(r) > 15 and r.lower() != q.lower()]
        groups.append({"doc_id": i, "questions": [q] + variants})
    # 3) 独立问题（每文档 1 个）
    sg_prompts = [QA_PROMPT.format(doc=d[:24000]) for d in single_docs]
    sg_qs = generate_texts(model, tok, sg_prompts, max_new=60, temperature=0.7)
    singles = [{"doc_id": args.n_group_docs + i, "question": q}
               for i, q in enumerate(sg_qs) if len(q) > 15]

    json.dump(groups, open(out_dir / "workload_groups.json", "w"), ensure_ascii=False, indent=1)
    json.dump(singles, open(out_dir / "workload_singles.json", "w"), ensure_ascii=False, indent=1)
    print(f"[workload] groups={len(groups)} singles={len(singles)} -> {out_dir}")
    print("[workload] DONE")


if __name__ == "__main__":
    main()
