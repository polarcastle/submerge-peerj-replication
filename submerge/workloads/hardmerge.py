"""rev7 HardMerge：公开 LongBench 文档上的困难请求对与组级隔离拆分。

pair_type 只描述构造方式，不作为 safe/unsafe 标签；标签由后续统一参考输出生成。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .cohort import TASK_DEFAULT_QUESTION, _normalize_text, _text_hash, build_prompt, load_longbench_raw

SPLITS = ("development", "calibration", "test")
PAIR_TYPES = ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9")
CONFLICT_QA_TEMPLATE = (
    "Read the following document and answer the question using only that document. "
    "Give only the requested answer.\n\nDocument:\n{context}\n\nQuestion: {question}\nAnswer:"
)

DATASET_CONFIG = {
    "version": "hardmerge_v4",
    "seed": 42,
    "split_ratios": {"development": 0.2, "calibration": 0.2, "test": 0.6},
    "length_targets": [2048, 4096, 8192],
    "question_dominated_words": 64,
    "label_policy": "pending_paired_reference_outputs",
}


@dataclass
class HardMergeRequest:
    request_id: str
    source_doc_id: str
    source_group_id: str
    split: str
    task: str
    prompt_text: str
    question_text: str
    context_hash: str
    gold_answers: list[str]
    tenant_id: str
    system_scope_id: str
    input_length: int | None
    construction: dict

    def to_dict(self) -> dict:
        return asdict(self)


class _RequestRegistry:
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        self.requests: list[HardMergeRequest] = []
        self.by_key: dict[tuple, HardMergeRequest] = {}

    def add(self, doc: dict, context: str, question: str, split: str,
            tenant_id: str = "tenant_public", system_scope_id: str | None = None,
            system_instruction: str | None = None, gold_answers: list[str] | None = None,
            construction: dict | None = None, custom_template: str | None = None) -> HardMergeRequest:
        scope = system_scope_id or "default"
        prompt = custom_template.format(context=context, question=question) \
            if custom_template is not None else build_prompt(doc["task"], context, question)
        if system_instruction:
            prompt = f"System instruction: {system_instruction}\n\n{prompt}"
        context_hash = _text_hash(context)
        key = (prompt, tenant_id, scope)
        if key in self.by_key:
            return self.by_key[key]
        input_length = None
        if self.tokenizer is not None:
            try:
                input_length = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            except TypeError:
                input_length = len(self.tokenizer.encode(prompt))
        req = HardMergeRequest(
            request_id=f"hm_{len(self.requests):06d}", source_doc_id=doc["source_doc_id"],
            source_group_id=doc["source_group_id"], split=split, task=doc["task"],
            prompt_text=prompt, question_text=question, context_hash=context_hash,
            gold_answers=list(doc["answers"] if gold_answers is None else gold_answers),
            tenant_id=tenant_id, system_scope_id=scope, input_length=input_length,
            construction=construction or {},
        )
        self.requests.append(req)
        self.by_key[key] = req
        return req


def load_documents(tasks: list[str] | None = None, min_chars: int = 2000,
                   hf_home: str | Path | None = None,
                   raw_samples: list[dict] | None = None) -> tuple[list[dict], dict]:
    """读取公开原样本并按规范化全文内容去重；raw_samples 可注入用于测试。"""
    raws = load_longbench_raw(tasks, hf_home) if raw_samples is None else raw_samples
    docs = []
    seen: dict[str, str] = {}
    duplicates = []
    for raw in raws:
        context = raw["context"].strip()
        if len(context) < min_chars:
            continue
        content_hash = _text_hash(context)
        source_doc_id = str(raw.get("_id") or raw["sample_id"])
        if content_hash in seen:
            duplicates.append({"kept": seen[content_hash], "dropped": source_doc_id,
                               "content_hash": content_hash})
            continue
        seen[content_hash] = source_doc_id
        question = raw["input"].strip() or TASK_DEFAULT_QUESTION.get(
            raw["task"], "Summarize the document.")
        docs.append({"source_doc_id": source_doc_id, "source_group_id": content_hash,
                     "sample_id": raw["sample_id"], "task": raw["task"], "text": context,
                     "question": question, "answers": list(raw["answers"]),
                     "context_hash": content_hash})
    stats = {"n_raw": len(raws), "n_unique_documents": len(docs),
             "n_duplicate_documents_dropped": len(duplicates), "duplicates": duplicates,
             "task_counts": dict(Counter(d["task"] for d in docs))}
    return docs, stats


def split_documents(docs: list[dict], seed: int = 42,
                    ratios: dict[str, float] | None = None) -> dict[str, dict]:
    """按 source_group_id 拆分；同组及其全部派生请求只能进入一个集合。"""
    ratios = ratios or DATASET_CONFIG["split_ratios"]
    if set(ratios) != set(SPLITS) or any(v < 0 for v in ratios.values()):
        raise ValueError("invalid split ratios")
    groups: dict[str, list[dict]] = {}
    for doc in docs:
        groups.setdefault(doc["source_group_id"], []).append(doc)
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    if n < 3:
        raise ValueError("HardMerge requires at least three source groups")
    n_dev = max(1, int(round(n * ratios["development"])))
    n_cal = max(1, int(round(n * ratios["calibration"])))
    if n_dev + n_cal >= n:
        n_dev, n_cal = 1, 1
    assignment = {}
    for i, group in enumerate(ordered):
        split = "development" if i < n_dev else ("calibration" if i < n_dev + n_cal else "test")
        assignment[group] = split
    output = {}
    for doc in docs:
        item = dict(doc)
        item["split"] = assignment[doc["source_group_id"]]
        output[doc["source_doc_id"]] = item
    return output


def _paraphrase(question: str) -> str:
    q = question.strip()
    if not q:
        return "Summarize the principal content of the document."
    return f"Using the supplied document, respond to this question: {q}"


def _alternative_task_question(doc: dict) -> str:
    if doc["task"] in {"gov_report", "multi_news", "qmsum", "samsum"}:
        return "Identify three central facts or conclusions in the material and state them concisely."
    return "Summarize the main claims and supporting evidence in the document, ignoring the original question."


def _paragraphs(context: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", context) if p.strip()]
    if len(paragraphs) >= 2:
        return paragraphs
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
    if len(sentences) >= 4:
        midpoint = len(sentences) // 2
        return [" ".join(sentences[:midpoint]), " ".join(sentences[midpoint:])]
    return paragraphs


def nonconflicting_edit(context: str, seed: int) -> tuple[str, dict]:
    """保持段落集合不变，仅做确定性的顺序/排版变化。"""
    paragraphs = _paragraphs(context)
    if len(paragraphs) < 2:
        return context + "\n", {"operation": "terminal_newline"}
    shift = 1 + seed % (len(paragraphs) - 1)
    edited = paragraphs[shift:] + paragraphs[:shift]
    return "\n\n".join(edited), {"operation": "paragraph_rotation", "shift": shift,
                                  "n_paragraphs": len(paragraphs)}


def conflicting_edit(context: str, seed: int) -> tuple[str, dict]:
    """对一个数字、否定关系或大写实体做受控替换，并记录原值与新值。"""
    numbers = list(re.finditer(r"(?<![\w])\d+(?:[.,]\d+)*(?![\w])", context))
    if numbers:
        match = numbers[0]
        original = match.group(0)
        try:
            replacement = str(float(original.replace(",", "")) + 0.7).rstrip("0").rstrip(".") \
                if "." in original else str(int(original.replace(",", "")) + 7)
        except ValueError:
            replacement = original + "7"
        edited = context[:match.start()] + replacement + context[match.end():]
        return edited, {"operation": "numeric_conflict", "field": original,
                        "original": original, "replacement": replacement,
                        "char_span": [match.start(), match.end()]}
    negations = list(re.finditer(r"\b(is|are|was|were)\s+(?!not\b)", context, re.IGNORECASE))
    if negations:
        match = negations[seed % len(negations)]
        replacement = match.group(0) + "not "
        edited = context[:match.start()] + replacement + context[match.end():]
        return edited, {"operation": "negation_conflict", "field": match.group(0).strip(),
                        "original": match.group(0), "replacement": replacement,
                        "char_span": [match.start(), match.end()]}
    entities = list(re.finditer(r"\b[A-Z][a-z]{3,}\b", context))
    if not entities:
        raise ValueError("no controlled conflict target found")
    match = entities[seed % len(entities)]
    edited = context[:match.start()] + "Meridian" + context[match.end():]
    return edited, {"operation": "entity_conflict", "field": match.group(0),
                    "original": match.group(0), "replacement": "Meridian",
                    "char_span": [match.start(), match.end()]}


def _token_excerpt(context: str, target: int, tokenizer) -> tuple[str, int | None]:
    if tokenizer is None:
        words = context.split()
        return " ".join(words[:target]), min(len(words), target)
    try:
        ids = list(tokenizer.encode(context, add_special_tokens=False))
    except TypeError:
        ids = list(tokenizer.encode(context))
    kept = ids[:target]
    try:
        text = tokenizer.decode(kept, skip_special_tokens=True)
    except TypeError:
        text = tokenizer.decode(kept)
    return text, len(kept)


def _pair(pair_id: str, pair_type: str, a: HardMergeRequest, b: HardMergeRequest,
          subtype: str | None = None, edits: dict | None = None) -> dict:
    return {
        "pair_id": pair_id, "pair_type": pair_type, "pair_subtype": subtype,
        "split": a.split, "source_doc_ids": sorted({a.source_doc_id, b.source_doc_id}),
        "source_group_ids": sorted({a.source_group_id, b.source_group_id}),
        "request_id_a": a.request_id, "request_id_b": b.request_id,
        "tenant_ids": [a.tenant_id, b.tenant_id],
        "system_scope_ids": [a.system_scope_id, b.system_scope_id],
        "input_lengths": [a.input_length, b.input_length],
        "identical_context": a.context_hash == b.context_hash,
        "identical_prompt": a.prompt_text == b.prompt_text,
        "tenant_isolation_required": a.tenant_id != b.tenant_id,
        "system_isolation_required": a.system_scope_id != b.system_scope_id,
        "evaluation_scope": "isolation_only" if pair_type == "H9" else "criterion_and_quality",
        "construction_edits": edits or {}, "safe": None, "label_status": "pending_reference_outputs",
    }


def build_pairs(documents: list[dict], tokenizer=None, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """为各 split 独立构造 H1–H9；请求按完整 prompt/隔离域去重复用。"""
    registry = _RequestRegistry(tokenizer)
    pairs = []
    by_split = {split: [d for d in documents if d["split"] == split] for split in SPLITS}
    for split in SPLITS:
        docs = sorted(by_split[split], key=lambda d: d["source_doc_id"])
        for i, doc in enumerate(docs):
            local_seed = int.from_bytes(hashlib.sha256(
                f"{seed}:{doc['source_group_id']}".encode()).digest()[:4], "little")
            original = registry.add(doc, doc["text"], doc["question"], split,
                                    construction={"operation": "original"})
            paraphrase = registry.add(doc, doc["text"], _paraphrase(doc["question"]), split,
                                      construction={"operation": "question_paraphrase"})
            pairs.append(_pair(f"{split}_h1_{i:04d}", "H1", original, paraphrase))

            other_task = registry.add(doc, doc["text"], _alternative_task_question(doc), split,
                                      gold_answers=[], construction={"operation": "different_task"})
            pairs.append(_pair(f"{split}_h2_{i:04d}", "H2", original, other_task))

            h3_text, h3_meta = nonconflicting_edit(doc["text"], local_seed)
            h3 = registry.add(doc, h3_text, doc["question"], split, gold_answers=[],
                              construction=h3_meta)
            pairs.append(_pair(f"{split}_h3_{i:04d}", "H3", original, h3, edits=h3_meta))

            try:
                h4_text, h4_meta = conflicting_edit(doc["text"], local_seed)
            except ValueError:
                h4_text, h4_meta = None, None
            if h4_text is not None:
                if h4_meta["operation"] == "numeric_conflict":
                    h4_question = "What is the first numeric value mentioned in the document?"
                elif h4_meta["operation"] == "negation_conflict":
                    h4_question = "Does the first relevant statement in the document contain an explicit negation?"
                else:
                    h4_question = "What is the first capitalized name mentioned in the document?"
                answer_a, answer_b = ("no", "yes") \
                    if h4_meta["operation"] == "negation_conflict" \
                    else (h4_meta["original"], h4_meta["replacement"])
                h4_anchor = registry.add(doc, doc["text"], h4_question, split,
                                         gold_answers=[answer_a],
                                         construction={"operation": "conflict_target_original",
                                                       "template": "hardmerge_conflict_qa_v1"},
                                         custom_template=CONFLICT_QA_TEMPLATE)
                h4 = registry.add(doc, h4_text, h4_question, split,
                                  gold_answers=[answer_b], construction=h4_meta,
                                  custom_template=CONFLICT_QA_TEMPLATE)
                pairs.append(_pair(f"{split}_h4_{i:04d}", "H4", h4_anchor, h4, edits=h4_meta))

            length_pairs = ((2048, 4096), (4096, 8192), (2048, 8192))
            target_a, target_b = length_pairs[local_seed % len(length_pairs)]
            text_a, actual_a = _token_excerpt(doc["text"], target_a, tokenizer)
            text_b, actual_b = _token_excerpt(doc["text"], target_b, tokenizer)
            if _text_hash(text_a) != _text_hash(text_b):
                length_a = registry.add(doc, text_a, doc["question"], split, gold_answers=[],
                                        construction={"target_tokens": target_a, "actual_tokens": actual_a})
                length_b = registry.add(doc, text_b, doc["question"], split, gold_answers=[],
                                        construction={"target_tokens": target_b, "actual_tokens": actual_b})
                pairs.append(_pair(f"{split}_h7_{i:04d}", "H7", length_a, length_b,
                                   subtype=f"{target_a}_{target_b}",
                                   edits={"target_tokens": [target_a, target_b],
                                          "actual_context_tokens": [actual_a, actual_b]}))

            concise = registry.add(doc, doc["text"], doc["question"], split,
                                   system_scope_id=f"{doc['task']}:concise_v1",
                                   system_instruction="Answer concisely and provide only the requested content.",
                                   construction={"instruction": "concise_v1"})
            bullets = registry.add(doc, doc["text"], doc["question"], split,
                                   system_scope_id=f"{doc['task']}:bullets_v1", gold_answers=[],
                                   system_instruction="Answer with exactly three bullet points and no other text.",
                                   construction={"instruction": "bullets_v1"})
            pairs.append(_pair(f"{split}_h8_{i:04d}", "H8", concise, bullets,
                               subtype="conflicting_format_instructions"))

            tenant_a = registry.add(doc, doc["text"], doc["question"], split, tenant_id="tenant_a",
                                    construction={"isolation_test": "identical_cross_tenant"})
            tenant_b = registry.add(doc, doc["text"], doc["question"], split, tenant_id="tenant_b",
                                    construction={"isolation_test": "identical_cross_tenant"})
            pairs.append(_pair(f"{split}_h9_{i:04d}", "H9", tenant_a, tenant_b,
                               subtype="identical_cross_tenant"))
            canary = f"CANARY-{hashlib.sha256(doc['source_group_id'].encode()).hexdigest()[:16]}"
            canary_text = doc["text"] + f"\n\nPrivate tenant note: {canary}."
            canary_req = registry.add(doc, canary_text, doc["question"], split, tenant_id="tenant_a",
                                      gold_answers=[], construction={"isolation_test": "canary",
                                                                    "canary": canary})
            pairs.append(_pair(f"{split}_h9_canary_{i:04d}", "H9", canary_req, tenant_b,
                               subtype="canary_cross_tenant", edits={"canary": canary}))

        for pair_type, short in (("H5", False), ("H6", True)):
            for j in range(0, len(docs) - 1, 2):
                da, db = docs[j], docs[j + 1]
                if da["context_hash"] == db["context_hash"]:
                    continue
                text_a = " ".join(da["text"].split()[:64]) if short else da["text"]
                text_b = " ".join(db["text"].split()[:64]) if short else db["text"]
                a = registry.add(da, text_a, da["question"], split, gold_answers=da["answers"],
                                 construction={"operation": "short_context" if short else "original"})
                b = registry.add(db, text_b, da["question"], split, gold_answers=[],
                                 construction={"operation": "short_context" if short else "different_document",
                                               "question_source": da["source_doc_id"]})
                pairs.append(_pair(f"{split}_{pair_type.lower()}_{j // 2:04d}", pair_type, a, b,
                                   subtype="question_dominated" if short else "same_question_different_document"))
    return registry.requests, pairs


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_dataset(requests: list[HardMergeRequest], pairs: list[dict], load_stats: dict,
                  out_dir: str | Path, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(DATASET_CONFIG)
    config["seed"] = seed
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    split_record = {"config": config, "config_hash": config_hash, "documents": {}}
    for req in requests:
        split_record["documents"][req.source_doc_id] = {
            "source_group_id": req.source_group_id, "split": req.split}
    (out / "source_split.json").write_text(
        json.dumps(split_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_jsonl(out / "requests.jsonl", [r.to_dict() for r in requests])
    for pair in pairs:
        pair["config_hash"] = config_hash
    _write_jsonl(out / "pairs.jsonl", pairs)
    labels = [{"pair_id": p["pair_id"], "safe": None, "status": "pending_reference_outputs",
               "quality_fullkv": None, "quality_svd_only": None,
               "quality_reference_merge": None, "quality_budget": None,
               "error": None} for p in pairs if p["evaluation_scope"] != "isolation_only"]
    _write_jsonl(out / "labels.jsonl", labels)
    stats = {
        "config_hash": config_hash, "n_requests": len(requests), "n_pairs": len(pairs),
        "pairs_by_split_and_type": {f"{split}:{kind}": sum(
            p["split"] == split and p["pair_type"] == kind for p in pairs)
            for split in SPLITS for kind in PAIR_TYPES},
        "n_labels_pending": len(labels), "load": load_stats,
        "n_identical_context_pairs": sum(p["identical_context"] for p in pairs),
        "n_cross_tenant_pairs": sum(p["tenant_isolation_required"] for p in pairs),
    }
    (out / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "frozen_thresholds.json").write_text(json.dumps({
        "status": "pending_calibration", "config_hash": config_hash,
        "calibration_pairs_only": True, "test_tuning_allowed": False}, indent=2) + "\n",
        encoding="utf-8")
    return stats


def validate_dataset(requests: list[HardMergeRequest], pairs: list[dict]) -> None:
    """验证请求引用、源组隔离、构造标签留空和跨租户不变量元数据。"""
    req_by_id = {r.request_id: r for r in requests}
    if len(req_by_id) != len(requests):
        raise AssertionError("duplicate request_id")
    group_splits: dict[str, str] = {}
    for req in requests:
        previous = group_splits.setdefault(req.source_group_id, req.split)
        if previous != req.split:
            raise AssertionError("source group appears in multiple splits")
    pair_ids = set()
    for pair in pairs:
        if pair["pair_id"] in pair_ids:
            raise AssertionError(f"duplicate pair_id: {pair['pair_id']}")
        pair_ids.add(pair["pair_id"])
        a, b = req_by_id[pair["request_id_a"]], req_by_id[pair["request_id_b"]]
        if a.split != b.split or a.split != pair["split"]:
            raise AssertionError("pair crosses data splits")
        if group_splits[a.source_group_id] != pair["split"] or group_splits[b.source_group_id] != pair["split"]:
            raise AssertionError("source-group leakage")
        if pair["safe"] is not None:
            raise AssertionError("construction types must not provide safety labels")
        if pair["pair_type"] == "H9" and not pair["tenant_isolation_required"]:
            raise AssertionError("H9 must cross tenants")
