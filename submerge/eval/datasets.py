"""评测数据模块（实验说明书 Sec. 4）：LongBench / RULER / WikiText-2。

职责仅限 CPU 侧：数据加载、prompt 构造、token 截断、指标计算。
GPU 推理由 eval/harness.py 负责，本模块不做任何 GPU 操作。

数据源：
1. LongBench 本地 jsonl（HF 缓存 datasets--zai-org--LongBench，可能部分缺失，
   缺失任务会被容忍并报告，见 available_longbench_tasks）。
2. RULER 自实现模板生成器（参照 RULER 论文任务定义，非官方逐字节复刻）。
3. WikiText-2 test split（离线 HF 缓存，需调用方设置 HF_HOME）。
"""
from __future__ import annotations

import difflib
import json
import random
import re
import string
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# LongBench：任务清单、官方 prompt 模板与 max_gen
# ---------------------------------------------------------------------------

#: 16 个英文任务（实验说明书 Sec. 4.2）
LONGBENCH_TASKS = [
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
    "gov_report", "qmsum", "multi_news", "triviaqa", "samsum",
    "passage_count", "passage_retrieval_en", "lcc", "repobench-p", "trec",
]

# 以下模板为官方 LongBench 配置的通行版本
# （THUDM/LongBench 仓库 config/dataset2prompt.json）。
# 注意：本机离线环境无法逐字节核对官方仓库，个别任务（trec 结尾、repobench-p
# 是否内嵌 {input}）以通行版本为准并在此标注；接入官方脚本复评时需复核。
_QA_TEMPLATE = (
    "Answer the question based on the given passages. Only give me the answer and do not "
    "output any other words.\n\nThe following are given passages.\n{context}\n\n"
    "Answer the question based on the given passages. Only give me the answer and do not "
    "output any other words.\n\nQuestion: {input}\nAnswer:"
)

DATASET2PROMPT = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. "
        "Answer the question asconcisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based "
        "on the story asconcisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as "
        "you can, using a single phrase or sentence if possible. If the question cannot be "
        "answered based on the information in the article, write \"unanswerable\". If the "
        "question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". "
        "Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on "
        "the above article as concisely as you can, using a single phrase or sentence if "
        "possible. If the question cannot be answered based on the information in the article, "
        "write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", "
        "or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following "
        "question based on the above text, only give me the answer and do not output any other "
        "words.\n\nQuestion: {input}\nAnswer:"
    ),
    "hotpotqa": _QA_TEMPLATE,
    "2wikimqa": _QA_TEMPLATE,
    "musique": _QA_TEMPLATE,
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary of the report."
        "\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:"
    ),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or instruction. "
        "Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer "
        "the query based on the above meeting transcript.\n\nQuery: {input}\nAnswer:"
    ),
    "multi_news": (
        "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n"
        "{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:"
    ),
    "triviaqa": (
        "Answer the question based on the given passages. Only give me the answer and do not "
        "output any other words.\n\nThe following are some passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not "
        "output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "samsum": (
        "Summarize the dialogue into a few short sentences. Do not try to answer questions in "
        "the dialogue.\n\nDialogue:\n{context}\n\nSummary:"
    ),
    "passage_count": (
        "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. "
        "Please carefully read these paragraphs and determine how many unique paragraphs there "
        "are after removing duplicates. In other words, how many non-repeated paragraphs are "
        "there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after "
        "removing duplicates. The output format should only contain the number, such as 15."
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which "
        "paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n"
        "{input}\n\nPlease enter the number of the paragraph that the abstract is from. "
        "The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\n"
        "The answer is: "
    ),
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    # repobench-p 通行版本在 {context} 后接 {input}（代码上下文的尾部）
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n",
    "trec": (
        "Please determine the type of the question below. Here are some examples of questions."
        "\n\n{context}\n{input}\nType:"
    ),
}

#: 官方 LongBench 配置的通行版本（THUDM/LongBench config/dataset2maxlen.json）。
#: 说明书未列出的 multifieldqa_en 取通行值 64。
DATASET2MAXLEN = {
    "narrativeqa": 32, "qasper": 32, "multifieldqa_en": 64,
    "hotpotqa": 32, "2wikimqa": 32, "musique": 32,
    "gov_report": 512, "qmsum": 512, "multi_news": 512, "samsum": 512,
    "triviaqa": 32, "passage_count": 32, "passage_retrieval_en": 32,
    "lcc": 64, "repobench-p": 64, "trec": 64,
}

_QA_F1_TASKS = {"narrativeqa", "qasper", "multifieldqa_en", "hotpotqa",
                "2wikimqa", "musique", "triviaqa"}
_ROUGE_TASKS = {"gov_report", "qmsum", "multi_news", "samsum"}
_EM_TASKS = {"passage_count", "passage_retrieval_en"}
_CODE_TASKS = {"lcc", "repobench-p"}
_CLASSIFICATION_TASKS = {"trec"}

# 默认数据根：HF 缓存目录下的 zai-org/LongBench 快照
_DEFAULT_HF_HOME = Path("data/hf_cache")
_LONGBENCH_HUB_DIR = "datasets--zai-org--LongBench"


# ---------------------------------------------------------------------------
# tokenizer 适配与中间截断
# ---------------------------------------------------------------------------

def _encode(tokenizer, text: str) -> list:
    """适配 transformers tokenizer 与简易测试 tokenizer（如空白分词）。"""
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def _decode(tokenizer, ids: list) -> str:
    try:
        return tokenizer.decode(ids, skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(ids)


def middle_truncate(prompt: str, tokenizer, max_tokens: int) -> dict:
    """对超长 prompt 做"中间截断"：保留首 1/2 与尾 1/2 的 token。

    返回 dict：prompt（截断后文本）、truncated、orig_len、kept_len（token 数）。
    """
    ids = _encode(tokenizer, prompt)
    orig_len = len(ids)
    if orig_len <= max_tokens:
        return {"prompt": prompt, "truncated": False,
                "orig_len": orig_len, "kept_len": orig_len}
    head = max_tokens // 2
    tail = max_tokens - head
    kept = ids[:head] + ids[orig_len - tail:]
    return {"prompt": _decode(tokenizer, kept), "truncated": True,
            "orig_len": orig_len, "kept_len": len(kept)}


# ---------------------------------------------------------------------------
# LongBench 加载
# ---------------------------------------------------------------------------

def _longbench_snapshot_dirs(hf_home: str | Path | None) -> list[Path]:
    root = Path(hf_home) if hf_home else _DEFAULT_HF_HOME
    hub = root / "hub" / _LONGBENCH_HUB_DIR / "snapshots"
    if not hub.is_dir():
        return []
    return sorted(p for p in hub.iterdir() if p.is_dir())


def _find_longbench_files(hf_home: str | Path | None) -> dict[str, Path]:
    """在快照目录下定位各任务的 jsonl（兼容 data/*.jsonl 与任意嵌套布局）。"""
    found: dict[str, Path] = {}
    for snap in _longbench_snapshot_dirs(hf_home):
        for p in sorted(snap.rglob("*.jsonl")):
            found.setdefault(p.stem, p)
    return found


def _find_longbench_zips(hf_home: str | Path | None) -> list[Path]:
    """定位快照目录下的 data.zip（zai-org/LongBench 的 HF 分发形式）。"""
    zips: list[Path] = []
    for snap in _longbench_snapshot_dirs(hf_home):
        zips.extend(sorted(snap.rglob("*.zip")))
    return zips


def _iter_longbench_lines(task: str, hf_home: str | Path | None):
    """逐行产出某任务的原始 JSON dict；文件缺失时产出空迭代。"""
    files = _find_longbench_files(hf_home)
    if task in files:
        with open(files[task], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    # 回退：尝试从 data.zip 中读取（HF 分发为 data.zip，内含 data/<task>.jsonl）
    for zpath in _find_longbench_zips(hf_home):
        with zipfile.ZipFile(zpath) as zf:
            for name in zf.namelist():
                if Path(name).stem == task and name.endswith(".jsonl"):
                    with zf.open(name) as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                yield json.loads(line)
                    return


def available_longbench_tasks(hf_home: str | Path | None = None) -> list[str]:
    """报告本地实际可用的 LongBench 任务清单（jsonl 或 data.zip 中存在的）。"""
    tasks = set(_find_longbench_files(hf_home))
    for zpath in _find_longbench_zips(hf_home):
        with zipfile.ZipFile(zpath) as zf:
            for name in zf.namelist():
                if name.endswith(".jsonl"):
                    tasks.add(Path(name).stem)
    return sorted(tasks)


def load_longbench(tasks: list[str] | None = None, max_tokens: int = 16000,
                   tokenizer=None, hf_home: str | Path | None = None) -> list[dict]:
    """加载 LongBench 本地 jsonl 并构造官方模板 prompt。

    参数：
        tasks: 任务名子集；None 表示 16 个英文任务全集。缺失的任务会被跳过
            并以 warnings.warn 报告（数据可能仍在下载）。
        max_tokens: prompt token 上限，超过时做中间截断（保留首/尾各半）。
        tokenizer: 为 None 时不截断，仅按字符数记录长度（orig_len/kept_len
            此时是字符数估算，非 token 数）。
        hf_home: HF 缓存根目录；None 用默认 data/hf_cache。

    每样本 dict 字段：sample_id（f"{task}_{行号}"）、task、prompt、answers、
    max_gen、all_classes、_id、truncated、orig_len、kept_len。
    """
    wanted = list(tasks) if tasks is not None else list(LONGBENCH_TASKS)
    available = set(available_longbench_tasks(hf_home))
    missing = [t for t in wanted if t not in available]
    if missing:
        warnings.warn(f"LongBench 任务数据缺失，已跳过: {missing}"
                      f"（可用: {sorted(available & set(wanted))}）")
    samples: list[dict] = []
    for task in wanted:
        if task not in available:
            continue
        template = DATASET2PROMPT[task]
        for i, raw in enumerate(_iter_longbench_lines(task, hf_home)):
            prompt = template.format(context=raw["context"], input=raw["input"])
            sample = {
                "sample_id": f"{task}_{i}",
                "task": task,
                "prompt": prompt,
                "answers": [str(a) for a in raw.get("answers", [])],
                "max_gen": DATASET2MAXLEN[task],
                "all_classes": raw.get("all_classes"),
                "_id": raw.get("_id"),
            }
            if tokenizer is not None:
                sample.update(middle_truncate(prompt, tokenizer, max_tokens))
            else:
                n_chars = len(prompt)
                sample.update({"truncated": False, "orig_len": n_chars,
                               "kept_len": n_chars})
            samples.append(sample)
    return samples


# ---------------------------------------------------------------------------
# LongBench 官方指标
# ---------------------------------------------------------------------------

def _normalize_answer(s: str) -> str:
    """LongBench 官方 normalize_answer：小写、去标点、去冠词、规整空白。"""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def _qa_f1_single(prediction: str, ground_truth: str) -> float:
    """LongBench 官方 qa_f1_score：normalize 后 token 级 F1。"""
    pred_tokens = _normalize_answer(prediction).split()
    gt_tokens = _normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0 or not pred_tokens or not gt_tokens:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def _rouge_l_single(prediction: str, ground_truth: str) -> float:
    """LongBench 官方 rouge_score：rouge 库 rouge-l 的 f 值。"""
    from rouge import Rouge  # 惰性导入：仅摘要类任务需要

    rouge = Rouge()
    if not prediction.strip() or not ground_truth.strip():
        return 0.0
    return rouge.get_scores(prediction, ground_truth)[0]["rouge-l"]["f"]


def _edit_sim_single(prediction: str, ground_truth: str) -> float:
    """LongBench 官方 code_sim_score：1 - 归一化编辑距离（SequenceMatcher.ratio）。"""
    return difflib.SequenceMatcher(None, prediction, ground_truth).ratio()


def _classification_single(prediction: str, ground_truth: str,
                           all_classes: list[str] | None) -> float:
    """分类得分：normalize 后的 prediction 中命中正确类别则为 1。

    按官方 classification_score 的通行口径：在 all_classes 中检查哪些类别
    出现于 normalize 后的 prediction，正确类别（answers[0]）命中即得 1 分。
    """
    norm_pred = _normalize_answer(prediction)
    correct = _normalize_answer(str(ground_truth))
    candidates = [_normalize_answer(str(c)) for c in all_classes] if all_classes else [correct]
    present = [c for c in candidates if c and c in norm_pred]
    return 1.0 if correct in present else 0.0


def score_longbench(task: str, prediction: str, answers: list[str],
                    all_classes: list[str] | None = None) -> float:
    """LongBench 官方指标分发：对多个 answers 取 max。

    - QA 类（narrativeqa/qasper/multifieldqa_en/hotpotqa/2wikimqa/musique/
      triviaqa）：normalize 后 token 级 F1；
    - 摘要类（gov_report/qmsum/multi_news/samsum）：Rouge-L f × 100（官方口径）；
    - passage_count / passage_retrieval_en：normalize 后精确匹配（EM）。
      注：说明书口径为 EM；THUDM/LongBench 官方仓库对这两个任务另有按数字
      命中率的实现（count_score/retrieval_score），如需与官方排行榜对齐应换用；
    - lcc / repobench-p：编辑相似度（SequenceMatcher.ratio）；
    - trec：分类命中（见 _classification_single）。
    """
    answers = [str(a) for a in (answers or [])]
    if not answers:
        return 0.0
    if task in _QA_F1_TASKS:
        return max(_qa_f1_single(prediction, a) for a in answers)
    if task in _ROUGE_TASKS:
        return 100.0 * max(_rouge_l_single(prediction, a) for a in answers)
    if task in _EM_TASKS:
        norm_pred = _normalize_answer(prediction)
        return max(1.0 if _normalize_answer(a) == norm_pred else 0.0 for a in answers)
    if task in _CODE_TASKS:
        return max(_edit_sim_single(prediction, a) for a in answers)
    if task in _CLASSIFICATION_TASKS:
        return _classification_single(prediction, answers[0], all_classes)
    raise ValueError(f"未知 LongBench 任务: {task}")


# ---------------------------------------------------------------------------
# RULER 自实现模板生成器
# ---------------------------------------------------------------------------

#: RULER 通行任务集（13 个子任务）
RULER_TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
]

_CITIES = ["Boston", "Denver", "Austin", "Seattle", "Chicago", "Portland",
           "Atlanta", "Miami", "Dallas", "Phoenix", "Toronto", "Vienna"]
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_NAMES = ["Alice", "Brian", "Carla", "David", "Emma", "Frank", "Grace", "Henry"]
_COLORS = ["red", "blue", "green", "amber", "silver", "ivory", "scarlet", "teal"]
_ANIMALS = ["falcon", "otter", "badger", "heron", "lynx", "crane", "beaver", "fox"]
_OBJECTS = ["lantern", "notebook", "compass", "kettle", "umbrella", "telescope", "violin"]
_MAGIC_WORDS = ["firefly", "thunder", "harvest", "crystal", "meadow", "ember",
                "willow", "falcon", "quartz", "timber", "aurora", "cinder",
                "breeze", "cobalt", "dagger", "eclipse"]
_COUNTRIES = ["France", "Japan", "Brazil", "Canada", "Egypt", "Norway",
              "Kenya", "Spain", "India", "Chile", "Sweden", "Turkey"]
_CAPITALS = ["Paris", "Tokyo", "Brasilia", "Ottawa", "Cairo", "Oslo",
             "Nairobi", "Madrid", "New Delhi", "Santiago", "Stockholm", "Ankara"]
# cwe/fwe 用词池：填充词与特殊词严格分离，避免频率统计被污染
_CWE_FILLER = ["xylophone", "quiver", "juniper", "zephyr", "wicker", "plover",
               "gossamer", "halcyon", "igneous", "juxtapose", "kelp", "lichen",
               "myrrh", "nadir", "obsidian", "penumbra", "quasar", "ricochet",
               "sirocco", "tundra", "umber", "vellum", "whetstone", "yonder"]
_CWE_SPECIAL = ["anchor", "beacon", "castle", "dolphin", "engine", "forest",
                "garden", "harbor", "island", "jungle", "kingdom", "lagoon",
                "marble", "nectar", "orchard", "palace", "quarry", "river",
                "summit", "temple", "utensil", "valley", "window", "yellow",
                "zeppelin", "bronze", "copper", "desert", "empire", "fountain",
                "glacier", "horizon"]

_FILLER_TEMPLATES = [
    "The {city} conference ended on a {weekday} afternoon.",
    "A {color} {animal} was spotted near the {city} harbor early in the morning.",
    "{name} bought a {object} at the weekend market in {city}.",
    "The museum in {city} displays a {color} painting of a {animal}.",
    "{name} wrote a long letter about the {weekday} meeting and the {object}.",
    "Every {weekday}, the {city} library hosts a reading club for children.",
    "A {animal} crossed the quiet road while {name} waited for the bus.",
    "The old bridge near {city} was repaired after the storm last {weekday}.",
    "{name} keeps a {color} {object} on the desk as a souvenir from {city}.",
    "Farmers outside {city} harvested wheat before the {weekday} rain arrived.",
]


def _filler_sentence(rng: random.Random) -> str:
    t = rng.choice(_FILLER_TEMPLATES)
    return t.format(city=rng.choice(_CITIES), weekday=rng.choice(_WEEKDAYS),
                    name=rng.choice(_NAMES), color=rng.choice(_COLORS),
                    animal=rng.choice(_ANIMALS), object=rng.choice(_OBJECTS))


def _digits(rng: random.Random, n: int = 7) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _uuid(rng: random.Random) -> str:
    hexs = lambda n: "".join(rng.choice("0123456789abcdef") for _ in range(n))
    return f"{hexs(8)}-{hexs(4)}-{hexs(4)}-{hexs(4)}-{hexs(12)}"


def _fit_to_seq_len(items: list[list], question: str, enc, seq_len: int,
                    rng: random.Random, filler_fn, tol: float = 0.05) -> str:
    """增删填充项使 prompt token 数落入 [seq_len*(1-tol), seq_len]。

    items 为 [is_needle, text] 列表；needle 项受保护不参与删除。
    新增填充追加在末尾（question 之前），不影响 needle 的相对位置。
    """
    def make():
        return "\n".join(t for _, t in items) + "\n\n" + question

    for _ in range(60):
        n = len(enc(make()))
        if n > seq_len:
            # 从尾部向前删除填充项
            for i in range(len(items) - 1, -1, -1):
                if not items[i][0]:
                    items.pop(i)
                    break
            else:
                break  # 全是 needle，无法再删
        elif n < seq_len * (1 - tol):
            need = seq_len - n
            batch = max(1, need // 12)  # 每句填充约 12 token，粗略估计
            items.extend([[False, filler_fn()] for _ in range(batch)])
        else:
            break
    return make()


def _make_niah_sample(task: str, rng: random.Random) -> dict:
    """构造一个 NIAH 样本，返回 (needles, question, answers)。"""
    words = rng.sample(_MAGIC_WORDS, 8)
    if task == "niah_single_1":
        num = _digits(rng)
        needles = [f"The special magic {words[0]} number is: {num}."]
        question = (f"What is the special magic {words[0]} number mentioned "
                    f"in the provided text?")
        answers = [num]
    elif task == "niah_single_2":
        uid = _uuid(rng)
        needles = [f"The special magic {words[0]} uuid is: {uid}."]
        question = (f"What is the special magic {words[0]} uuid mentioned "
                    f"in the provided text?")
        answers = [uid]
    elif task == "niah_single_3":
        num = _digits(rng)
        needles = [f"One of the special magic numbers for {words[0]} is: {num}."]
        question = (f"What is the special magic number for {words[0]} "
                    f"mentioned in the provided text?")
        answers = [num]
    elif task.startswith("niah_multikey_"):
        k = {"niah_multikey_1": 4, "niah_multikey_2": 6, "niah_multikey_3": 8}[task]
        keys, vals = words[:k], [_digits(rng) for _ in range(k)]
        needles = [f"The special magic {key} number is: {val}."
                   for key, val in zip(keys, vals)]
        qi = rng.randrange(k)
        question = (f"What is the special magic {keys[qi]} number mentioned "
                    f"in the provided text?")
        answers = [vals[qi]]
    elif task == "niah_multivalue":
        vals = [_digits(rng) for _ in range(4)]
        needles = [f"One of the special magic numbers for {words[0]} is: {v}."
                   for v in vals]
        question = (f"What are all the special magic numbers for {words[0]} "
                    f"mentioned in the provided text?")
        answers = list(vals)
    elif task == "niah_multiquery":
        k, m = 4, 2
        keys = words[:k]
        needles, answers = [], []
        for key in keys:
            for _ in range(m):
                v = _digits(rng)
                needles.append(f"One of the special magic numbers for {key} is: {v}.")
                answers.append(v)
        rng.shuffle(needles)
        question = ("What are all the special magic numbers for "
                    f"{', '.join(keys)} mentioned in the provided text?")
    else:
        raise ValueError(task)
    return {"needles": needles, "question": question, "answers": answers}


def _make_vt_sample(rng: random.Random) -> dict:
    """variable tracking：链式赋值，问链尾变量的值。"""
    k = rng.randint(4, 7)
    names = [f"x{i + 1}" for i in range(k)]
    value = _digits(rng, 5)
    lines = [f"VAR {names[0]} = {value}."]
    for i in range(1, k):
        lines.append(f"VAR {names[i]} = {names[i - 1]}.")
    question = f"What is the value of VAR {names[-1]}?"
    return {"needles": lines, "question": question, "answers": [value]}


def _make_word_extraction_sample(task: str, rng: random.Random,
                                 seq_len: int) -> dict:
    """cwe/fwe 简化版：随机词流中插入不同频率的特殊词，问出现次数最多的前 N 个。

    特殊词的每次出现都标记为 needle（受长度调整保护）。频率为严格递减等差
    数列，规模按 seq_len 预算（约 40%）自适应，保证任意 seq_len 下 top-N 唯一。
    fwe 相比 cwe 特殊词更多、更密集（模拟高频词提取）。
    """
    n_special = 10 if task == "cwe" else 20
    top_n = 3
    specials = rng.sample(_CWE_SPECIAL, n_special)
    budget = max(n_special * 3, int(seq_len * 0.4))
    gap = max(1, int(budget / (n_special ** 2)))
    base = max(2, int((budget - gap * n_special * (n_special - 1) / 2) / n_special))
    freqs = [base + gap * (n_special - 1 - i) for i in range(n_special)]
    needles = []
    for word, freq in zip(specials, freqs):
        needles.extend([word] * freq)
    answers = specials[:top_n]  # freqs 按 specials 顺序严格递减
    question = (f"What are the {top_n} most frequently appeared words in the "
                f"provided text?")
    return {"needles": needles, "question": question, "answers": answers}


def _make_qa_sample(task: str, rng: random.Random) -> dict:
    """qa_1：单事实问答；qa_2：两跳事实问答。"""
    idxs = rng.sample(range(len(_COUNTRIES)), 2)
    c1, c2 = _COUNTRIES[idxs[0]], _COUNTRIES[idxs[1]]
    cap1, cap2 = _CAPITALS[idxs[0]], _CAPITALS[idxs[1]]
    if task == "qa_1":
        needles = [f"The capital of {c1} is {cap1}."]
        question = f"What is the capital of {c1}?"
        answers = [cap1]
    else:
        needles = [f"The capital of {c1} is {cap1}.",
                   f"{cap1} and {cap2} are both located in the northern hemisphere "
                   f"according to the {c2} geographic survey."]
        question = (f"According to the {c2} geographic survey, the capital of {c1} "
                    f"and which other city are both located in the northern hemisphere?")
        answers = [cap2]
    return {"needles": needles, "question": question, "answers": answers}


def gen_ruler(seq_len: int, n_per_task: int = 100, seed: int = 42,
              tokenizer=None) -> list[dict]:
    """生成 RULER 风格评测样本（13 个子任务）。

    自实现模板，参照 RULER 论文任务定义，非官方逐字节复刻：
    干草堆由固定模板池程序化填充的书面英语句子组成（cwe/fwe 为随机词流），
    needle/事实句插入随机深度，prompt 目标 token 数为 seq_len（±5% 容差）。

    参数：
        seq_len: prompt 目标 token 数（4K 档 4096、8K 档 8192）。
        n_per_task: 每个子任务的样本数。
        seed: 全局随机种子（逐任务派生，保证可复现）。
        tokenizer: 用于 token 计数/截断；None 时用空白分词（测试用途）。

    每样本 dict：sample_id（如 "ruler4k_niah_single_1_0001"）、task、prompt、
    answers、max_gen=64。
    """
    enc = (lambda s: _encode(tokenizer, s)) if tokenizer is not None else (lambda s: s.split())
    tag = f"ruler{seq_len // 1024}k"
    samples: list[dict] = []
    for task in RULER_TASKS:
        # 逐任务独立可复现；str 种子走 sha512，与 PYTHONHASHSEED 无关
        rng = random.Random(f"{seed}:{task}")
        for i in range(n_per_task):
            if task.startswith("niah_"):
                spec = _make_niah_sample(task, rng)
                filler_fn = lambda: _filler_sentence(rng)
            elif task == "vt":
                spec = _make_vt_sample(rng)
                filler_fn = lambda: _filler_sentence(rng)
            elif task in ("cwe", "fwe"):
                spec = _make_word_extraction_sample(task, rng, seq_len)
                filler_fn = lambda: rng.choice(_CWE_FILLER)
            else:  # qa_1 / qa_2
                spec = _make_qa_sample(task, rng)
                filler_fn = lambda: _filler_sentence(rng)
            # 初始填充量粗估：每句约 12 token，多给 10%
            n_init = max(8, int(seq_len / 12 * 1.1))
            filler = [[False, filler_fn()] for _ in range(n_init)]
            # cwe/fwe 的特殊词出现需打乱散布；niah 逐句随机深度插入；
            # vt/qa 的 needle 有逻辑顺序，作为整块插入单个随机深度
            needles = [[True, t] for t in spec["needles"]]
            if task in ("cwe", "fwe"):
                items = filler + needles
                rng.shuffle(items)
            elif task.startswith("niah_"):
                items = list(filler)
                for nd in needles:
                    items.insert(rng.randint(0, len(items)), nd)
            else:
                items = list(filler)
                pos = rng.randint(0, len(items))
                items[pos:pos] = needles
            prompt = _fit_to_seq_len(items, spec["question"], enc, seq_len, rng, filler_fn)
            samples.append({
                "sample_id": f"{tag}_{task}_{i:04d}",
                "task": task,
                "prompt": prompt,
                "answers": spec["answers"],
                "max_gen": 64,
            })
    return samples


def score_ruler(prediction: str, answers: list[str]) -> float:
    """RULER 通行口径：所有 answer 串都出现在 prediction 中则为 1 否则 0。"""
    return 1.0 if all(str(a) in prediction for a in answers) else 0.0


# ---------------------------------------------------------------------------
# WikiText-2 PPL 数据
# ---------------------------------------------------------------------------

def load_wikitext_chunks(tokenizer, seq_len: int = 4096,
                         stride: int = 4096) -> list[torch.Tensor]:
    """从 HF 缓存离线加载 WikiText-2 test split 并切成定长 chunk。

    调用方须先设置环境变量 HF_HOME 指向含缓存的目录（如 data/hf_cache），
    本函数在离线模式（HF_HUB_OFFLINE=1 或无网络）下依赖本地缓存加载
    Salesforce/wikitext 的 wikitext-2-raw-v1 test split。

    流程：全部文本以 "\\n\\n" 拼接 → 整体编码 → 按 stride 滑动切窗，
    窗口长 seq_len，最后一个窗口可不足长。返回 [1, L] 的 token id 张量列表。
    """
    from datasets import load_dataset  # 惰性导入：模块导入不依赖 datasets

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = torch.tensor(_encode(tokenizer, text), dtype=torch.long)
    chunks: list[torch.Tensor] = []
    for begin in range(0, ids.numel(), stride):
        end = min(begin + seq_len, ids.numel())
        chunks.append(ids[begin:end].unsqueeze(0))
        if end == ids.numel():
            break
    return chunks
