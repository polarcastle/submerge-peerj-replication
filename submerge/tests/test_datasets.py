"""评测数据模块单元测试（CPU only）。

覆盖：LongBench 指标玩具样例、RULER 生成正确性、LongBench 本地加载
（数据缺失时 skip）、中间截断逻辑。
"""
import pytest

from submerge.eval.datasets import (
    LONGBENCH_TASKS, RULER_TASKS, available_longbench_tasks, gen_ruler,
    load_longbench, middle_truncate, score_longbench, score_ruler,
)


class WhitespaceTokenizer:
    """测试用空白分词 tokenizer：encode 返回 token 串列表，decode 用空格拼接。"""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


# ---------------------------------------------------------------------------
# LongBench 指标
# ---------------------------------------------------------------------------

def test_qa_f1_exact_match():
    assert score_longbench("hotpotqa", "the quick fox", ["quick fox"]) == 1.0


def test_qa_f1_partial_and_max_over_answers():
    # "cat dog" vs "cat bird"：precision=recall=0.5 → F1=0.5；对多 answers 取 max
    assert score_longbench("triviaqa", "cat dog", ["cat bird"]) == 0.5
    assert score_longbench("triviaqa", "x", ["y", "x"]) == 1.0


def test_rouge_score():
    # 官方口径：rouge-l f × 100，完全一致应为 100
    assert score_longbench("samsum", "a b c d", ["a b c d"]) == pytest.approx(100.0)
    # 部分重叠应严格介于 0 与 100
    s = score_longbench("gov_report", "a b x y", ["a b c d"])
    assert 0.0 < s < 100.0


def test_em_tasks():
    assert score_longbench("passage_count", "15", ["15"]) == 1.0
    assert score_longbench("passage_count", "16", ["15"]) == 0.0
    # normalize 后匹配（大小写/标点不敏感）
    assert score_longbench("passage_retrieval_en", "paragraph 3", ["Paragraph 3"]) == 1.0


def test_code_edit_similarity():
    assert score_longbench("lcc", "return x + 1", ["return x + 1"]) == 1.0
    s = score_longbench("repobench-p", "return x + 1", ["return x - 1"])
    assert 0.0 < s < 1.0


def test_classification_score():
    classes = ["DESC", "ENTY", "ABBR", "HUM"]
    assert score_longbench("trec", "The answer is ABBR.", ["ABBR"], classes) == 1.0
    assert score_longbench("trec", "I think it is ENTY.", ["ABBR"], classes) == 0.0


def test_unknown_task_raises():
    with pytest.raises(ValueError):
        score_longbench("not_a_task", "x", ["x"])


# ---------------------------------------------------------------------------
# RULER 生成器
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ruler_samples():
    return gen_ruler(seq_len=512, n_per_task=2, seed=42,
                     tokenizer=WhitespaceTokenizer())


def test_ruler_sample_count(ruler_samples):
    assert len(ruler_samples) == 2 * len(RULER_TASKS) == 26


def test_ruler_fields(ruler_samples):
    for s in ruler_samples:
        assert s["sample_id"].startswith(f"ruler0k_{s['task']}_")
        assert s["max_gen"] == 64
        assert s["prompt"] and s["answers"]


def test_ruler_niah_needle_in_prompt(ruler_samples):
    """NIAH/QA 类样本的答案串必须确实出现在 prompt 中。"""
    for s in ruler_samples:
        if s["task"].startswith(("niah_", "qa_")):
            for ans in s["answers"]:
                assert ans in s["prompt"], (s["sample_id"], ans)


def test_ruler_length_tolerance(ruler_samples):
    """prompt token 数（空白分词）应落在 seq_len 的 ±5% 内。"""
    for s in ruler_samples:
        n = len(s["prompt"].split())
        assert 512 * 0.95 <= n <= 512, (s["sample_id"], n)


def test_ruler_score(ruler_samples):
    for s in ruler_samples:
        # 拼接全部答案模拟完美预测
        assert score_ruler(" ".join(s["answers"]), s["answers"]) == 1.0
        assert score_ruler("completely wrong output", s["answers"]) == 0.0


def test_ruler_reproducible():
    a = gen_ruler(256, n_per_task=1, seed=7)
    b = gen_ruler(256, n_per_task=1, seed=7)
    assert [s["prompt"] for s in a] == [s["prompt"] for s in b]


# ---------------------------------------------------------------------------
# 中间截断
# ---------------------------------------------------------------------------

def test_middle_truncate_keeps_head_and_tail():
    tok = WhitespaceTokenizer()
    prompt = " ".join(str(i) for i in range(100))
    out = middle_truncate(prompt, tok, max_tokens=20)
    assert out["truncated"] is True
    assert out["orig_len"] == 100
    assert out["kept_len"] == 20
    tokens = out["prompt"].split()
    assert tokens[:10] == [str(i) for i in range(10)]   # 首 1/2
    assert tokens[10:] == [str(i) for i in range(90, 100)]  # 尾 1/2


def test_middle_truncate_noop_when_short():
    tok = WhitespaceTokenizer()
    out = middle_truncate("a b c", tok, max_tokens=10)
    assert out["truncated"] is False
    assert out["orig_len"] == out["kept_len"] == 3
    assert out["prompt"] == "a b c"


# ---------------------------------------------------------------------------
# LongBench 本地加载（数据缺失时 skip）
# ---------------------------------------------------------------------------

def test_longbench_load_local_if_available():
    available = [t for t in LONGBENCH_TASKS if t in available_longbench_tasks()]
    if not available:
        pytest.skip("本地无 LongBench jsonl 数据（可能仍在下载）")
    samples = load_longbench(tasks=available[:1], tokenizer=WhitespaceTokenizer(),
                             max_tokens=16000)
    assert samples, f"任务 {available[0]} 加载结果为空"
    s = samples[0]
    assert s["task"] == available[0]
    assert s["sample_id"] == f"{available[0]}_0"
    assert s["prompt"].strip(), "prompt 为空"
    assert isinstance(s["answers"], list) and s["answers"]
    assert s["max_gen"] > 0
    assert s["kept_len"] <= 16000
    assert "truncated" in s and "orig_len" in s


def test_longbench_missing_task_warns():
    with pytest.warns(UserWarning, match="缺失"):
        out = load_longbench(tasks=["__no_such_task__"])
    assert out == []
