"""E8/E9 驱动脚本公共工具（增补手册 §5.2/§5.3）。

与 scripts/e7_common.py 刻意隔离（E7 脚本由另一代理并行编写中，避免运行时
耦合到可能被并行编辑的模块）；仅复用 submerge/ 包接口与
scripts/check_supplement.py（subprocess 调用）。
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WORKLOAD_PATH = "data/cohort/workload.jsonl"
WORKLOAD_E9_PATH = "data/cohort/workload_e9.jsonl"
E9_PAIRS_PATH = "results/e9_falsemerge/e9_pairs.jsonl"  # T10 冻结产物，只读

STOP_TOKEN_MIN_ID = 248044  # 任一特殊 token id 即停（与基座/T11 同口径）


def setup_env() -> None:
    os.environ.setdefault("HF_HOME", str((REPO_ROOT / "data/hf_cache").resolve()))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def run_supplement_checks() -> None:
    """每个 E8/E9 脚本启动序列：check_supplement --verify 等价断言。"""
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "check_supplement.py"),
                        "--verify"], capture_output=True, text=True)
    if r.stdout.strip():
        print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise SystemExit("check_supplement --verify 失败，中止")


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def append_jsonl(path: str | Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    print(f"[write] {p} ({len(rows)} rows)", flush=True)


def dump_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[write] {p}", flush=True)


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def token_f1(pred: str, ref: str) -> float:
    """与 scripts/e3_merge.py / e7_common 同口径的 token-F1（Counter 空白分词）。"""
    pt, rt = pred.split(), ref.split()
    if not pt or not rt:
        return 0.0
    n = sum((Counter(pt) & Counter(rt)).values())
    if n == 0:
        return 0.0
    p, r = n / len(pt), n / len(rt)
    return 2 * p * r / (p + r)


def load_cohort_workload(path: str = WORKLOAD_PATH):
    """加载 workload.jsonl 并按 cohort_id 重组（组内按 member_idx 排序）。

    返回 (cohorts, independents)；cohorts 为按 cohort_id 排序的嵌套列表。
    """
    reqs = load_jsonl(path)
    cohorts: dict[str, list] = {}
    indeps: list = []
    for r in reqs:
        if r.get("role") == "independent" or not r.get("cohort_id"):
            indeps.append(r)
        else:
            cohorts.setdefault(r["cohort_id"], []).append(r)
    out = [sorted(v, key=lambda x: x["member_idx"])
           for _, v in sorted(cohorts.items())]
    return out, indeps


def norm_score(task: str, score: float | None) -> float | None:
    """归一化到 [0,1] 尺度：Rouge 类任务官方口径为 ×100（gov_report 等）。"""
    if score is None:
        return None
    return score / 100.0 if task in ROUGE100_TASKS else score


#: 官方指标为 Rouge-L×100 的任务（0-100 尺度；±0.02 判据按 0-1 归一化后适用）
ROUGE100_TASKS = {"gov_report", "qmsum", "multi_news", "samsum"}
