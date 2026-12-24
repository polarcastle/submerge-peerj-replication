"""增补实验前置自检（增补手册 §2.2）。

两件事：
1. 基座产物冻结快照：对 results/ 既有产物（排除 results/env/supplement/ 与
   NOTES.md）建立 sha256 清单 results/env/supplement/freeze_snapshot.json；
   已存在则复核不变（--verify 或默认行为一致：存在即复核）。
   注：基座手册附录 A 的 results/e6_anchor/、results/e7_overhead/ 在本仓库不存在，
   快照按现有产物生成（差异已记录于 results/NOTES.md）。
2. 推荐操作点口径断言（rev4 Sec 4.2 结论(3) + Sec 4.3，读增补自备配置，
   不读基座冻结文件）。

用法：
  python scripts/check_supplement.py            # 快照（首跑建立）+ 断言
  python scripts/check_supplement.py --verify   # 仅复核冻结快照 + 断言
"""
import argparse
import hashlib
import json
import os
import sys

SUPPLEMENT_DIR = "results/env/supplement"
SNAPSHOT_PATH = os.path.join(SUPPLEMENT_DIR, "freeze_snapshot.json")
RESULTS_ROOT = "results"
# 冻结集排除项：增补新增目录（不属于冻结集）与允许追加的 NOTES.md
EXCLUDE_DIRS = {os.path.normpath(SUPPLEMENT_DIR)}
EXCLUDE_FILES = {os.path.normpath("results/NOTES.md")}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_snapshot() -> dict:
    snap = {}
    for dirpath, dirnames, filenames in os.walk(RESULTS_ROOT):
        dirnames[:] = [d for d in dirnames
                       if os.path.normpath(os.path.join(dirpath, d)) not in EXCLUDE_DIRS]
        for fn in sorted(filenames):
            p = os.path.normpath(os.path.join(dirpath, fn))
            if p in EXCLUDE_FILES:
                continue
            snap[p] = {"sha256": _sha256(p), "size": os.path.getsize(p)}
    return snap


def check_freeze() -> None:
    current = collect_snapshot()
    if not os.path.exists(SNAPSHOT_PATH):
        os.makedirs(SUPPLEMENT_DIR, exist_ok=True)
        with open(SNAPSHOT_PATH, "w") as f:
            json.dump({"note": "freeze snapshot of pre-supplement results/ "
                               "(excludes results/env/supplement/ and NOTES.md)",
                       "files": current}, f, indent=2)
        print(f"freeze snapshot created: {len(current)} files -> {SNAPSHOT_PATH}")
        return
    with open(SNAPSHOT_PATH) as f:
        frozen = json.load(f)["files"]
    problems = []
    for p, meta in frozen.items():
        if not os.path.exists(p):
            problems.append(f"MISSING {p}")
        elif current.get(p, {}).get("sha256") != meta["sha256"]:
            problems.append(f"CHANGED {p}")
    # 新增文件不视为违规：增补实验的新产物（results/e7_cohort/ 等）按手册
    # 落盘于新路径；冻结语义 = 快照内既有文件不删不改。
    if problems:
        for p in problems[:50]:
            print(f"FREEZE VIOLATION: {p}", file=sys.stderr)
        raise SystemExit(f"freeze check failed: {len(problems)} problem(s)")
    print(f"freeze check OK: {len(frozen)} files unchanged")


def check_configs() -> None:
    rt = json.load(open(os.path.join(SUPPLEMENT_DIR, "rank_table_uniform.json")))
    assert rt["allocation"] == "uniform", "增补实验要求均匀逐层分配（rev4 口径）"
    assert abs(rt["rK_bar"] - 96) <= 1e-9 and abs(rt["rV_bar"] - 128) <= 1e-9
    mc = json.load(open(os.path.join(SUPPLEMENT_DIR, "merge_config.json")))
    assert mc["tau"] == 0.997 and mc["tau_e"] == 0.8 and mc["eta"] == 0.15
    assert mc["eps"] == 0.9 and mc["eps_c"] == 0.9
    tau_calib = json.load(open("results/e3_merge/tau_calib.json"))
    assert abs(float(tau_calib["tau"]) - 0.997) <= 0.002, "冻结标定 τ 与 rev4 口径不一致"
    print("supplement preconditions OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="仅复核（默认行为相同：快照存在即复核）")
    ap.parse_args()
    check_freeze()
    check_configs()


if __name__ == "__main__":
    main()
