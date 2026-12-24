#!/usr/bin/env python

"""E7 决策开销缩放（增补手册 §5.1 (d)）：embedding/主夹角开销随 m 的缩放。

主口径：从 e7_cohort_main 的逐成员日志（e7_main_log.jsonl，phase="prefill"）
提取 embedding_ms / principal_angle_ms / prefill_ms，按 m 分档（离线截取：
规模 m 组 = 组锚 + 前 m-1 非组锚成员，同 e7_common.tier_members）报
均值/p50/p90/max 与占 prefill 比例，并拟合占比随 m（log2）的斜率——验证
rev4 Sec 4.7 "决策开销与组规模无关"论断（rev4 实测基准：嵌入 10.7 ms +
主夹角 1.5 ms ≈ 1.83% prefill，供对比参考，非预测值）。

--remeasure：日志缺失或需补跑计时时，加载模型对未落盘群组跑
measure_decision_overhead（逐成员计时随 run_group 落盘，随后按日志提取）。

用法（手册 §5.1）：
  python scripts/e7_cohort_overhead.py --m_list 2 4 8 16 32 \
    --out results/e7_cohort/e7_overhead.csv
smoke：
  python scripts/e7_cohort_overhead.py --m_list 2 \
    --log /tmp/e7_smoke/e7_main_log.jsonl --out /tmp/e7_smoke/e7_overhead.csv

运维说明：管道落日志请用 `set -o pipefail`（`... 2>&1 | tee log` 会吞掉
python 的信号/非零退出码；2026-08-25 并发探针 OOM-kill 出现 exit_code=0 假象即源于此）。
"""
import argparse
import json
import math
from pathlib import Path

import e7_common as C

C.setup_env()

#: rev4 Sec 4.7 实测基准（供对比参考：嵌入 10.7ms + 主夹角 1.5ms ≈ 1.83% prefill）
REV4_REF_RATIO = 0.0183
REV4_REF_COL = "ratio_ref_供对比（rev4 Sec4.7 实测基准1.83%）"


def _stats(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {"mean": None, "p50": None, "p90": None, "max": None, "n": 0}
    return {"mean": sum(xs) / len(xs), "p50": C._percentile(xs, 50),
            "p90": C._percentile(xs, 90), "max": xs[-1], "n": len(xs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m_list", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--out", default="results/e7_cohort/e7_overhead.csv")
    ap.add_argument("--log", default=None,
                    help="逐成员日志路径（默认 <out 目录>/e7_main_log.jsonl）")
    ap.add_argument("--m_full", type=int, default=None,
                    help="满编档（默认取日志中 cohort 记录的最大 group_size_m）")
    ap.add_argument("--remeasure", action="store_true",
                    help="补跑计时：对未落盘群组跑 measure_decision_overhead")
    ap.add_argument("--workload", default=C.WORKLOAD_PATH)
    ap.add_argument("--max_cohorts", type=int, default=None, help="smoke/补跑用")
    ap.add_argument("--max_input_tokens", type=int, default=None)
    args = ap.parse_args()

    C.run_supplement_checks()
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else out_csv.parent / C.MAIN_LOG_NAME

    if args.remeasure:
        from submerge.eval.cohort_harness import CohortHarness
        from submerge.eval.harness import load_model
        cohorts, _ = C.load_workload(args.workload)
        if args.max_cohorts:
            cohorts = cohorts[: args.max_cohorts]
        model, tok = load_model()
        harness = CohortHarness(model, tok, out_jsonl=str(log_path),
                                experiment="e7_cohort",
                                max_input_tokens=args.max_input_tokens)
        m_max = max(args.m_list)
        for cohort in cohorts:
            cid = cohort[0]["cohort_id"]
            if harness._group_fully_logged(cohort, min(m_max, len(cohort)),
                                           harness.eta):
                continue
            res = harness.measure_decision_overhead(cohort, min(m_max, len(cohort)))
            print(f"[e7_overhead] remeasure {cid} m={res['m']} "
                  f"wall={res['wall_ms']:.0f}ms", flush=True)

    records = C.read_prefill_records(log_path)
    cohort_recs = [r for r in records if r.get("role") == "cohort"]
    if not cohort_recs:
        raise SystemExit(f"日志 {log_path} 中无 cohort prefill 记录；"
                         f"先跑 e7_cohort_main.py 或加 --remeasure")
    m_full = args.m_full or max(r["group_size_m"] for r in cohort_recs)
    by_cohort: dict[str, dict[int, dict]] = {}
    for r in cohort_recs:
        if r.get("group_size_m") == m_full:
            by_cohort.setdefault(r["cohort_id"], {})[r["member_idx"]] = r
    print(f"[e7_overhead] log={log_path} cohorts={len(by_cohort)} m_full={m_full}",
          flush=True)

    rows = []
    ratio_means: dict[int, float] = {}
    for m in args.m_list:
        if m > m_full:
            continue
        emb, pa, pre, ratio = [], [], [], []
        for cid in sorted(by_cohort):
            res = C.tier_members(by_cohort[cid], m)
            if res is None:
                continue
            members, _master = res
            for r in members:
                oh = r.get("decision_overhead") or {}
                if oh.get("embedding_ms") is not None:
                    emb.append(float(oh["embedding_ms"]))
                if oh.get("prefill_ms") is not None:
                    pre.append(float(oh["prefill_ms"]))
                if r["group_role"] != "master":
                    p = float(oh.get("principal_angle_ms") or 0.0)
                    pa.append(p)
                    if oh.get("prefill_ms"):
                        ratio.append((float(oh.get("embedding_ms") or 0.0) + p)
                                     / float(oh["prefill_ms"]))
        se, sp, sf, sr = _stats(emb), _stats(pa), _stats(pre), _stats(ratio)
        ratio_means[m] = sr["mean"]
        rows.append({
            "m": m, "n_members": sr["n"],
            "embedding_ms_mean": se["mean"], "embedding_ms_p50": se["p50"],
            "embedding_ms_p90": se["p90"],
            "principal_angle_ms_mean": sp["mean"], "principal_angle_ms_p50": sp["p50"],
            "principal_angle_ms_p90": sp["p90"], "principal_angle_ms_max": sp["max"],
            "prefill_ms_mean": sf["mean"],
            "decision_over_prefill_mean": sr["mean"],
            "decision_over_prefill_p50": sr["p50"],
            "decision_over_prefill_p90": sr["p90"],
            "decision_over_prefill_max": sr["max"],
            REV4_REF_COL: REV4_REF_RATIO,
        })

    # 占比随 m 的拟合斜率（对 log2(m) 线性拟合；验证"与组规模无关"论断）
    fit = {}
    ms = [m for m in sorted(ratio_means) if ratio_means[m] is not None]
    if len(ms) >= 2:
        xs = [math.log2(m) for m in ms]
        ys = [ratio_means[m] for m in ms]
        xbar, ybar = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
        sxx = sum((x - xbar) ** 2 for x in xs)
        slope = sxy / sxx if sxx else 0.0
        fit = {"slope_per_doubling": slope,
               "intercept": ybar - slope * xbar,
               "m_points": ms, "ratio_means": {str(m): ratio_means[m] for m in ms},
               "note": ("decision/prefill 占比对 log2(m) 的最小二乘拟合；"
                        "斜率≈0 支持 rev4 Sec 4.7 '开销与组规模无关'论断")}
        for r in rows:
            r["slope_per_doubling_fit"] = slope
        C.dump_json(out_csv.with_name("e7_overhead_fit.json"), fit)

    C.write_csv(out_csv, rows,
                ["m", "n_members", "embedding_ms_mean", "embedding_ms_p50",
                 "embedding_ms_p90", "principal_angle_ms_mean",
                 "principal_angle_ms_p50", "principal_angle_ms_p90",
                 "principal_angle_ms_max", "prefill_ms_mean",
                 "decision_over_prefill_mean", "decision_over_prefill_p50",
                 "decision_over_prefill_p90", "decision_over_prefill_max",
                 "slope_per_doubling_fit", REV4_REF_COL])
    print("[e7_overhead] DONE ->", out_csv, flush=True)


if __name__ == "__main__":
    main()
