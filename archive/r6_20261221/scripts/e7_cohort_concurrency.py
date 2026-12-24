#!/usr/bin/env python
"""E7 并发服务实测（增补手册 §5.1 (e)）：6.5 GiB KV 预算下的驻留与 TPOT。

逐 m 调 T11 CohortHarness.concurrency_probe：
  - 逻辑准入（主口径）：按 num_bytes() 逻辑等效字节在 --kv_budget_gib 预算下
    准入最多群组，记录最大同时驻留序列数（与 Table 5 解析值对比）；
  - 物理校验：对准入组批量解码 --decode_tokens 步（固定步数不早停，与质量臂
    eos 早停口径分列），TPOT 均值 + 物理峰值显存（校验逻辑口径不越红线）；
  - reconstruct_overhead_ms 单列（合并态重构开销不得隐藏）；
  - decode_micro_batch 记录（OOM 降级只降微批，不改变存储口径指标，§7.2）。

m=1 档 = 仅压缩对照（每群组取成员 0 单例，预测并发 57，来源 Table 5）。
预测列标注规范（§6.3）：列名含"预测值（供对比，Table 5）"。

注意（口径记录）：probe 在 m<满编 档会按档内组锚实际重跑 prefill（续跑四元组
含 m，与满编日志不共享），两次通过（准入 + 重建缓存解码）；这是 T11 的既定
行为，与 (a)(b) 的满编离线截取口径分列，不混用。

用法（手册 §5.1）：
  python scripts/e7_cohort_concurrency.py --m_list 1 2 4 8 16 32 --seq_len 8192 \
    --kv_budget_gib 6.5 --decode_tokens 128 --out results/e7_cohort/e7_concurrency.csv
smoke：
  python scripts/e7_cohort_concurrency.py --m_list 1 2 --seq_len 1024 \
    --kv_budget_gib 6.5 --decode_tokens 8 --decode_micro_batch 2 \
    --max_cohorts 2 --max_input_tokens 1024 --out /tmp/e7_smoke/e7_concurrency.csv

运维说明：
  - 逐档即写 CSV（upsert 按 m 覆盖同档、保留其他档既有行）——进程被杀时
    已完成档位不丢（2026-08-25 m=8 档 OOM-kill 无 CSV 产出的教训）；
  - 管道落日志请用 `set -o pipefail`（`... 2>&1 | tee log` 会吞掉 python 的
    信号/非零退出码，OOM-kill 后 exit_code=0 的假象即源于此）；
  - 宿主内存：probe 准入判定取字节后即释放组 cache，仅驻留批次解码时重建，
    跨档零 cache 引用（T11 修复，NOTES 条目 42）。
"""
import argparse
import csv
import resource
import time
from pathlib import Path

import e7_common as C

C.setup_env()

import torch  # noqa: E402

from submerge.eval.cohort_harness import CohortHarness  # noqa: E402
from submerge.eval.harness import load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m_list", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--seq_len", type=int, default=8192)
    ap.add_argument("--kv_budget_gib", type=float, default=6.5)
    ap.add_argument("--decode_tokens", type=int, default=128)
    ap.add_argument("--decode_micro_batch", type=int, default=4,
                    help="解码微批（默认保守 4；OOM 降级减半并记录，§7.2）")
    ap.add_argument("--out", default="results/e7_cohort/e7_concurrency.csv")
    ap.add_argument("--workload", default=C.WORKLOAD_PATH)
    ap.add_argument("--max_cohorts", type=int, default=None, help="smoke 用")
    ap.add_argument("--max_input_tokens", type=int, default=None, help="smoke 用")
    args = ap.parse_args()

    C.run_supplement_checks()
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_csv.parent / C.MAIN_LOG_NAME

    cohorts, _ = C.load_workload(args.workload)
    if args.max_cohorts:
        cohorts = cohorts[: args.max_cohorts]
    print(f"[e7_concurrency] cohorts={len(cohorts)} m_list={args.m_list} "
          f"seq_len={args.seq_len} budget={args.kv_budget_gib} GiB "
          f"decode_tokens={args.decode_tokens} micro_batch={args.decode_micro_batch}",
          flush=True)

    model, tok = load_model()
    harness = CohortHarness(model, tok, out_jsonl=str(log_path),
                            experiment="e7_cohort",
                            kv_budget_gib=args.kv_budget_gib,
                            max_input_tokens=args.max_input_tokens)

    fields = ["m", "admitted_groups", "resident_sequences_实测", C.CONC_PRED_COL,
              "logical_bytes", "logical_kib_per_token", "tpot_ms_实测",
              "tpot_per_seq_ms", "reconstruct_overhead_ms", "decode_micro_batch",
              "decode_tokens", "peak_mem_mib_物理校验", "decode_skipped",
              "seq_len", "kv_budget_gib"]
    # upsert：读既有 CSV，按 m 覆盖本次档位、保留其他档（逐档即写，防进程被杀丢产出）
    rows_by_m: dict[int, dict] = {}
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows_by_m[int(r["m"])] = r

    for m in args.m_list:
        t0 = time.perf_counter()
        res = harness.concurrency_probe(
            cohorts, m, seq_len=args.seq_len, decode_tokens=args.decode_tokens,
            kv_budget_gib=args.kv_budget_gib, micro_batch=args.decode_micro_batch)
        row = {
            "m": m,
            "admitted_groups": res["admitted_groups"],
            "resident_sequences_实测": res["resident_sequences"],
            C.CONC_PRED_COL: C.CONCURRENCY_PRED[m],
            "logical_bytes": res["logical_bytes"],
            "logical_kib_per_token": res["logical_kib_per_token"],
            "tpot_ms_实测": res["tpot_ms"],
            "tpot_per_seq_ms": res["tpot_per_seq_ms"],
            "reconstruct_overhead_ms": res.get("reconstruct_overhead_ms"),
            "decode_micro_batch": res["decode_micro_batch"],
            "decode_tokens": res["decode_tokens"],
            "peak_mem_mib_物理校验": res["peak_mem_mib"],
            "decode_skipped": res["decode_skipped"],
            "seq_len": res["seq_len"], "kv_budget_gib": res["kv_budget_gib"],
        }
        rows_by_m[m] = row
        C.write_csv(out_csv, [rows_by_m[k] for k in sorted(rows_by_m)], fields)
        maxrss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"[e7_concurrency] m={m}: resident={res['resident_sequences']} "
              f"(预测值（供对比，Table 5）={C.CONCURRENCY_PRED[m]}) "
              f"tpot={res['tpot_ms']} ms peak={res['peak_mem_mib']} MiB "
              f"host_maxrss={maxrss_gib:.1f} GiB ({time.perf_counter() - t0:.1f}s)",
              flush=True)

    print("[e7_concurrency] DONE ->", out_csv, flush=True)


if __name__ == "__main__":
    main()
