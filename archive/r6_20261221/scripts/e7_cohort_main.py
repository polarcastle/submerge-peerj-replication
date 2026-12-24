#!/usr/bin/env python

"""E7 主实验（增补手册 §5.1 (a)(b)）：满编 m 跑 prefill+两级判定+合并存储。

流程：
  1. check_supplement --verify 双断言 + Eq. (11) 预测列复算（e7_common）；
  2. 满编 m（默认 32）逐群组跑 T11 CohortHarness.run_group：串行 prefill →
     组锚（谱能量最大）→ 粗筛/精判 → 合并/回退 → 五分量记账，逐成员 JSONL
     append（断点续跑四元组 cohort_id/m/member_idx/eta）；
     --dump_kv 时合并中间产物落盘（T11 要点 3，落盘前 harness 断言磁盘
     ≥ --min_free_gib，默认 120 GiB）；
  3. 独立请求逐条按单例组跑独立压缩记账（伪 cohort_id=request_id，role 字段
     仍为 "independent"；T11 单测保证 m=1 与独立压缩逐字节一致）；
  4. 从逐成员日志离线截取 m∈{2,4,8,16,32}（≤ --m）分档聚合，输出：
       e7_main.csv      逐档 β/分量/c_eff 汇总（§6.2 扩展字段）
       e7_beta.csv      (a) β=粗筛召回×精判通过，两因子单列
       e7_ceff.csv      (b) 实测 c_eff + 双口径解析列：
                        "预测值（供对比，Eq.(11)，β=1）" 与 "实测 β 回填解析"，
                        判据列 = |实测 − 实测β回填解析|（§5.1(b) 声明的判据口径）
       e7_groups.json   逐组明细（逐档 bytes/tokens/五分量/master_idx）
       e7_sbar_hist.json  逐请求 s̄ 分布直方图（供 Fig 6 图注引用）
       e7_decode_manifest.json  质量臂解码输入清单（供 e7_cohort_quality.py）

用法（手册 §5.1）：
  python scripts/e7_cohort_main.py --m 32 --eta 0.15 --dump_kv \
    --out results/e7_cohort/ --resume
smoke：
  python scripts/e7_cohort_main.py --m 2 --eta 0.15 --dump_kv \
    --dump_dir /tmp/e7_smoke/kv_dump --out /tmp/e7_smoke/ \
    --max_cohorts 2 --max_independent 2 --max_input_tokens 1024 --resume

显存说明（T11 OOM 修复后口径）：run_group 逐成员 prefill 后即 offload 到 CPU
（stage-1 只保留谱能量，合并/判定时按需载回），m=32 满编组物理峰值应 ≈10–11 GiB
（权重 7.8 + BGE 0.4 + 当前成员 prefill 瞬态 + 组锚/当前成员合并瞬态），
物理占用贴合逻辑记账口径。若仍出现 reserved-but-unallocated 碎片型 OOM，可用
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 启动缓解（不改变任何数值语义）。

运维说明：管道落日志请用 `set -o pipefail`（`... 2>&1 | tee log` 会吞掉
python 的信号/非零退出码；2026-08-25 并发探针 OOM-kill 出现 exit_code=0 假象即源于此）。
"""
import argparse
import time
from pathlib import Path

import e7_common as C

C.setup_env()

import torch  # noqa: E402

from submerge.constants import SEED  # noqa: E402
from submerge.eval.cohort_harness import CohortHarness  # noqa: E402
from submerge.eval.harness import load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=32, help="满编组规模（默认 32）")
    ap.add_argument("--eta", type=float, default=0.15)
    ap.add_argument("--dump_kv", action="store_true",
                    help="合并中间产物落盘（C^(i)/Q_s/残差范数，供 E8 复用）")
    ap.add_argument("--dump_dir", default="data/cohort/kv_dump")
    ap.add_argument("--min_free_gib", type=float, default=120.0,
                    help="dump_kv 落盘前磁盘余量断言（手册 T11 要点 3）")
    ap.add_argument("--out", default="results/e7_cohort/")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--workload", default=C.WORKLOAD_PATH)
    ap.add_argument("--max_cohorts", type=int, default=None, help="smoke 用：只跑前 N 群组")
    ap.add_argument("--max_independent", type=int, default=None, help="smoke 用：只跑前 N 独立请求")
    ap.add_argument("--max_input_tokens", type=int, default=None,
                    help="smoke 用：输入中间截断上限（正式跑勿设）")
    ap.add_argument("--m_list", type=int, nargs="*", default=None,
                    help="离线分档列表（默认 ≤--m 的 {2,4,8,16,32} 子集）")
    args = ap.parse_args()

    C.run_supplement_checks()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / C.MAIN_LOG_NAME
    if not args.resume and log_path.exists():
        log_path.unlink()
        print(f"[e7_main] --no_resume：删除既有日志 {log_path}")

    cohorts, indeps = C.load_workload(args.workload)
    if args.max_cohorts:
        cohorts = cohorts[: args.max_cohorts]
    if args.max_independent is not None:
        indeps = indeps[: args.max_independent]
    print(f"[e7_main] cohorts={len(cohorts)} (m={args.m}) independents={len(indeps)} "
          f"eta={args.eta} dump_kv={args.dump_kv}", flush=True)

    model, tok = load_model()
    harness = CohortHarness(
        model, tok, out_jsonl=str(log_path), experiment="e7_cohort",
        dump_kv=args.dump_kv, dump_dir=args.dump_dir,
        min_free_gib=args.min_free_gib,
        max_input_tokens=args.max_input_tokens)

    t_all = time.perf_counter()
    for gi, cohort in enumerate(cohorts):
        t0 = time.perf_counter()
        g = harness.run_group(cohort, args.m, eta=args.eta)
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
        print(f"[e7_main] [{gi + 1}/{len(cohorts)}] {g.cohort_id} m={g.m} "
              f"master={g.master_idx} merged={sum(st.merge_hit for st in g.members)}"
              f"/{len(g.members) - 1} bytes/token="
              f"{g.kv_equiv_bytes_per_token():.0f}B "
              f"({time.perf_counter() - t0:.1f}s, peak {peak:.0f} MiB)", flush=True)
    for k, req in enumerate(indeps):
        # 独立请求：单例组独立压缩记账；伪 cohort_id=request_id 保证续跑四元组唯一
        w = dict(req, cohort_id=req["request_id"])
        harness.run_group([w], 1, eta=args.eta)
        if (k + 1) % 16 == 0 or k + 1 == len(indeps):
            print(f"[e7_main] independent {k + 1}/{len(indeps)}", flush=True)
    print(f"[e7_main] prefill/判定/记账完成，耗时 {(time.perf_counter() - t_all) / 60:.1f} min",
          flush=True)

    # ---------------- 离线分档聚合（从满编日志截取） ----------------
    records = C.read_prefill_records(log_path)
    m_list = args.m_list or [m for m in C.M_TIERS if m <= args.m]
    tiers, indep_stats, sbar_all = C.aggregate_tiers(records, m_list, m_full=args.m)

    # ---- e7_main.csv（§6.2 扩展字段；实测列全部来自日志） ----
    main_rows = []
    for m in m_list:
        t = tiers[m]
        if t["n_groups"] == 0:
            continue
        beta = t["beta_full"]
        refit = C.ceff_analytic(m, beta) if beta is not None else None
        dev = (abs(t["ceff_full_kib"] - refit)
               if t["ceff_full_kib"] is not None and refit is not None else None)
        row = {
            "cohort_m": m, "n_groups": t["n_groups"], "n_members": t["n_members"],
            "n_merged": t["n_merged"], "n_independent": indep_stats["n"],
            "beta_measured": beta, "beta_cohort": t["beta_cohort"],
            "coarse_recall": t["coarse_recall"], "fine_pass": t["fine_pass"],
            "s_bar_mean": t["s_bar_mean"], "s_bar_p5": t["s_bar_p5"],
            "ceff_measured_kib": t["ceff_full_kib"],
            "ceff_group_only_kib": t["ceff_group_only_kib"],
            "ceff_analytic_kib": refit,
            "ceff_abs_dev_kib": dev,
            "independent_bytes_per_token": indep_stats["bytes_per_token"],
        }
        for k in C.FIVE_COMPONENTS:
            row[f"{k}_bytes"] = t["five"][k]
            row[f"{k}_bpt"] = t["five"][k] / max(t["tokens"], 1)
        main_rows.append(row)
    main_fields = (["cohort_m", "n_groups", "n_members", "n_merged", "n_independent",
                    "beta_measured", "beta_cohort", "coarse_recall", "fine_pass",
                    "s_bar_mean", "s_bar_p5", "ceff_measured_kib",
                    "ceff_group_only_kib", "ceff_analytic_kib", "ceff_abs_dev_kib",
                    "independent_bytes_per_token"]
                   + [f"{k}_bytes" for k in C.FIVE_COMPONENTS]
                   + [f"{k}_bpt" for k in C.FIVE_COMPONENTS])
    C.write_csv(out_dir / "e7_main.csv", main_rows, main_fields)

    # ---- e7_beta.csv（(a)：β=粗筛召回×精判通过，两因子单列） ----
    beta_rows = [{
        "m": m, "n_nonmaster": t["n_nonmaster"], "n_merged": t["n_merged"],
        "coarse_recall_粗筛召回率": t["coarse_recall"],
        "fine_pass_精判通过率": t["fine_pass"],
        "beta_cohort_组内": t["beta_cohort"],
        "beta_full_全负载含独立请求": t["beta_full"],
        "s_bar_mean": t["s_bar_mean"], "s_bar_p5": t["s_bar_p5"],
        "n_sbar": len(t["s_bars"]),
        "note": "β 口径=粗筛召回×精判通过的实际并入比例（与 rev4 Table 3 同口径）",
    } for m, t in tiers.items() if t["n_groups"] > 0]
    C.write_csv(out_dir / "e7_beta.csv", beta_rows,
                ["m", "n_nonmaster", "n_merged", "coarse_recall_粗筛召回率",
                 "fine_pass_精判通过率", "beta_cohort_组内", "beta_full_全负载含独立请求",
                 "s_bar_mean", "s_bar_p5", "n_sbar", "note"])

    # ---- e7_ceff.csv（(b)：双口径解析列 + 判据列；§6.3 标注规范） ----
    ceff_rows = []
    for m in m_list:
        t = tiers[m]
        if t["n_groups"] == 0:
            continue
        beta = t["beta_full"]
        refit = C.ceff_analytic(m, beta) if beta is not None else None
        dev = (abs(t["ceff_full_kib"] - refit)
               if t["ceff_full_kib"] is not None and refit is not None else None)
        ceff_rows.append({
            "m": m, "g_analytic_解析": C.G_ANALYTIC[m],
            "beta_measured_full": beta,
            C.CEFF_BETA1_COL: C.CEFF_PRED_BETA1[m],
            C.CEFF_REFIT_COL: refit,
            "ceff_measured_kib": t["ceff_full_kib"],
            "ceff_group_only_kib": t["ceff_group_only_kib"],
            "abs_dev_kib_实测减回填解析": dev,
            "pass_le_0.3kib": (dev is not None and dev <= 0.3),
        })
    C.write_csv(out_dir / "e7_ceff.csv", ceff_rows,
                ["m", "g_analytic_解析", "beta_measured_full", C.CEFF_BETA1_COL,
                 C.CEFF_REFIT_COL, "ceff_measured_kib", "ceff_group_only_kib",
                 "abs_dev_kib_实测减回填解析", "pass_le_0.3kib"])

    # ---- e7_groups.json（逐组明细） ----
    groups_detail: dict[str, dict] = {}
    for m, t in tiers.items():
        for g in t["groups"]:
            e = groups_detail.setdefault(g["cohort_id"], {
                "cohort_id": g["cohort_id"], "task": g["task"],
                "master_idx": g["master_idx"], "per_m": {}})
            e["per_m"][str(m)] = {
                "bytes": g["bytes"], "tokens": g["tokens"],
                "kv_equiv_bytes_per_token": g["kv_equiv_bytes_per_token"],
                "n_merged": g["n_merged"], "n_members": g["n_members"],
                "bytes_breakdown": g["five"]}
    C.dump_json(out_dir / "e7_groups.json", {
        "note": ("逐组明细。离线分档口径：规模 m 组 = 组锚（满编组谱能量最大者，"
                 "携带共享基摊销）+ 按 member_idx 的前 m-1 个非组锚成员。"),
        "m_full": args.m, "eta": args.eta, "seed": SEED,
        "independent": indep_stats,
        "groups": list(groups_detail.values())})

    # ---- 逐请求 s̄ 直方图 + 质量臂解码输入清单 ----
    C.dump_json(out_dir / "e7_sbar_hist.json", C.sbar_histogram(sbar_all))
    manifest: dict[str, list] = {}
    for cohort in cohorts:
        for r in cohort:
            manifest.setdefault(r["task"], []).append(r["request_id"])
    C.dump_json(out_dir / "e7_decode_manifest.json", {
        "note": "质量臂（e7_cohort_quality.py）解码输入清单：逐任务可选成员 request_id",
        "m_full": args.m,
        "tasks": {t: sorted(v) for t, v in sorted(manifest.items())},
        "independent": [r["request_id"] for r in indeps]})
    print("[e7_main] DONE ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
