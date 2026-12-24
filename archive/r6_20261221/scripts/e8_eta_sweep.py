#!/usr/bin/env python
"""E8 存储臂：离线 η 扫描（增补手册 §5.2）。

流程：
  1. check_supplement --verify 断言（e8e9_common）；
  2. kv_dump 完整性校验（§7.3：成员计数 + 抽查张量形状/dtype；不完整即中止并
     提示补跑 E7）；
  3. 手册 §5.2 预测列内置复算校验（Eq. (11)，β=1，c_b≈0.5；防誊抄错误，
     §6.3 规范：预测值仅出现在带"预测值（供对比）"标注的列）；
  4. 调 T12 resweep_eta 对 (m, η) 网格离线重算 δC/Δ 编码与字节记账
     （不重跑 prefill；复用 E7 落盘的 Q_s/C^(1)/C^(i)/残差范数）；
  5. 对账断言（手册 §5.2 失败排查 / §9.2 FAQ 5）：η=0.15、m=8 的离线 c_eff
     与 E7 在线记录（e7_ceff.csv 的 ceff_group_only_kib / ceff_measured_kib）
     偏差 ≤0.05 KiB/token，超出或记录缺失（且未 --skip_recon）即非零退出。

group_meta（resweep_eta 参数）解析顺序：--group_meta 显式给定 >
从 --e7_dir/e7_groups.json 派生（cohort_ids + independent 摘要，写
out_dir/e8_group_meta.json 留档）> e7_groups.json 缺失时仅 kv_dump 扫描
（无独立请求摊薄口径，全负载列缺省）。

用法（手册 §5.2）：
  python scripts/e8_eta_sweep.py --kv_dump data/cohort/kv_dump \
    --m_list 8 16 32 --eta_list 0.05 0.10 0.15 0.20 \
    --out results/e8_eta_cohort/e8_eta_sweep.csv
smoke（自测，m 档须 ≤ kv_dump 组内成员数，对账点用 --recon_m/--recon_eta 调整）：
  python scripts/e8_eta_sweep.py --kv_dump /tmp/e8_smoke/kv_dump \
    --e7_dir /tmp/e8_smoke/e7 --m_list 2 4 --eta_list 0.05 0.15 \
    --recon_m 4 --out /tmp/e8_smoke/e8/e8_eta_sweep.csv
"""
import argparse
import json
import sys
from pathlib import Path

import e8e9_common as X

X.setup_env()

import torch  # noqa: E402

from submerge.analysis.eta_sweep import (analytic_ceff_kib, merge_share_g,  # noqa: E402
                                         resweep_eta)

# ---------------------------------------------------------------- 手册 §5.2 预测表 ----
# 预测值（供对比）：rev4 Eq. (11)，β=1，c_b≈0.5 KiB —— 仅供对比，非实测
G_TABLE = {(8, "0.05"): 0.169, (8, "0.10"): 0.213, (8, "0.15"): 0.256, (8, "0.20"): 0.300,
           (16, "0.05"): 0.109, (16, "0.10"): 0.156, (16, "0.15"): 0.203, (16, "0.20"): 0.250,
           (32, "0.05"): 0.080, (32, "0.10"): 0.128, (32, "0.15"): 0.177, (32, "0.20"): 0.225}
PRED_TABLE = {(8, "0.05"): 9.51, (8, "0.10"): 9.78, (8, "0.15"): 10.04, (8, "0.20"): 10.30,
              (16, "0.05"): 9.16, (16, "0.10"): 9.44, (16, "0.15"): 9.72, (16, "0.20"): 10.00,
              (32, "0.05"): 8.98, (32, "0.10"): 9.27, (32, "0.15"): 9.56, (32, "0.20"): 9.85}


def assert_prediction_table(m_list: list[int], eta_list: list[float]) -> None:
    """复算校验：硬编码预测列必须与 Eq. (11) 一致（防手册誊抄错误）。"""
    for m in m_list:
        for eta in eta_list:
            key = (m, f"{eta:.2f}")
            if key not in G_TABLE:
                continue  # 手册未列的组合（如 smoke 的 m=2/4）跳过校验
            g = merge_share_g(m, eta)
            assert abs(g - G_TABLE[key]) <= 1e-3, \
                f"g({m},{eta}) 复算 {g:.4f} != 手册 {G_TABLE[key]}"
            c = analytic_ceff_kib(m, eta, beta=1.0)
            assert abs(c - PRED_TABLE[key]) <= 0.01, \
                f"c_eff({m},{eta},β=1) 复算 {c:.3f} != 手册 {PRED_TABLE[key]}"
    print("[e8_sweep] §5.2 预测列复算校验 OK", flush=True)


# ---------------------------------------------------------------- kv_dump 完整性 ----
def check_kv_dump(root: Path, m_max: int) -> list[str]:
    """§7.3：E8 启动前校验 kv_dump 完整性（成员计数 + 抽查张量形状/dtype）。"""
    if not root.exists():
        raise SystemExit(f"kv_dump 目录不存在: {root}——先补跑 E7（--dump_kv）")
    # 仅真实群组（m>=2）参与扫描与校验；m=1 的伪组目录是独立请求的单例记账
    # （e7_cohort_main 为独立请求所建），不属于 E8 的 (m,η) 网格
    cohort_ids, problems = [], []
    for p in sorted(root.iterdir()):
        if not (p.is_dir() and (p / "meta.json").exists()):
            continue
        meta = json.load(open(p / "meta.json"))
        if len(meta["members"]) < 2:
            continue
        cohort_ids.append(p.name)
    if not cohort_ids:
        raise SystemExit(f"kv_dump 无群组产物: {root}——先补跑 E7（--dump_kv）")
    for cid in cohort_ids:
        gdir = root / cid
        meta = json.load(open(gdir / "meta.json"))
        if len(meta["members"]) < m_max:
            problems.append(f"{cid}: 成员数 {len(meta['members'])} < m_max={m_max}")
        for fn in ("qs.pt", "master_C.pt"):
            if not (gdir / fn).exists():
                problems.append(f"{cid}: 缺 {fn}")
        for mm in meta["members"]:
            if mm["group_role"] == "merged":
                i = int(mm["member_idx"])
                for fn in (f"member_{i:02d}_C.pt", f"member_{i:02d}_resid.pt"):
                    if not (gdir / fn).exists():
                        problems.append(f"{cid}: 缺 {fn}")
    if problems:
        for p in problems[:20]:
            print(f"[e8_sweep] kv_dump 不完整: {p}", file=sys.stderr)
        raise SystemExit(f"kv_dump 完整性校验失败（{len(problems)} 项）——补跑 E7 对应部分")
    # 抽查首组张量形状/dtype
    g0 = root / cohort_ids[0]
    qs = torch.load(g0 / "qs.pt", weights_only=False)
    c1 = torch.load(g0 / "master_C.pt", weights_only=False)
    l0 = sorted(qs, key=int)[0]
    q, c = qs[l0], c1[l0]
    assert q.dtype == torch.bfloat16 and c.dtype == torch.bfloat16, \
        f"kv_dump dtype 异常: qs={q.dtype} C={c.dtype}"
    assert q.dim() == 3 and c.dim() == 3 and q.shape[2] == c.shape[2], \
        f"kv_dump 形状异常: qs={tuple(q.shape)} C={tuple(c.shape)}"
    print(f"[e8_sweep] kv_dump 完整性 OK：{len(cohort_ids)} 群组，"
          f"抽查 {cohort_ids[0]} qs{tuple(q.shape)} C{tuple(c.shape)} BF16", flush=True)
    return cohort_ids


# ---------------------------------------------------------------- group_meta 派生 ----
def derive_group_meta(args, cohort_ids: list[str], out_dir: Path) -> str:
    """解析 group_meta：显式 > e7_groups.json 派生 > 仅群组口径。"""
    if args.group_meta:
        return args.group_meta
    indep = None
    e7_groups = Path(args.e7_dir) / "e7_groups.json"
    if e7_groups.exists():
        eg = json.load(open(e7_groups))
        s = eg.get("independent") or {}
        if s.get("n") and s.get("tokens"):
            indep = {"n_requests": int(s["n"]), "n_tokens": int(s["tokens"]),
                     "bytes": int(s["bytes"])}
            print(f"[e8_group_meta] 独立请求摘要来自 {e7_groups}: {indep}", flush=True)
    else:
        print(f"[e8_group_meta] 警告：{e7_groups} 不存在，全负载口径缺省（仅群组）",
              flush=True)
    meta_path = out_dir / "e8_group_meta.json"
    X.dump_json(meta_path, {"note": "resweep_eta 的 group_meta（E8 派生留档）",
                            "cohort_ids": cohort_ids, "independent": indep})
    return str(meta_path)


# ---------------------------------------------------------------- 对账断言 ----
def reconcile_with_e7(out_csv: str, e7_dir: str, recon_m: int, recon_eta: float,
                      tol_kib: float, skip_recon: bool) -> None:
    """η=recon_eta、m=recon_m 处离线 c_eff vs E7 在线记录，偏差 ≤tol 否则非零退出。"""
    e7_ceff = Path(e7_dir) / "e7_ceff.csv"
    if not e7_ceff.exists():
        msg = f"E7 在线记录 {e7_ceff} 不存在"
        if skip_recon:
            print(f"[e8_sweep] --skip_recon：{msg}，跳过对账（待 E7 产物齐全后重跑）",
                  flush=True)
            return
        raise SystemExit(f"{msg}——对账无法执行；等 E7 产物或用 --skip_recon 显式跳过")
    rows = X.read_csv(e7_ceff)
    e7_row = next((r for r in rows if int(float(r["m"])) == recon_m), None)
    if e7_row is None:
        raise SystemExit(f"{e7_ceff} 中无 m={recon_m} 行——对账无法执行")
    agg = X.read_csv(out_csv)
    off_row = next((r for r in agg
                    if int(r["m"]) == recon_m and abs(float(r["eta"]) - recon_eta) < 1e-9),
                   None)
    if off_row is None:
        raise SystemExit(f"{out_csv} 中无 (m={recon_m}, η={recon_eta}) 行——对账无法执行")

    checks = []
    # 主对账：仅群组口径（同一记账路径，不混入独立请求摊薄）
    on = float(e7_row["ceff_group_only_kib"])
    off = float(off_row["ceff_cohort_pooled_kib"])
    checks.append({"scope": "cohort_only", "online_kib": on, "offline_kib": off,
                   "abs_dev_kib": abs(on - off)})
    # 次对账：全负载口径（e7 实测含独立请求 vs 离线 ceff_full）
    if e7_row.get("ceff_measured_kib") and off_row.get("ceff_full_kib"):
        on_f, off_f = float(e7_row["ceff_measured_kib"]), float(off_row["ceff_full_kib"])
        checks.append({"scope": "full_workload", "online_kib": on_f, "offline_kib": off_f,
                       "abs_dev_kib": abs(on_f - off_f)})
    bad = [c for c in checks if c["abs_dev_kib"] > tol_kib]
    X.dump_json(Path(out_csv).parent / "e8_recon.json", {
        "note": (f"E8 离线扫描 vs E7 在线记账对账（手册 §5.2 失败排查）："
                 f"(m={recon_m}, η={recon_eta})，容差 {tol_kib} KiB/token"),
        "e7_ceff_csv": str(e7_ceff), "checks": checks, "pass": not bad})
    for c in checks:
        print(f"[e8_sweep] 对账 {c['scope']}: 在线 {c['online_kib']:.4f} vs "
              f"离线 {c['offline_kib']:.4f} KiB/token, |Δ|={c['abs_dev_kib']:.4f}",
              flush=True)
    if bad:
        raise SystemExit(
            f"对账失败：{[(c['scope'], round(c['abs_dev_kib'], 4)) for c in bad]} "
            f"> {tol_kib} KiB/token——两条路径记账不一致，必须修复后再继续（§9.2 FAQ 5）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv_dump", default="data/cohort/kv_dump")
    ap.add_argument("--group_meta", default=None,
                    help="resweep_eta 的 group_meta JSON；缺省从 --e7_dir 派生")
    ap.add_argument("--e7_dir", default="results/e7_cohort")
    ap.add_argument("--m_list", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--eta_list", type=float, nargs="+",
                    default=[0.05, 0.10, 0.15, 0.20])
    ap.add_argument("--eps_c", type=float, default=0.9)
    ap.add_argument("--out", default="results/e8_eta_cohort/e8_eta_sweep.csv")
    ap.add_argument("--recon_m", type=int, default=8)
    ap.add_argument("--recon_eta", type=float, default=0.15)
    ap.add_argument("--recon_tol_kib", type=float, default=0.05)
    ap.add_argument("--skip_recon", action="store_true",
                    help="E7 产物未就绪时显式跳过在线/离线对账")
    args = ap.parse_args()

    X.run_supplement_checks()
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    cohort_ids = check_kv_dump(Path(args.kv_dump), max(args.m_list))
    assert_prediction_table(args.m_list, args.eta_list)
    group_meta = derive_group_meta(args, cohort_ids, out_csv.parent)

    res = resweep_eta(args.kv_dump, group_meta, args.m_list, args.eta_list,
                      eps_c=args.eps_c, out_csv=str(out_csv))
    for r in res["aggregate"]:
        print(f"[e8_sweep] m={r['m']:>2} η={r['eta']:.2f} "
              f"ceff_group={r['ceff_cohort_pooled_kib']:.3f} "
              f"ceff_full={r['ceff_full_kib'] if r['ceff_full_kib'] is not None else float('nan'):.3f} "
              f"analytic_β=1={r['ceff_analytic_beta1_kib']:.2f}（预测值供对比） "
              f"β_cohort={r['beta_measured_cohort']:.3f}", flush=True)

    reconcile_with_e7(str(out_csv), args.e7_dir, args.recon_m, args.recon_eta,
                      args.recon_tol_kib, args.skip_recon)
    print("[e8_sweep] DONE ->", out_csv, flush=True)


if __name__ == "__main__":
    main()
