#!/usr/bin/env python
"""E8 质量臂（增补手册 §5.2）：每 (m, η) 组合抽 64 成员在线重跑
run_group(m, η) + 合并态解码，与 E7 FullKV 臂同题配对。

口径与约束（硬性）：
  - 抽样成员必须 ⊆ E7 FullKV 臂已解码集合（--ref 指向 e7_quality.csv；
    支持两种 schema：row_type=sample + score_fullkv 列，或显式 arm=fullkv 行）；
    抽样框超出该集合时按需补跑对应成员的 FullKV 解码，追加进 ref CSV 与
    同目录 e7_quality_log.jsonl（supplemental=true，手册 §5.2 显式允许），
    禁止用非同题样本替代；
  - 质量主口径：token-F1(merge 态解码输出, FullKV 同题输出)（rev4 Table 3
    口径）；附 LongBench 官方指标 score_merge/score_fullkv 与归一化差值
    （Rouge 类任务 ×100 尺度归一到 [0,1] 后适用 ±0.02 判据）；
  - kv_dump 只存残差范数，离线无法生成真实重构 Key（NOTES #34）——质量臂
    必须走在线 run_group(cohort, m, eta=...) 重跑 prefill，不可走 kv_dump；
  - 解码：apply_chat_template(enable_thinking=False)（T11 内置）、贪婪、
    停止=任一特殊 token id≥248044、max_gen=LongBench 官方 DATASET2MAXLEN。

断点续跑：样本级日志 e8_eta_quality_log.jsonl 按 (m, eta, request_id) 跳过；
prefill 由 CohortHarness 按 (cohort_id, m, member_idx, eta) 四元组续跑
（日志 e8_prefill_log.jsonl，与输出 CSV 同目录）。

用法（手册 §5.2）：
  python scripts/e8_eta_quality.py --m_list 8 16 32 --eta_list 0.05 0.10 0.15 0.20 \
    --n_members 64 --ref results/e7_cohort/e7_quality.csv \
    --out results/e8_eta_cohort/e8_eta_quality.csv --resume
"""
import argparse
import json
import time
from pathlib import Path

import e8e9_common as X

X.setup_env()

import torch  # noqa: E402

from submerge.eval.cohort_harness import CohortHarness, STOP_TOKEN_MIN_ID  # noqa: E402
from submerge.eval.datasets import DATASET2MAXLEN, score_longbench  # noqa: E402
from submerge.eval.harness import load_model  # noqa: E402

TOL = 0.02  # 质量判据（rev4 口径：±0.02 以内视为无质量损失）


# ---------------------------------------------------------------- FullKV 参照 ----
def load_fullkv_ref(ref_csv: Path) -> tuple[dict, dict]:
    """读 E7 FullKV 臂：{request_id: {"score", "task", ...}} 与 {request_id: text}。

    schema 自适应：(i) e7_cohort_quality 的 row_type=sample + score_fullkv 列；
    (ii) 显式 arm 列（arm=fullkv 行，score 列）。输出文本从同目录
    e7_quality_log.jsonl 的 arm=fullkv 记录取（CSV 不含文本）。
    """
    scores: dict[str, dict] = {}
    rows = X.read_csv(ref_csv)
    if rows and "arm" in rows[0]:
        for r in rows:
            if r.get("arm") == "fullkv" and r.get("score") not in (None, ""):
                scores[r["request_id"]] = {"score": float(r["score"]),
                                           "task": r.get("task"),
                                           "supplemental": r.get("supplemental") in (True, "true", "True")}
    else:
        for r in rows:
            if r.get("row_type") == "sample" and r.get("score_fullkv") not in (None, ""):
                scores[r["request_id"]] = {"score": float(r["score_fullkv"]),
                                           "task": r.get("task"),
                                           "supplemental": r.get("supplemental") in (True, "true", "True")}
    texts: dict[str, str] = {}
    log = ref_csv.parent / "e7_quality_log.jsonl"
    if log.exists():
        for r in X.load_jsonl(log):
            if r.get("arm") == "fullkv" and r.get("output_text") is not None:
                texts[r["request_id"]] = r["output_text"]
    else:
        print(f"[e8_quality] 警告：{log} 不存在，token-F1 主口径不可用（仅分数差）",
              flush=True)
    print(f"[e8_quality] FullKV 参照：{len(scores)} 个已解码成员"
          f"（含文本 {len(texts)}，supplemental "
          f"{sum(1 for v in scores.values() if v['supplemental'])}）", flush=True)
    return scores, texts


# ---------------------------------------------------------------- 抽样 ----
def stratified_members(cohorts: list, eligible: set[str], m: int, n: int,
                       allow_supplement: bool) -> tuple[list, list]:
    """(m 档内) 轮转铺开抽样 n 个成员；返回 (已解码子集命中, 需补跑成员)。

    确定性顺序：跨 cohort 按 member_idx 轮转（cohort 按 id 排序），保证跨群组
    分层且可复现；eligible 外成员仅在 allow_supplement 时补位（排在 eligible 之后）。
    """
    by_cohort: dict[str, list] = {}
    for cohort in cohorts:
        cid = cohort[0]["cohort_id"]
        ms = [r for r in cohort if int(r["member_idx"]) < m]
        if ms:
            by_cohort[cid] = ms
    ordered = []
    for i in range(max(len(v) for v in by_cohort.values())):
        for cid in sorted(by_cohort):
            if i < len(by_cohort[cid]):
                ordered.append(by_cohort[cid][i])
    hit = [r for r in ordered if r["request_id"] in eligible][:n]
    supp = []
    if len(hit) < n and allow_supplement:
        supp = [r for r in ordered if r["request_id"] not in eligible][: n - len(hit)]
    return hit, supp


# ---------------------------------------------------------------- FullKV 补跑 ----
@torch.inference_mode()
def decode_fullkv(model, tok, prompt_text: str, max_gen: int,
                  max_input_tokens: int | None = None) -> dict:
    """FullKV 对照臂：原生未压缩 cache 贪婪解码（口径同 e7_cohort_quality.py，
    为避免运行时依赖并行编写中的 e7 脚本而就地实现，逻辑逐行一致）。"""
    enc = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True)
    ids = enc["input_ids"]
    if ids and isinstance(ids[0], int):
        ids = [ids]
    ids = torch.tensor(ids, dtype=torch.long)
    if max_input_tokens and ids.shape[1] > max_input_tokens:
        half = max_input_tokens // 2
        ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
    ids = ids.cuda()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(ids, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
    gen = [int(cur.item())]
    for _ in range(max_gen - 1):
        out = model(cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
        t = int(cur.item())
        gen.append(t)
        if t >= STOP_TOKEN_MIN_ID:
            break
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000
    del cache, out
    torch.cuda.empty_cache()
    return {"output_ids": gen, "gen_len": len(gen), "tpot_ms": dt_ms / max(len(gen), 1)}


def supplement_fullkv(model, tok, req: dict, max_gen: int, ref_csv: Path,
                      max_input_tokens: int | None) -> dict:
    """补跑单成员 FullKV 解码并追加进 ref CSV 与 e7_quality_log.jsonl
    （supplemental=true；手册 §5.2 抽样约束显式允许，禁止非同题替代）。"""
    r = decode_fullkv(model, tok, req["prompt_text"], max_gen, max_input_tokens)
    text = tok.decode(r["output_ids"], skip_special_tokens=True)
    score = score_longbench(req["task"], text, req["gold_answers"])
    log_rec = {"request_id": req["request_id"], "arm": "fullkv", "task": req["task"],
               "cohort_id": req["cohort_id"], "member_idx": req["member_idx"],
               "m_quality": None, "gen_len": r["gen_len"], "tpot_ms": r["tpot_ms"],
               "max_gen": max_gen, "score": score, "output_text": text,
               "supplemental": True}
    X.append_jsonl(ref_csv.parent / "e7_quality_log.jsonl", log_rec)
    header = list(X.read_csv(ref_csv)[0].keys()) if ref_csv.exists() else None
    if header:
        row = {k: "" for k in header}
        row.update({"row_type": "sample", "request_id": req["request_id"],
                    "cohort_id": req["cohort_id"], "member_idx": req["member_idx"],
                    "task": req["task"], "max_gen": max_gen,
                    "score_fullkv": score, "gen_len_fullkv": r["gen_len"],
                    "supplemental": True})
        with open(ref_csv, "a", newline="", encoding="utf-8") as f:
            import csv as _csv
            _csv.DictWriter(f, fieldnames=header, extrasaction="ignore").writerow(row)
    print(f"[e8_quality] supplemental FullKV: {req['request_id']} score={score:.3f}",
          flush=True)
    return {"score": score, "task": req["task"], "text": text}


# ---------------------------------------------------------------- 主流程 ----
def load_done(log_path: Path) -> dict[tuple, dict]:
    done: dict[tuple, dict] = {}
    if log_path.exists():
        for r in X.load_jsonl(log_path):
            done[(int(r["m"]), float(r["eta"]), r["request_id"])] = r
    return done


def rebuild_csv(out_csv: Path, done: dict[tuple, dict]) -> None:
    """从样本级日志重建 e8_eta_quality.csv（逐样本 + 逐 (m,η) 汇总）。"""
    rows = []
    for (m, eta, rid) in sorted(done):
        rows.append(done[(m, eta, rid)])
    combos = sorted({(int(r["m"]), float(r["eta"])) for r in done.values()})
    for m, eta in combos:
        sub = [r for (mm, ee, _) , r in
               zip(done.keys(), done.values()) if mm == m and ee == eta]
        f1s = [r["token_f1_merge_vs_fullkv"] for r in sub
               if r.get("token_f1_merge_vs_fullkv") is not None]
        dn = [r["delta_score_norm"] for r in sub
              if r.get("delta_score_norm") is not None]
        dmean = sum(dn) / len(dn) if dn else None
        rows.append({
            "row_type": "summary", "m": m, "eta": eta, "n_samples": len(sub),
            "token_f1_merge_vs_fullkv_mean": sum(f1s) / len(f1s) if f1s else None,
            "token_f1_merge_vs_fullkv_min": min(f1s) if f1s else None,
            "delta_score_norm_mean": dmean,
            "delta_score_norm_min": min(dn) if dn else None,
            "delta_score_norm_max": max(dn) if dn else None,
            "pass_pm0.02": (abs(dmean) <= TOL) if dmean is not None else None,
        })
    X.write_csv(out_csv, rows,
                ["row_type", "m", "eta", "n_samples", "request_id", "cohort_id",
                 "member_idx", "task", "group_role", "max_gen", "gen_len",
                 "token_f1_merge_vs_fullkv", "token_f1_merge_vs_fullkv_mean",
                 "token_f1_merge_vs_fullkv_min",
                 "score_merge", "score_fullkv", "delta_score_raw",
                 "delta_score_norm", "delta_score_norm_mean", "delta_score_norm_min",
                 "delta_score_norm_max", "pass_pm0.02", "supplemental_ref"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m_list", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--eta_list", type=float, nargs="+",
                    default=[0.05, 0.10, 0.15, 0.20])
    ap.add_argument("--n_members", type=int, default=64)
    ap.add_argument("--ref", default="results/e7_cohort/e7_quality.csv",
                    help="E7 质量臂 CSV（FullKV 臂同题对照来源）")
    ap.add_argument("--out", default="results/e8_eta_cohort/e8_eta_quality.csv")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--workload", default=X.WORKLOAD_PATH)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--decode_micro_batch", type=int, default=4)
    ap.add_argument("--no_supplement", action="store_true",
                    help="禁止 FullKV 补跑（抽样框超出已解码集合即报错）")
    ap.add_argument("--max_cohorts", type=int, default=None, help="smoke 用")
    ap.add_argument("--max_input_tokens", type=int, default=None, help="smoke 用")
    ap.add_argument("--max_gen_cap", type=int, default=None, help="smoke 用")
    args = ap.parse_args()

    X.run_supplement_checks()
    out_csv = Path(args.out)
    out_dir = out_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_csv = Path(args.ref)
    if not ref_csv.exists():
        raise SystemExit(f"E7 质量臂参照 {ref_csv} 不存在——先跑 e7_cohort_quality.py")
    log_path = out_dir / "e8_eta_quality_log.jsonl"
    if not args.resume and log_path.exists():
        log_path.unlink()

    cohorts, _ = X.load_cohort_workload(args.workload)
    if args.max_cohorts:
        cohorts = cohorts[: args.max_cohorts]
    cohort_map = {c[0]["cohort_id"]: c for c in cohorts}
    ref_scores, ref_texts = load_fullkv_ref(ref_csv)
    done = load_done(log_path)

    model, tok = load_model()
    harness = CohortHarness(
        model, tok, out_jsonl=str(out_dir / "e8_prefill_log.jsonl"),
        experiment="e8_eta_quality", max_input_tokens=args.max_input_tokens)

    def max_gen_of(req: dict) -> int:
        g = DATASET2MAXLEN[req["task"]]
        return min(g, args.max_gen_cap) if args.max_gen_cap else g

    for m in args.m_list:
        for eta in args.eta_list:
            hit, supp = stratified_members(cohorts, set(ref_scores), m,
                                           args.n_members,
                                           allow_supplement=not args.no_supplement)
            if len(hit) + len(supp) < args.n_members:
                raise SystemExit(
                    f"(m={m},η={eta}) 可用成员不足：eligible 命中 {len(hit)} + "
                    f"补跑 {len(supp)} < {args.n_members}（--no_supplement 或负载不足）")
            # ---- FullKV 补跑（抽样约束的显式规则） ----
            for req in supp:
                rid = req["request_id"]
                if rid not in ref_scores:
                    info = supplement_fullkv(model, tok, req, max_gen_of(req),
                                             ref_csv, args.max_input_tokens)
                    ref_scores[rid] = {"score": info["score"], "task": info["task"],
                                       "supplemental": True}
                    ref_texts[rid] = info["text"]
            sampled = hit + supp
            pending = [r for r in sampled
                       if not (args.resume and (m, float(eta), r["request_id"]) in done)]
            # ---- merge 态在线重跑 + 解码（按 cohort 分组） ----
            by_cohort: dict[str, list] = {}
            for r in pending:
                by_cohort.setdefault(r["cohort_id"], []).append(r)
            for cid, reqs in sorted(by_cohort.items()):
                cohort = cohort_map[cid]
                g = harness.run_group(cohort, min(m, len(cohort)), eta=float(eta),
                                      require_caches=True)
                want = {r["request_id"] for r in reqs}
                sel = [st for st in g.members
                       if st.request["request_id"] in want]
                # 按 max_gen 同质分块解码（批内 n_steps 单一，eos 早停兜底）
                by_gen: dict[int, list] = {}
                for st in sel:
                    by_gen.setdefault(max_gen_of(st.request), []).append(st)
                for gen_cap, sts in sorted(by_gen.items()):
                    # _decode_members 自身无 inference_mode 装饰（模块既有接口，
                    # 由调用方提供上下文）；显式包裹，否则梯度图驻留每步 cache
                    # 会按 ~2 GiB/次泄漏，多组合同进程必 OOM（16GB 红线）
                    with torch.inference_mode():
                        res = harness._decode_members(
                            sts, gen_cap, micro_batch=args.decode_micro_batch,
                            stop_at_eos=True, group=g)
                    for st, rr in zip(sts, res):
                        req = st.request
                        rid = req["request_id"]
                        text = tok.decode(rr["output_ids"], skip_special_tokens=True)
                        ref = ref_scores[rid]
                        f1 = (X.token_f1(text, ref_texts[rid])
                              if rid in ref_texts else None)
                        rec = {
                            "row_type": "sample", "m": m, "eta": float(eta),
                            "request_id": rid, "cohort_id": cid,
                            "member_idx": st.member_idx, "task": req["task"],
                            "group_role": st.group_role, "max_gen": gen_cap,
                            "gen_len": rr["gen_len"],
                            "token_f1_merge_vs_fullkv": f1,
                            "score_merge": score_longbench(req["task"], text,
                                                           req["gold_answers"]),
                            "score_fullkv": ref["score"],
                            "supplemental_ref": bool(ref.get("supplemental")),
                            "output_text": text,
                        }
                        rec["delta_score_raw"] = rec["score_merge"] - ref["score"]
                        rec["delta_score_norm"] = (
                            X.norm_score(req["task"], rec["score_merge"])
                            - X.norm_score(req["task"], ref["score"]))
                        X.append_jsonl(log_path, rec)
                        done[(m, float(eta), rid)] = rec
                        print(f"[e8_quality] m={m} η={eta} {rid} "
                              f"f1={f1 if f1 is None else round(f1, 3)} "
                              f"Δnorm={rec['delta_score_norm']:.4f}", flush=True)
                print(f"[e8_quality] (m={m},η={eta}) cohort {cid} 完成", flush=True)
            print(f"[e8_quality] (m={m},η={eta}) 组合完成：抽样 {len(sampled)} "
                  f"（eligible {len(hit)} + supplemental {len(supp)}），"
                  f"本轮新跑 {len(pending)}", flush=True)
            rebuild_csv(out_csv, done)  # 逐组合落盘，中断也有部分结果

    rebuild_csv(out_csv, done)
    print("[e8_quality] DONE ->", out_csv, flush=True)


if __name__ == "__main__":
    main()
