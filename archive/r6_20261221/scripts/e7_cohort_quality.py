#!/usr/bin/env python

"""E7 质量臂（增补手册 §5.1 (c)）：组内成员独立解码 + FullKV 同题对照。

口径：
  - 分层抽样：每任务 ≥ --n_per_task 个成员样本（同一 LongBench 样本的不同改写
    成员视为不同样本逐条记录；按 cohort 轮转铺开保证跨群组分层，固定种子 42）；
  - merge 臂：成员在其群组合并存储态下独立解码（T11 批量重构解码，
    apply_chat_template(enable_thinking=False)，贪婪，停止=任一特殊 token
    id≥248044，max_gen 按 LongBench 官方 DATASET2MAXLEN）；
  - fullkv 臂：同题同文档、未压缩原生 cache 解码（对照）；
  - compress 臂（可选，arms 含 "compress" 时）：成员单例组仅压缩解码，
    供 merge vs 仅压缩 token-F1 附记（与 Table 3 口径一致）；
  - 评分：LongBench 官方指标（score_longbench；gov_report=Rouge-L×100，
    qasper=F1）；逐样本 + 汇总同文件（row_type=sample/summary）。

断点续跑：样本级 JSONL（e7_quality_log.jsonl，与 --out 同目录）按
(request_id, arm) 跳过；prefill 复用主实验日志（e7_main_log.jsonl，四元组）。
E8 兼容：汇总行含 supplemental 列（E8 追加的 FullKV 补跑样本标 true）。

用法（手册 §5.1）：
  python scripts/e7_cohort_quality.py --tasks gov_report qasper --n_per_task 100 \
    --arms merge fullkv --out results/e7_cohort/e7_quality.csv --resume
smoke：
  python scripts/e7_cohort_quality.py --tasks gov_report qasper --n_per_task 1 \
    --arms merge fullkv compress --out /tmp/e7_smoke/e7_quality.csv \
    --m_quality 2 --max_cohorts 2 --max_input_tokens 1024 --max_gen_cap 8 --resume

运维说明：管道落日志请用 `set -o pipefail`（`... 2>&1 | tee log` 会吞掉
python 的信号/非零退出码；2026-08-25 并发探针 OOM-kill 出现 exit_code=0 假象即源于此）。
"""
import argparse
import json
import random
import time
from pathlib import Path

import e7_common as C

C.setup_env()

import torch  # noqa: E402

from submerge.eval.cohort_harness import CohortHarness, STOP_TOKEN_MIN_ID  # noqa: E402
from submerge.eval.datasets import DATASET2MAXLEN, score_longbench  # noqa: E402
from submerge.eval.harness import load_model  # noqa: E402

ARMS_ALL = ("merge", "fullkv", "compress")


@torch.inference_mode()
def decode_fullkv(model, tok, prompt_text: str, max_gen: int,
                  max_input_tokens: int | None = None) -> dict:
    """FullKV 对照臂：原生未压缩 cache，贪婪解码，任一特殊 token（≥248044）停。"""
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
    return {"output_ids": gen, "gen_len": len(gen),
            "tpot_ms": dt_ms / max(len(gen), 1)}


def stratified_sample(cohorts: list, tasks: list[str], n_per_task: int,
                      seed: int = 42) -> dict[str, list]:
    """每任务分层抽样 n_per_task 个成员：按 cohort 轮转铺开（跨群组分层）。"""
    rng = random.Random(seed)
    out: dict[str, list] = {}
    for t in tasks:
        by_c: dict[str, list] = {}
        for cohort in cohorts:
            for r in cohort:
                if r["task"] == t:
                    by_c.setdefault(r["cohort_id"], []).append(r)
        keys = sorted(by_c)
        rng.shuffle(keys)
        interleaved = []
        for i in range(max((len(v) for v in by_c.values()), default=0)):
            for k in keys:
                if i < len(by_c[k]):
                    interleaved.append(by_c[k][i])
        out[t] = interleaved[:n_per_task]
    return out


def load_done(log_path: Path) -> dict[str, dict]:
    """样本级日志 → {request_id: {arm: record}}（断点续跑与 CSV 重建共用）。"""
    done: dict[str, dict] = {}
    if log_path.exists():
        for line in open(log_path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            done.setdefault(r["request_id"], {})[r["arm"]] = r
    return done


def rebuild_csv(out_csv: Path, done: dict[str, dict], tasks: list[str],
                gold_of: dict[str, tuple], max_gen_of: dict[str, int]) -> None:
    """从样本级日志重建 e7_quality.csv（逐样本 + 逐任务汇总）。"""
    rows = []
    for rid in sorted(done):
        arms = done[rid]
        task, gold = gold_of.get(rid, (arms.get("merge", {}).get("task"), []))
        texts = {a: r.get("output_text", "") for a, r in arms.items()}
        scores = {a: r.get("score") for a, r in arms.items()}
        sm, sf = scores.get("merge"), scores.get("fullkv")
        row = {
            "row_type": "sample", "request_id": rid,
            "cohort_id": next(iter(arms.values())).get("cohort_id"),
            "member_idx": next(iter(arms.values())).get("member_idx"),
            "task": task, "max_gen": max_gen_of.get(rid),
            "score_merge": sm, "score_fullkv": sf,
            "score_compress": scores.get("compress"),
            "delta_merge_minus_fullkv": (sm - sf) if sm is not None and sf is not None else None,
            "token_f1_merge_vs_fullkv": (C.token_f1(texts["merge"], texts["fullkv"])
                                         if texts.get("merge") and texts.get("fullkv") else None),
            "token_f1_merge_vs_compress": (C.token_f1(texts["merge"], texts["compress"])
                                           if texts.get("merge") and texts.get("compress") else None),
            "gen_len_merge": arms.get("merge", {}).get("gen_len"),
            "gen_len_fullkv": arms.get("fullkv", {}).get("gen_len"),
            "gen_len_compress": arms.get("compress", {}).get("gen_len"),
            "supplemental": next(iter(arms.values())).get("supplemental", False),
        }
        rows.append(row)
    # 汇总（逐任务 + ALL）：均值/差值分布（含尾部 min/max，禁止只报均值）
    for task in tasks + ["ALL"]:
        sub = [r for r in rows if r["row_type"] == "sample"
               and (task == "ALL" or r["task"] == task)]
        paired = [r for r in sub if r["delta_merge_minus_fullkv"] is not None]
        if not sub:
            continue

        def _mean(key, rs=sub):
            xs = [r[key] for r in rs if r.get(key) is not None]
            return sum(xs) / len(xs) if xs else None

        deltas = [r["delta_merge_minus_fullkv"] for r in paired]
        rows.append({
            "row_type": "summary", "task": task, "n_samples": len(sub),
            "n_paired": len(paired),
            "score_merge": _mean("score_merge"), "score_fullkv": _mean("score_fullkv"),
            "score_compress": _mean("score_compress"),
            "delta_merge_minus_fullkv": (sum(deltas) / len(deltas)) if deltas else None,
            "delta_std": (sum((d - sum(deltas) / len(deltas)) ** 2 for d in deltas)
                          / len(deltas)) ** 0.5 if deltas else None,
            "delta_min": min(deltas) if deltas else None,
            "delta_max": max(deltas) if deltas else None,
            "token_f1_merge_vs_fullkv": _mean("token_f1_merge_vs_fullkv"),
            "token_f1_merge_vs_compress": _mean("token_f1_merge_vs_compress"),
            "supplemental": None,
        })
    C.write_csv(out_csv, rows,
                ["row_type", "request_id", "cohort_id", "member_idx", "task",
                 "max_gen", "n_samples", "n_paired",
                 "score_merge", "score_fullkv", "score_compress",
                 "delta_merge_minus_fullkv", "delta_std", "delta_min", "delta_max",
                 "token_f1_merge_vs_fullkv", "token_f1_merge_vs_compress",
                 "gen_len_merge", "gen_len_fullkv", "gen_len_compress",
                 "supplemental"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["gov_report", "qasper"])
    ap.add_argument("--n_per_task", type=int, default=100)
    ap.add_argument("--arms", nargs="+", default=["merge", "fullkv"],
                    choices=list(ARMS_ALL))
    ap.add_argument("--out", default="results/e7_cohort/e7_quality.csv")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--workload", default=C.WORKLOAD_PATH)
    ap.add_argument("--m_quality", type=int, default=32,
                    help="质量臂解码所基于的组规模（默认满编 32）")
    ap.add_argument("--eta", type=float, default=0.15)
    ap.add_argument("--decode_micro_batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_cohorts", type=int, default=None, help="smoke 用")
    ap.add_argument("--max_input_tokens", type=int, default=None, help="smoke 用")
    ap.add_argument("--max_gen_cap", type=int, default=None,
                    help="smoke 用：解码步数上限（正式跑勿设，按 LongBench 官方 max_gen）")
    args = ap.parse_args()

    C.run_supplement_checks()
    out_csv = Path(args.out)
    out_dir = out_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "e7_quality_log.jsonl"
    if not args.resume and log_path.exists():
        log_path.unlink()

    cohorts, _ = C.load_workload(args.workload)
    if args.max_cohorts:
        cohorts = cohorts[: args.max_cohorts]
    sampled = stratified_sample(cohorts, args.tasks, args.n_per_task, seed=args.seed)

    # 与主实验解码清单对账（若存在）
    manifest_path = out_dir / "e7_decode_manifest.json"
    if manifest_path.exists():
        manifest = json.load(open(manifest_path))
        mset = set()
        for t in args.tasks:
            mset.update(manifest["tasks"].get(t, []))
        missing = [r["request_id"] for t in args.tasks for r in sampled[t]
                   if r["request_id"] not in mset]
        assert not missing, f"抽样成员不在主实验解码清单中: {missing[:5]}"
        print("[e7_quality] 与 e7_decode_manifest.json 对账 OK", flush=True)
    else:
        print("[e7_quality] 警告：未找到 e7_decode_manifest.json，跳过对账", flush=True)

    by_id = {r["request_id"]: r for t in args.tasks for r in sampled[t]}
    gold_of = {rid: (r["task"], r["gold_answers"]) for rid, r in by_id.items()}
    max_gen_of = {rid: min(DATASET2MAXLEN[r["task"]], args.max_gen_cap)
                  if args.max_gen_cap else DATASET2MAXLEN[r["task"]]
                  for rid, r in by_id.items()}

    done = load_done(log_path)

    def is_done(rid: str, arm: str) -> bool:
        return args.resume and arm in done.get(rid, {})

    def append_rec(rec: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done.setdefault(rec["request_id"], {})[rec["arm"]] = rec

    model, tok = load_model()
    harness = CohortHarness(
        model, tok, out_jsonl=str(out_dir / C.MAIN_LOG_NAME),
        experiment="e7_cohort", max_input_tokens=args.max_input_tokens)

    def score_and_log(req: dict, arm: str, output_ids: list[int], gen_len: int,
                      tpot_ms=None) -> None:
        text = tok.decode(output_ids, skip_special_tokens=True)
        rec = {
            "request_id": req["request_id"], "arm": arm, "task": req["task"],
            "cohort_id": req["cohort_id"], "member_idx": req["member_idx"],
            "m_quality": args.m_quality if arm == "merge" else None,
            "gen_len": gen_len, "tpot_ms": tpot_ms,
            "max_gen": max_gen_of[req["request_id"]],
            "score": score_longbench(req["task"], text, req["gold_answers"]),
            "output_text": text, "supplemental": False,
        }
        append_rec(rec)
        print(f"[e7_quality] {req['request_id']} arm={arm} "
              f"score={rec['score']:.3f} gen_len={gen_len}", flush=True)

    arms = list(args.arms)
    # ---- merge 臂：按 cohort 分组跑合并流水线，仅解码抽样成员 ----
    if "merge" in arms:
        by_cohort: dict[str, list] = {}
        for t in args.tasks:
            for r in sampled[t]:
                if not is_done(r["request_id"], "merge"):
                    by_cohort.setdefault(r["cohort_id"], []).append(r)
        cohort_map = {c[0]["cohort_id"]: c for c in cohorts}
        for ci, (cid, reqs) in enumerate(sorted(by_cohort.items())):
            cohort = cohort_map[cid]
            g = harness.run_group(cohort, min(args.m_quality, len(cohort)),
                                  eta=args.eta, require_caches=True)
            want = {r["request_id"] for r in reqs}
            sel = [st for st in g.members
                   if st.request["request_id"] in want]
            res = harness._decode_members(sel, max_gen_of[sel[0].request["request_id"]],
                                          micro_batch=args.decode_micro_batch,
                                          stop_at_eos=True, group=g)
            for st, r in zip(sel, res):
                score_and_log(st.request, "merge", r["output_ids"], r["gen_len"],
                              tpot_ms=r["tpot_ms"])
            print(f"[e7_quality] merge arm cohort {ci + 1}/{len(by_cohort)} done",
                  flush=True)
    # ---- compress 臂（附记用）：成员单例组仅压缩解码 ----
    if "compress" in arms:
        for t in args.tasks:
            for req in sampled[t]:
                rid = req["request_id"]
                if is_done(rid, "compress"):
                    continue
                w = dict(req, cohort_id=rid)
                g = harness.run_group([w], 1, eta=args.eta, require_caches=True)
                res = harness._decode_members(g.members, max_gen_of[rid],
                                              micro_batch=1, stop_at_eos=True, group=g)
                score_and_log(req, "compress", res[0]["output_ids"], res[0]["gen_len"],
                              tpot_ms=res[0]["tpot_ms"])
    # ---- fullkv 臂：同题同文档原生解码（对照） ----
    if "fullkv" in arms:
        harness._ensure_unpatched()
        for t in args.tasks:
            for req in sampled[t]:
                rid = req["request_id"]
                if is_done(rid, "fullkv"):
                    continue
                r = decode_fullkv(model, tok, req["prompt_text"], max_gen_of[rid],
                                  max_input_tokens=args.max_input_tokens)
                score_and_log(req, "fullkv", r["output_ids"], r["gen_len"],
                              tpot_ms=r["tpot_ms"])

    rebuild_csv(out_csv, done, args.tasks, gold_of, max_gen_of)
    print("[e7_quality] DONE ->", out_csv, flush=True)


if __name__ == "__main__":
    main()
