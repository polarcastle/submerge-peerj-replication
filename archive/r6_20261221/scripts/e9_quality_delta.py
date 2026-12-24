#!/usr/bin/env python
"""E9 误判质量损失上限（增补手册 §5.3 测量项 4，对接 T12 mismerge_quality_bound）。

对每一对误判合并样本：成员分别以"合并态解码"与"独立压缩解码"各跑一遍，
报 token-F1 差（vs gold，取多 gold 最大值）的最坏值/均值——"最坏情况退化"
的直接测量，与 Theorem 2 的界呼应（§8.5 回填模板）。

误判对来源（优先级）：
  1. 真实误判：--decisions_dir 下 e9_decisions_sameq.jsonl /
     e9_decisions_mixed_full.jsonl 中 decision=merged 且 label=dissimilar 的对
     （sameq：对=（组锚, 非组锚成员）；mixed：对=（所并入组锚, 该请求）），
     forced=false；
  2. 强制合成检查：真实误判为空（或 --force_always）时，从 e9_pairs.jsonl 的
     dissimilar 对（sameq 模式）按种子 42 抽 --force_n 对，**绕过判据手工并入**
     （prefill 后直接调 merge_member，不算 s̄ 门控；s̄ 仍计算并落盘供分析），
     forced=true。真实误判与强制合成在输出 CSV 与汇总中分列（forced 列）。

口径：贪婪解码、停止=特殊 token id≥248044、max_gen=LongBench 官方
DATASET2MAXLEN（task 逐成员）。每个成员 prefill 两次（独立态 / 合并态各一，
BF16 贪婪前向确定性下二者逐字节一致；合并态在第二次 prefill 的 cache 上
就地 merge_member），合并态与独立态解码顺序固定（先独立后合并），
master（组锚）不测（其合并态=独立态，无信息，报告中注明）。

断点续跑：解码文本日志 e9_quality_delta_log.jsonl 按 (pair_id, request_id,
state) 跳过；cache 不可持久化，部分完成的对需重 prefill（3 次/对）。

用法（手册 §5.3）：
  python scripts/e9_quality_delta.py \
    --pairs_from results/e9_falsemerge/e9_pairs.jsonl \
    --out results/e9_falsemerge/e9_quality_delta.csv --resume
"""
import argparse
import json
import random
from pathlib import Path

import e8e9_common as X

X.setup_env()

import torch  # noqa: E402

from submerge.analysis.eta_sweep import mismerge_quality_bound  # noqa: E402
from submerge.eval.cohort_harness import CohortHarness  # noqa: E402
from submerge.eval.datasets import DATASET2MAXLEN  # noqa: E402
from submerge.eval.harness import load_model  # noqa: E402
from submerge.merge.merger import pair_principal_angle_score  # noqa: E402

from e9_falsemerge import make_member_state  # noqa: E402  (scripts/ 目录内互导)


class MismergeDecodeAdapter:
    """mismerge_quality_bound 的 harness 适配层（协议 decode_member(member, state)）。

    state ∈ {"merged", "independent"} → 该成员（对中非组锚一方）在合并态 /
    独立压缩态下的贪婪解码文本。对级准备（3 次 prefill + 强制合并 + 双臂解码）
    在首次访问该对时执行，结果落盘日志供续跑。
    """

    def __init__(self, model, tok, eta: float, max_input_tokens: int | None,
                 log_path: Path, max_gen_cap: int | None = None):
        self.model, self.tok = model, tok
        self.eta = eta
        self.max_gen_cap = max_gen_cap
        self.harness = CohortHarness(model, tok, out_jsonl=None,
                                     max_input_tokens=max_input_tokens)
        self.log_path = log_path
        self.pairs_index: dict[str, dict] = {}   # pair_id -> {"anchor": req, "member": req}
        self.s_bars: dict[str, float] = {}
        self.texts: dict[str, str] = {}          # "pair|rid|state" -> text
        if log_path.exists():
            for r in X.load_jsonl(log_path):
                self.texts[self._key(r["pair_id"], r["request_id"], r["state"])] = \
                    r["output_text"]

    @staticmethod
    def _key(pair_id: str, rid: str, state: str) -> str:
        return f"{pair_id}|{rid}|{state}"

    def register_pair(self, pair_id: str, anchor_req: dict, member_req: dict) -> None:
        self.pairs_index[pair_id] = {"anchor": anchor_req, "member": member_req}

    def _max_gen(self, member: dict) -> int:
        g = DATASET2MAXLEN[member["task"]]
        return min(g, self.max_gen_cap) if self.max_gen_cap else g

    def decode_member(self, member: dict, state: str) -> str:
        key = self._key(member["pair_id"], member["request_id"], state)
        if key in self.texts:
            return self.texts[key]
        self._prepare(member["pair_id"])
        return self.texts[key]

    @torch.inference_mode()
    def _prepare(self, pair_id: str) -> None:
        reqs = self.pairs_index[pair_id]
        anchor_req, member_req = reqs["anchor"], reqs["member"]
        rid = member_req["request_id"]
        h = self.harness
        dev = h._device
        max_gen = self._max_gen(member_req)
        st_anchor = make_member_state(h, anchor_req)
        st_ind = make_member_state(h, member_req)
        st_mrg = make_member_state(h, member_req)
        # s̄ 照常计算落盘（供分析；强制合并不据此门控）
        s_bar, _ = pair_principal_angle_score(
            st_mrg.req, st_anchor.req, list(st_mrg.cache.full_attn_layers))
        self.s_bars[pair_id] = float(s_bar)

        def decode_and_log(st, state: str) -> None:
            key = self._key(pair_id, rid, state)
            if key in self.texts:
                return
            # 显式 inference_mode：_decode_members 无装饰器，梯度图驻留会泄漏
            with torch.inference_mode():
                res = h._decode_members([st], max_gen, micro_batch=1,
                                        stop_at_eos=True, group=None)
            text = self.tok.decode(res[0]["output_ids"], skip_special_tokens=True)
            self.texts[key] = text
            X.append_jsonl(self.log_path, {
                "pair_id": pair_id, "request_id": rid, "state": state,
                "gen_len": res[0]["gen_len"], "output_text": text})

        decode_and_log(st_ind, "independent")   # 独立压缩态（cache 未触碰）
        h._merge_into_master(st_mrg, st_anchor, self.eta, dev)  # 强制并入
        decode_and_log(st_mrg, "merged")
        for st in (st_anchor, st_ind, st_mrg):
            st.cache = None
        h._empty_cache()


def collect_real_mismerges(decisions_dir: Path) -> list[dict]:
    """真实误判对（decision=merged 且 label=dissimilar），forced=false。"""
    out = []
    p_sameq = decisions_dir / "e9_decisions_sameq.jsonl"
    if p_sameq.exists():
        for d in X.load_jsonl(p_sameq):
            if d["decision"] == "merged" and d["label"] == "dissimilar":
                out.append({"pair_id": d["pair_id"], "mode": "sameq_diffdoc",
                            "anchor_rid": d["master_request_id"],
                            "member_rid": d["request_id"], "s_bar": d.get("s_bar")})
    p_mixed = decisions_dir / "e9_decisions_mixed_full.jsonl"
    if p_mixed.exists():
        for d in X.load_jsonl(p_mixed):
            if d["decision"] == "merged" and d["label"] == "dissimilar":
                out.append({"pair_id": f"real_{d['request_id']}",
                            "mode": "mixed_noise",
                            "anchor_rid": d["anchor_request_id"],
                            "member_rid": d["request_id"], "s_bar": d.get("s_bar")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_from", default=X.E9_PAIRS_PATH, help="只读 ground truth")
    ap.add_argument("--decisions_dir", default="results/e9_falsemerge/")
    ap.add_argument("--workload", default=X.WORKLOAD_E9_PATH)
    ap.add_argument("--force_n", type=int, default=8,
                    help="强制合成检查对数（真实误判为空时启用）")
    ap.add_argument("--force_always", action="store_true",
                    help="即使存在真实误判也执行强制合成检查")
    ap.add_argument("--eta", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/e9_falsemerge/e9_quality_delta.csv")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max_input_tokens", type=int, default=None, help="smoke 用")
    ap.add_argument("--max_gen_cap", type=int, default=None, help="smoke 用")
    args = ap.parse_args()

    X.run_supplement_checks()
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_csv.parent / "e9_quality_delta_log.jsonl"

    wl_by_id = {r["request_id"]: r for r in X.load_jsonl(args.workload)}
    pairs_all = X.load_jsonl(args.pairs_from)

    real = collect_real_mismerges(Path(args.decisions_dir))
    pair_specs = [{"pair_id": p["pair_id"], "anchor_rid": p["anchor_rid"],
                   "member_rid": p["member_rid"], "forced": False,
                   "s_bar": p.get("s_bar")} for p in real]
    if not real or args.force_always:
        sdd = [p for p in pairs_all if p["mode"] == "sameq_diffdoc"]
        rng = random.Random(args.seed)
        forced = rng.sample(sdd, min(args.force_n, len(sdd)))
        for p in forced:
            pair_specs.append({"pair_id": p["pair_id"],
                               "anchor_rid": p["request_id_a"],
                               "member_rid": p["request_id_b"],
                               "forced": True, "s_bar": None})
        print(f"[e9_qd] 真实误判 {len(real)} 对；强制合成检查 {len(forced)} 对"
              f"（forced=true，{'误判率为 0 的最坏情况直接测量' if not real else '--force_always'}）",
              flush=True)
    else:
        print(f"[e9_qd] 真实误判 {len(real)} 对（forced=false）", flush=True)
    if not pair_specs:
        raise SystemExit("无真实误判且 --force_n=0：无可测对")

    model, tok = load_model()
    adapter = MismergeDecodeAdapter(model, tok, args.eta, args.max_input_tokens,
                                    log_path, max_gen_cap=args.max_gen_cap)
    mm_pairs = []
    for spec in pair_specs:
        member_req = wl_by_id[spec["member_rid"]]
        adapter.register_pair(spec["pair_id"], wl_by_id[spec["anchor_rid"]], member_req)
        mm_pairs.append({
            "pair_id": spec["pair_id"],
            "forced": spec["forced"],
            "s_bar": spec.get("s_bar"),
            "members": [{"request_id": member_req["request_id"],
                         "pair_id": spec["pair_id"],
                         "gold_answers": member_req["gold_answers"]}],
            # master（组锚）合并态=独立态，无信息，不测（docstring 口径）
        })

    result = mismerge_quality_bound(mm_pairs, adapter, out_csv=None)
    # 回填实测 s̄（真实误判优先取判定日志值；forced 对取 adapter 实测）并落盘 CSV
    for row in result["rows"]:
        if row["s_bar"] is None:
            row["s_bar"] = adapter.s_bars.get(row["pair_id"])
    from submerge.analysis.eta_sweep import _write_csv
    _write_csv(str(out_csv), result["rows"])
    X.dump_json(out_csv.parent / "e9_quality_delta_summary.json", {
        "note": ("误判质量损失上限汇总；real=真实误判（forced=false），"
                 "forced=强制合成检查（forced=true）；token_f1_drop = "
                 "F1_independent − F1_merged（正值=合并致损）；"
                 "mismerge_quality_worst 取真实误判优先、否则 forced（§6.2）"),
        "real": result["real"], "forced": result["forced"],
        "mismerge_quality_worst": result["mismerge_quality_worst"],
        "s_bars": adapter.s_bars})
    print(f"[e9_qd] real worst/mean drop: {result['real']['worst_token_f1_drop']}/"
          f"{result['real']['mean_token_f1_drop']}；forced worst/mean: "
          f"{result['forced']['worst_token_f1_drop']}/"
          f"{result['forced']['mean_token_f1_drop']}", flush=True)
    print(f"[e9_qd] mismerge_quality_worst={result['mismerge_quality_worst']} "
          f"-> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
