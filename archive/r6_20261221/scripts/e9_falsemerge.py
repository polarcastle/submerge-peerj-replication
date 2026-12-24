#!/usr/bin/env python
"""E9 问题主导负载的误判率（增补手册 §5.3）：受控近似真实噪声负载上实测
误判合并率（false-merge rate）与 fallback 正确触发率。

两个子模式（负载为 T10 冻结产物 data/cohort/workload_e9.jsonl + 只读
results/e9_falsemerge/e9_pairs.jsonl 的构造 ground truth，不经模型推断）：

--mode sameq_diffdoc（E9-a）：
  96 对"同题不同文"，每对作为 2 成员组跑完整 T11 流水线（prefill → 组锚
  谱能量选择 → 嵌入粗筛 τ_e → 主夹角精判 τ → 合并/回退 → 记账），非组锚
  成员的判定即该对决策；逐对判定日志（s̄、决策、组归属）落盘
  e9_decisions_sameq.jsonl；调 T12 false_merge_stats 出误判率点估计 +
  Wilson 95% CI（附 Clopper-Pearson 参照），fmr+ftr=1 对账断言由其内置。

--mode mixed_noise（E9-b）：
  200 条 70/30 混合噪声流按文件顺序做**流式合并流水线**：每条请求 prefill →
  对全部活跃组锚嵌入粗筛（取最优）→ 过 τ_e 则主夹角精判 → s̄≥τ 并入该组，
  否则回退独立压缩并自立为新组锚（merge_member 不修改组锚状态，merger.py
  接口保证）。判定日志 e9_decisions_mixed_full.jsonl（全量，含锚初始化与
  先到对成员等不计入统计的记录，stats_eligible 标记）+
  e9_decisions_mixed_stats.jsonl（统计子集）+ e9_labels_mixed.jsonl
  （构造 ground truth：gen_meta.e9_label，对与 e9_pairs.jsonl 交叉断言一致）。
  另输出：
  - 退化下界复核（§5.3 测量项 5）：全部未合并请求 req_bytes 与"仅单请求压缩"
    解析式 independent_compressed_bytes 逐点对账（fallback 不触碰 cache，
    与独立压缩逐字节同构，此为独立计算路径的交叉核验；质量侧同一 cache
    解码逐字节相同，属构造性恒等，报告中注明）；
  - 全负载 c_eff 与"纯压缩 + 零误判"理想线差距：30 个真相似对逐一跑隔离
    2 成员组（probe harness，独立日志 e9_pair_probe_log.jsonl 可断点续跑；
    判定明细 e9_pair_probe_decisions.jsonl 仅作诊断，不入统计）量测合并字节，
    理想线 = Σ 全请求独立压缩字节 − Σ 真对实测合并节省。

统计口径（stats_eligible=false 不计入）：(i) 首条请求（无组锚可判）；
(ii) 相似对中**先到**的成员（无对端组锚可并，回退是正确行为）。相似对
成员并入**错组**（组锚 doc 不同）单列诊断 similar_merged_into_wrong_group；
construction 标签为 dissimilar 但与组锚同文档（T10 噪声流允许独立请求与
相似对共享 doc）的误判单列 false_merge_same_doc_with_anchor 诊断。

输出：results/e9_falsemerge/e9_main.csv（按 mode 分区更新：metric 行 =
误判率/fallback 触发率/miss rate 点估计 + Wilson CI；confusion 行；
mixed 另有 storage 行）。

用法（手册 §5.3）：
  python scripts/e9_falsemerge.py --mode sameq_diffdoc --pairs 96 \
    --out results/e9_falsemerge/ --resume
  python scripts/e9_falsemerge.py --mode mixed_noise --n 200 --sim_ratio 0.30 \
    --seed 42 --out results/e9_falsemerge/ --resume
smoke：--max_pairs 4 / --max_requests 12 --max_probes 2 --max_input_tokens 1024

断点续跑说明：sameq 与 mixed 的 probe 由 CohortHarness 四元组日志续跑；
mixed 主流水线为单次流式扫描，已完成全量（流日志条数 == 流长度）时
--resume 跳过重算直接聚合，部分完成则整体重跑（prefill 无法中间态恢复，
如实说明）。
"""
import argparse
import json
import time
from pathlib import Path

import e8e9_common as X

X.setup_env()

import torch  # noqa: E402

from submerge.constants import CONFIGS, FULL_ATTN_LAYERS, HEAD_DIM, NUM_KV_HEADS  # noqa: E402
from submerge.analysis.eta_sweep import (false_merge_stats,  # noqa: E402
                                         independent_compressed_bytes)
from submerge.eval.cohort_harness import (CohortHarness, MemberState, _move_cache)  # noqa: E402
from submerge.eval.harness import load_model  # noqa: E402
from submerge.merge.merger import CompressedReq, pair_principal_angle_score  # noqa: E402

E9_MAIN_FIELDS = ["mode", "section", "metric", "estimate", "k", "n",
                  "ci95_wilson_low", "ci95_wilson_high",
                  "ci95_clopper_pearson_low", "ci95_clopper_pearson_high", "note"]


def _layer_compressor(cache, layer_idx: int):
    return cache.layers[layer_idx].compressor


@torch.inference_mode()
def make_member_state(harness: CohortHarness, req: dict):
    """单请求 prefill → MemberState（与 run_group 阶段 1 同构）。

    显式 inference_mode：run_group 自带装饰器而本函数没有——grad 模式 prefill
    会让 autograd 驻留全部激活（1024 token 前向 ≈7 GiB），必然 OOM。
    """
    cache, prefill_ms, next_tok = harness._prefill_member(req)
    st = MemberState(request=req, member_idx=int(req.get("member_idx", 0)),
                     cache=cache, input_len=cache.get_seq_length(),
                     next_token=next_tok)
    st.decision_overhead["prefill_ms"] = prefill_ms
    comps = {l: _layer_compressor(cache, l) for l in cache.full_attn_layers}
    st.req = CompressedReq(str(req["request_id"]), str(req.get("question_text") or ""),
                           comps)
    return st


def update_e9_main(out_dir: Path, mode: str, new_rows: list[dict]) -> None:
    """按 mode 分区更新 e9_main.csv（其他 mode 的行保留）。"""
    path = out_dir / "e9_main.csv"
    rows = []
    if path.exists():
        rows = [r for r in X.read_csv(path) if r.get("mode") != mode]
    rows.extend(new_rows)
    X.write_csv(path, rows, E9_MAIN_FIELDS)


def stats_to_rows(mode: str, stats: dict, extra_rows: list[dict]) -> list[dict]:
    rows = []
    for name, mt in stats["metrics"].items():
        rows.append({"mode": mode, "section": "metric", "metric": name,
                     "estimate": mt["estimate"], "k": mt["k"], "n": mt["n"],
                     "ci95_wilson_low": mt["ci95_wilson"][0],
                     "ci95_wilson_high": mt["ci95_wilson"][1],
                     "ci95_clopper_pearson_low": mt["ci95_clopper_pearson"][0],
                     "ci95_clopper_pearson_high": mt["ci95_clopper_pearson"][1],
                     "note": "点估计 + Wilson 95% CI（主口径）；Clopper-Pearson 为参照"})
    for truth, cols in stats["confusion_matrix"].items():
        for decision, cnt in cols.items():
            rows.append({"mode": mode, "section": "confusion",
                         "metric": f"{truth}/{decision}", "estimate": cnt})
    rows.extend(extra_rows)
    return rows


# ================================================================ E9-a 同题不同文 ----
def run_sameq(args, out_dir: Path, wl_by_id: dict, pairs_all: list[dict]) -> None:
    pairs = [p for p in pairs_all if p["mode"] == "sameq_diffdoc"]
    pairs.sort(key=lambda p: p["pair_id"])
    if args.pairs is not None:
        assert len(pairs) >= args.pairs, f"负载仅 {len(pairs)} 对 < --pairs {args.pairs}"
        pairs = pairs[: args.pairs]
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    print(f"[e9_sameq] {len(pairs)} 对", flush=True)

    model, tok = load_model()
    harness = CohortHarness(model, tok, out_jsonl=str(out_dir / "e9_sameq_log.jsonl"),
                            experiment="e9_falsemerge_sameq",
                            max_input_tokens=args.max_input_tokens)

    decisions = []
    t_all = time.perf_counter()
    for pi, p in enumerate(pairs):
        pid = p["pair_id"]
        assert p["doc_id_a"] != p["doc_id_b"], f"{pid} 文档对相同——负载构造异常"
        ra, rb = wl_by_id[p["request_id_a"]], wl_by_id[p["request_id_b"]]
        cohort = [dict(ra, cohort_id=pid, member_idx=0),
                  dict(rb, cohort_id=pid, member_idx=1)]
        g = harness.run_group(cohort, 2, eta=args.eta)  # 续跑走日志快速路径
        non_master = [st for st in g.members if st.group_role != "master"]
        assert len(non_master) == 1
        st = non_master[0]
        master = next(s for s in g.members if s.group_role == "master")
        decisions.append({
            "pair_id": pid, "request_id": X_req_id(st),
            "master_request_id": X_req_id(master),
            "decision": "merged" if st.merge_hit else "fallback",
            "s_bar": st.s_bar, "coarse_recall_pass": st.coarse_recall_pass,
            "group_role": st.group_role, "group_id": pid,
            "label": p["label"],
            "doc_id_a": p["doc_id_a"], "doc_id_b": p["doc_id_b"],
            "input_len": st.input_len, "req_bytes": st.req_bytes,
            "group_total_bytes": g.group_total_bytes,
        })
        if (pi + 1) % 8 == 0 or pi + 1 == len(pairs):
            print(f"[e9_sameq] {pi + 1}/{len(pairs)} "
                  f"({(time.perf_counter() - t_all) / 60:.1f} min)", flush=True)

    dec_path = out_dir / "e9_decisions_sameq.jsonl"
    with open(dec_path, "w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    n_merged = sum(1 for d in decisions if d["decision"] == "merged")
    print(f"[e9_sameq] 判定完成：merged {n_merged}/{len(decisions)} -> {dec_path}",
          flush=True)

    stats = false_merge_stats(str(dec_path), args.pairs_file)
    extra = [{"mode": "sameq_diffdoc", "section": "diagnostic",
              "metric": "false_merge_s_bars",
              "estimate": json.dumps(stats["false_merge_s_bars"]),
              "note": "误判对逐个 s̄（§5.3：>2% 时逐个列出；此处无论大小全量列出）"},
             {"mode": "sameq_diffdoc", "section": "diagnostic",
              "metric": "mean_group_bytes_per_token",
              "estimate": (sum(d["group_total_bytes"] for d in decisions)
                           / sum(2 * d["input_len"] for d in decisions)),
              "note": "2 成员组平均等效字节（B/token，信息项）"}]
    update_e9_main(out_dir, "sameq_diffdoc",
                   stats_to_rows("sameq_diffdoc", stats, extra))
    print(f"[e9_sameq] false_merge_rate={stats['false_merge_rate']} "
          f"fallback_trigger_rate={stats['fallback_trigger_rate']} "
          f"(判据：fmr ≤ 2%；fmr+ftr=1 对账由 false_merge_stats 内置断言)", flush=True)


def X_req_id(st: MemberState) -> str:
    r = st.request
    return str(r["request_id"] if isinstance(r, dict) else r.request_id)


# ================================================================ E9-b 混合噪声流 ----
def run_mixed(args, out_dir: Path, wl: list[dict], pairs_all: list[dict]) -> None:
    stream = [r for r in wl if r["role"] == "noise"]  # 文件序即打乱后请求流
    sim_pairs = [p for p in pairs_all if p["mode"] == "mixed_noise"]
    # ---- 负载构成对账（负载冻结；--n/--sim_ratio 为声明性参数） ----
    if args.max_requests is None:
        assert len(stream) == args.n, f"噪声流 {len(stream)} 条 != --n {args.n}"
        expect_pairs = int(round(args.n * args.sim_ratio / 2))
        assert len(sim_pairs) == expect_pairs, \
            f"相似对 {len(sim_pairs)} != round({args.n}×{args.sim_ratio}/2)={expect_pairs}"
    else:
        stream = stream[: args.max_requests]
        print(f"[e9_mixed] smoke：截断流 {len(stream)} 条（构成对账跳过）", flush=True)
    mate_of: dict[str, tuple[str, str]] = {}
    for p in sim_pairs:
        mate_of[p["request_id_a"]] = (p["pair_id"], p["request_id_b"])
        mate_of[p["request_id_b"]] = (p["pair_id"], p["request_id_a"])
    pair_label = {p["pair_id"]: p["label"] for p in sim_pairs}
    for r in stream:  # gen_meta.e9_label 与 pairs 文件交叉一致（构造 ground truth）
        pid = r["gen_meta"].get("pair_id")
        if pid is not None:
            assert pair_label.get(pid) == r["gen_meta"]["e9_label"] == "similar", \
                f"{r['request_id']} 标签与 e9_pairs.jsonl 不一致"
        else:
            assert r["gen_meta"].get("e9_label") == "dissimilar"

    stream_log = out_dir / "e9_mixed_stream_log.jsonl"
    detail_json = out_dir / "e9_mixed_detail.json"
    done_ids = set()
    if args.resume and stream_log.exists():
        done_ids = {r["request_id"] for r in X.load_jsonl(stream_log)}
    if args.resume and len(done_ids) >= len(stream) and detail_json.exists():
        print(f"[e9_mixed] 流式流水线已完成（{len(done_ids)} 条），直接聚合", flush=True)
        decisions = X.load_jsonl(stream_log)
        detail = json.load(open(detail_json))
    else:
        if done_ids:
            print(f"[e9_mixed] 警告：流日志部分完成（{len(done_ids)}/{len(stream)}），"
                  f"prefill 中间态不可恢复，整体重跑（覆盖流日志）", flush=True)
            done_ids = set()
        decisions, detail = _run_mixed_stream(args, out_dir, stream, mate_of,
                                              sim_pairs, stream_log, detail_json)

    # ---- 统计子集 + 标签文件 ----
    stats_recs, labels = [], []
    for d in decisions:
        if not d["stats_eligible"]:
            continue
        rec = {"request_id": d["request_id"], "decision": d["decision"],
               "s_bar": d["s_bar"]}
        if d["pair_id"]:
            rec["pair_id"] = d["pair_id"]
            labels.append({"pair_id": d["pair_id"], "label": "similar"})
        else:
            labels.append({"request_id": d["request_id"], "label": "dissimilar"})
        stats_recs.append(rec)
    stats_path = out_dir / "e9_decisions_mixed_stats.jsonl"
    labels_path = out_dir / "e9_labels_mixed.jsonl"
    with open(stats_path, "w", encoding="utf-8") as f:
        for r in stats_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(labels_path, "w", encoding="utf-8") as f:
        for r in labels:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    full_path = out_dir / "e9_decisions_mixed_full.jsonl"
    with open(full_path, "w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    stats = false_merge_stats(str(stats_path), str(labels_path))

    # ---- 诊断：并入错组的相似成员 / 与组锚同文档的"误判" ----
    n_wrong_group = sum(1 for d in decisions
                        if d["stats_eligible"] and d["label"] == "similar"
                        and d["decision"] == "merged"
                        and not d["merge_target_doc_match"])
    fp_same_doc = [d for d in decisions
                   if d["stats_eligible"] and d["label"] == "dissimilar"
                   and d["decision"] == "merged" and d["same_doc_with_anchor"]]
    fp_same_content = [d for d in decisions
                       if d["stats_eligible"] and d["label"] == "dissimilar"
                       and d["decision"] == "merged"
                       and d.get("same_content_with_anchor")]
    extra = [
        {"mode": "mixed_noise", "section": "storage", "metric": "ceff_actual_kib",
         "estimate": detail["ceff_actual_kib"],
         "note": "全负载实测等效 KiB/token（流式合并流水线）"},
        {"mode": "mixed_noise", "section": "storage", "metric": "ceff_ideal_kib",
         "estimate": detail["ceff_ideal_kib"],
         "note": "理想线：纯压缩 + 零误判 + 真相似对实测合并节省（probe 量测）"},
        {"mode": "mixed_noise", "section": "storage", "metric": "ceff_gap_kib",
         "estimate": detail["ceff_actual_kib"] - detail["ceff_ideal_kib"],
         "note": "实测与理想线差距（来源：漏判 + 误判 + 组构成差异）"},
        {"mode": "mixed_noise", "section": "storage",
         "metric": "degradation_pointwise_mismatches",
         "estimate": detail["degradation"]["n_mismatch"],
         "note": ("退化下界复核（§5.3 测量项 5）：未合并请求 req_bytes 与仅压缩解析式 "
                  "逐点对账不符数（应为 0）；质量侧同一 cache 解码，构造性恒等")},
        {"mode": "mixed_noise", "section": "storage",
         "metric": "degradation_pointwise_checked",
         "estimate": detail["degradation"]["n_checked"]},
        {"mode": "mixed_noise", "section": "diagnostic",
         "metric": "similar_merged_into_wrong_group", "estimate": n_wrong_group,
         "note": "相似对成员并入错组（组锚 doc 不同）数——不计 miss 也不计误判，单列"},
        {"mode": "mixed_noise", "section": "diagnostic",
         "metric": "false_merge_same_doc_with_anchor", "estimate": len(fp_same_doc),
         "note": ("construction 标签 dissimilar 且与组锚 doc_id 相同的合并数——T10 噪声流允许 "
                  "独立请求与相似对共享 doc，此类合并语义上接近正确，单列以免高估误判"),
         },
        {"mode": "mixed_noise", "section": "diagnostic",
         "metric": "false_merge_same_content_with_anchor",
         "estimate": len(fp_same_content),
         "note": ("construction 标签 dissimilar 但与组锚**文本内容相同**（doc_id 不同，"
                  "doc_pool 存在文本重复簇）的合并数——按内容判据此类合并语义正确，"
                  "解释 fmr 时应扣除；逐条见 e9_decisions_mixed_full.jsonl"),
         },
        {"mode": "mixed_noise", "section": "diagnostic",
         "metric": "false_merge_s_bars",
         "estimate": json.dumps(stats["false_merge_s_bars"]),
         "note": "误判对逐个 s̄（§5.3）"},
    ]
    update_e9_main(out_dir, "mixed_noise", stats_to_rows("mixed_noise", stats, extra))
    print(f"[e9_mixed] false_merge_rate={stats['false_merge_rate']} "
          f"fallback={stats['fallback_trigger_rate']} miss={stats['miss_rate']} "
          f"ceff {detail['ceff_actual_kib']:.3f} vs 理想 {detail['ceff_ideal_kib']:.3f} "
          f"KiB/token", flush=True)


@torch.inference_mode()
def _run_mixed_stream(args, out_dir: Path, stream: list[dict],
                      mate_of: dict, sim_pairs: list[dict],
                      stream_log: Path, detail_json: Path):
    """混合噪声流式合并流水线（单次扫描）+ 退化对账 + 理想线 probe。

    整体 inference_mode：merge_member / 主夹角精判在 grad 模式下会驻留计算图。
    """
    # 文档内容哈希（诊疗用）：doc_pool 存在文本重复（同一文本多个 doc_id），
    # construction 标签按 doc_id 判 dissimilar 会把"内容相同的合并"误计为误判，
    # 故除 doc_id 相等（same_doc_with_anchor）外另记内容相等
    # （same_content_with_anchor），二者在 e9_main.csv 诊断行分列。
    doc_hash: dict[str, str] = {}
    if args.doc_pool and Path(args.doc_pool).exists():
        import hashlib
        for d in X.load_jsonl(args.doc_pool):
            doc_hash[str(d["doc_id"])] = hashlib.sha256(
                " ".join(d["text"].split()).encode()).hexdigest()[:16]
    else:
        print(f"[e9_mixed] 警告：doc_pool {args.doc_pool} 缺失，内容级诊断不可用",
              flush=True)
    model, tok = load_model()
    harness = CohortHarness(model, tok, out_jsonl=None,
                            experiment="e9_falsemerge_mixed",
                            max_input_tokens=args.max_input_tokens)
    dev = harness._device
    eta = args.eta

    anchors: list[dict] = []     # {st, emb, group_id}
    groups: dict[str, dict] = {} # group_id -> {bytes, tokens, members}
    decisions: list[dict] = []
    processed: set[str] = set()
    t_all = time.perf_counter()
    for i, req in enumerate(stream):
        rid = req["request_id"]
        st = make_member_state(harness, req)
        emb = harness._embed(req)
        best, best_sim = None, -1.0
        for a in anchors:
            s = float(emb @ a["emb"])
            if s > best_sim:
                best, best_sim = a, s
        coarse_pass = best is not None and best_sim >= harness.tau_e
        s_bar = None
        if coarse_pass:
            s_bar, _ = pair_principal_angle_score(
                st.req, best["st"].req, list(st.cache.full_attn_layers))
        merged = bool(coarse_pass and s_bar is not None and s_bar >= harness.tau)
        label = req["gen_meta"].get("e9_label")
        pid = req["gen_meta"].get("pair_id")
        mate_seen = pid is not None and mate_of[rid][1] in processed
        if merged:
            _move_cache(best["st"].cache, dev)
            harness._merge_into_master(st, best["st"], eta, dev)
            _move_cache(best["st"].cache, "cpu")
            gid = best["group_id"]
            groups[gid]["bytes"] += st.req_bytes
            groups[gid]["tokens"] += st.input_len
            groups[gid]["members"].append(rid)
        else:
            harness._fallback_independent(st)
            gid = f"g{len(groups):04d}"
            groups[gid] = {"anchor_rid": rid, "bytes": st.req_bytes,
                           "tokens": st.input_len, "members": [rid]}
            anchors.append({"st": st, "emb": emb, "group_id": gid})
        # stats_eligible：首请求（无锚可判）与相似对先到成员（无对端可并）不计入
        eligible = best is not None and (label != "similar" or mate_seen)
        anchor_doc = best["st"].request["doc_id"] if best else None
        decisions.append({
            "request_id": rid, "decision": "merged" if merged else "fallback",
            "s_bar": s_bar, "coarse_sim": best_sim if best is not None else None,
            "coarse_recall_pass": bool(coarse_pass),
            "anchor_request_id": best["st"].request["request_id"] if best else None,
            "anchor_doc_id": anchor_doc,
            "doc_id": req["doc_id"], "label": label, "pair_id": pid,
            "merge_target_doc_match": (bool(best) and anchor_doc == req["doc_id"]),
            "same_doc_with_anchor": (bool(best) and anchor_doc == req["doc_id"]),
            "same_content_with_anchor": (bool(best) and bool(doc_hash)
                                         and doc_hash.get(str(anchor_doc)) is not None
                                         and doc_hash.get(str(anchor_doc))
                                         == doc_hash.get(str(req["doc_id"]))),
            "input_len": st.input_len, "req_bytes": st.req_bytes,
            "group_id": gid, "stats_eligible": eligible,
        })
        X.append_jsonl(stream_log, decisions[-1])
        processed.add(rid)
        _move_cache(st.cache, "cpu")
        if merged:
            st.cache = None  # 已合并成员缓存不再使用（组锚缓存保留供后续合并/精判）
        harness._empty_cache()
        if (i + 1) % 20 == 0 or i + 1 == len(stream):
            peak = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
            print(f"[e9_mixed] {i + 1}/{len(stream)} merged="
                  f"{sum(1 for d in decisions if d['decision'] == 'merged')} "
                  f"({(time.perf_counter() - t_all) / 60:.1f} min, peak {peak:.0f} MiB)",
                  flush=True)

    # ---- 退化下界复核：未合并请求 vs 仅压缩解析式逐点对账 ----
    n_layers, rK, rV = len(FULL_ATTN_LAYERS), CONFIGS["B"]["rK"], CONFIGS["B"]["rV"]
    mismatches = []
    n_checked = 0
    for d in decisions:
        if d["decision"] != "fallback":
            continue
        n_checked += 1
        expect = independent_compressed_bytes(d["input_len"], n_layers, NUM_KV_HEADS,
                                              HEAD_DIM, rK, rV)
        if int(d["req_bytes"]) != expect:
            mismatches.append({"request_id": d["request_id"],
                               "req_bytes": d["req_bytes"], "expect": expect})
    print(f"[e9_mixed] 退化对账：{n_checked} 条未合并请求逐点核对，"
          f"不符 {len(mismatches)} 条", flush=True)

    # ---- 理想线：真相似对隔离 probe（实测合并节省） ----
    probe_harness = CohortHarness(
        model, tok, out_jsonl=str(out_dir / "e9_pair_probe_log.jsonl"),
        experiment="e9_falsemerge_probe", max_input_tokens=args.max_input_tokens)
    wl_by_id = {r["request_id"]: r for r in stream}
    len_of = {d["request_id"]: d["input_len"] for d in decisions}
    probes = sim_pairs
    if args.max_probes is not None:
        in_stream = {r["request_id"] for r in stream}
        probes = [p for p in sim_pairs
                  if p["request_id_a"] in in_stream and p["request_id_b"] in in_stream]
        probes = probes[: args.max_probes]
    elif args.max_requests is not None:
        in_stream = {r["request_id"] for r in stream}
        probes = [p for p in sim_pairs
                  if p["request_id_a"] in in_stream and p["request_id_b"] in in_stream]
    probe_rows, pair_savings = [], {}
    for p in probes:
        pid = p["pair_id"]
        ra, rb = wl_by_id[p["request_id_a"]], wl_by_id[p["request_id_b"]]
        cohort = [dict(ra, cohort_id=pid, member_idx=0),
                  dict(rb, cohort_id=pid, member_idx=1)]
        g = probe_harness.run_group(cohort, 2, eta=eta)  # 四元组续跑
        nm = [s for s in g.members if s.group_role != "master"][0]
        ind_bytes = sum(independent_compressed_bytes(len_of[r.request["request_id"]],
                                                     n_layers, NUM_KV_HEADS, HEAD_DIM,
                                                     rK, rV)
                        for r in g.members)
        pair_savings[pid] = max(0, ind_bytes - g.group_total_bytes)
        probe_rows.append({"pair_id": pid, "decision": "merged" if nm.merge_hit else "fallback",
                           "s_bar": nm.s_bar, "group_total_bytes": g.group_total_bytes,
                           "independent_bytes": ind_bytes,
                           "savings_bytes": pair_savings[pid]})
        print(f"[e9_mixed] probe {pid}: {probe_rows[-1]['decision']} "
              f"s_bar={nm.s_bar}", flush=True)
    probe_path = out_dir / "e9_pair_probe_decisions.jsonl"
    with open(probe_path, "w", encoding="utf-8") as f:
        for r in probe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_tokens = sum(d["input_len"] for d in decisions)
    total_bytes_actual = sum(g["bytes"] for g in groups.values())
    total_bytes_ideal = sum(
        independent_compressed_bytes(d["input_len"], n_layers, NUM_KV_HEADS,
                                     HEAD_DIM, rK, rV)
        for d in decisions) - sum(pair_savings.values())
    detail = {
        "note": "mixed_noise 流式合并明细（见 e9_decisions_mixed_full.jsonl）",
        "n_requests": len(decisions), "n_groups": len(groups),
        "total_tokens": total_tokens,
        "total_bytes_actual": total_bytes_actual,
        "total_bytes_ideal": total_bytes_ideal,
        "ceff_actual_kib": total_bytes_actual / max(total_tokens, 1) / 1024,
        "ceff_ideal_kib": total_bytes_ideal / max(total_tokens, 1) / 1024,
        "degradation": {"n_checked": n_checked, "n_mismatch": len(mismatches),
                        "mismatches": mismatches[:20]},
        "ideal_line_note": ("理想线 = Σ 全请求仅压缩解析字节 − Σ 真相似对 probe 实测合并节省；"
                            "probe 覆盖的对数见 e9_pair_probe_decisions.jsonl"
                            f"（本次 {len(probe_rows)}/{len(sim_pairs)}）"),
    }
    # smoke 截断时理想线仅覆盖部分对，如实标注
    if len(probe_rows) < len(sim_pairs):
        detail["ideal_line_note"] += "；⚠ 理想线为部分覆盖（smoke/截断）"
    X.dump_json(detail_json, detail)
    return decisions, detail


# ================================================================ main ----
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["sameq_diffdoc", "mixed_noise"])
    ap.add_argument("--pairs", type=int, default=96, help="E9-a 对数（与冻结负载对账）")
    ap.add_argument("--n", type=int, default=200, help="E9-b 请求数（与冻结负载对账）")
    ap.add_argument("--sim_ratio", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42,
                    help="负载构造种子（冻结于文件，此处仅作声明性对账）")
    ap.add_argument("--eta", type=float, default=0.15)
    ap.add_argument("--out", default="results/e9_falsemerge/")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--workload", default=X.WORKLOAD_E9_PATH)
    ap.add_argument("--pairs_file", default=X.E9_PAIRS_PATH, help="只读 ground truth")
    ap.add_argument("--doc_pool", default="data/cohort/doc_pool_longbench.jsonl",
                    help="E9-b 内容级诊断用文档池（文本哈希判重）")
    ap.add_argument("--max_pairs", type=int, default=None, help="smoke 用（E9-a）")
    ap.add_argument("--max_requests", type=int, default=None, help="smoke 用（E9-b）")
    ap.add_argument("--max_probes", type=int, default=None, help="smoke 用（E9-b）")
    ap.add_argument("--max_input_tokens", type=int, default=None, help="smoke 用")
    args = ap.parse_args()
    assert args.seed == 42, "负载构造种子冻结为 42（data/cohort/workload_e9.jsonl）"

    X.run_supplement_checks()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    wl = X.load_jsonl(args.workload)
    pairs_all = X.load_jsonl(args.pairs_file)
    if args.mode == "sameq_diffdoc":
        wl_by_id = {r["request_id"]: r
                    for r in wl if r["role"] == "sameq_diffdoc"}
        run_sameq(args, out_dir, wl_by_id, pairs_all)
    else:
        run_mixed(args, out_dir, wl, pairs_all)
    print("[e9] DONE ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
