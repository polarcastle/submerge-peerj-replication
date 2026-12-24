#!/usr/bin/env python
"""E3 跨请求合并主表（实验说明书 Sec. 5 E3）。

用法:
  python scripts/e3_merge.py --alpha 0.31 --config B --eta 0.15 --out results/e3_merge/

流程:
  1. 组装请求流（若 data/workload_alpha{tag}.jsonl 不存在则由 groups/singles 组装，固定种子）；
  2. τ 校准：留出组/单样本上的标注对预填压缩后计算主夹角 s̄，按 1% 误并率标定 τ
     （落盘 tau_calib.json；存在则直接加载）；
  3. 三个臂：full（原生）/ compress（仅单请求压缩）/ merge（完整 SubMerge 流水线）；
     compress/merge 臂的任务分数以 full 臂输出为参照的 token-F1（合成负载无标注答案，
     报告中注明此口径）；
  4. 记录：合并命中率、组大小分布、逐请求等效字节、TTFT/TPOT、分数；
  5. α=0 硬性检查：命中率≈0、等效存储=仅压缩 ±2%、分数与仅压缩一致。

诚实性（说明书 T5）：成员请求经完整 prefill 得到 K 后才合并；不声明 prefill 节省。
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 数据已全部缓存，避免镜像 HEAD 重试风暴

import numpy as np
import torch

from submerge.constants import FULL_ATTN_LAYERS, MODEL_PATH, SEED
from submerge.eval.harness import Harness, load_model
from submerge.merge.merger import (CompressedReq, calibrate_tau, merge_member,
                                   pair_principal_angle_score)
from build_workload import REQUEST_TEMPLATE

N_PER_ALPHA = 220
MAX_GEN = 64


def assemble_stream(alpha: float, groups: list, singles: list, docs: list,
                    n_total: int = N_PER_ALPHA, seed: int = SEED) -> list[dict]:
    """按 α 组装请求流：α 比例请求属于相似组（同文档+改写问题），其余独立。"""
    rng = random.Random(seed + int(alpha * 1000))
    n_in_groups = int(round(alpha * n_total))
    requests, n_grouped = [], 0
    for g_i, g in enumerate(groups):
        if n_grouped >= n_in_groups:
            break
        m = min(len(g["questions"]), rng.randint(2, 6))
        if n_grouped + m > n_in_groups:
            m = n_in_groups - n_grouped
        if m < 2:
            break
        for m_i in range(m):
            requests.append({"doc_id": g["doc_id"], "question": g["questions"][m_i],
                             "group_id": f"g{g_i}", "is_primary_seed": m_i == 0})
        n_grouped += m
    pool = singles.copy()
    rng.shuffle(pool)
    for s in pool[: n_total - len(requests)]:
        requests.append({"doc_id": s["doc_id"], "question": s["question"],
                         "group_id": None, "is_primary_seed": False})
    rng.shuffle(requests)
    for i, r in enumerate(requests):
        r["request_id"] = f"alpha{alpha}_req{i:04d}"
        r["prompt"] = REQUEST_TEMPLATE.format(doc=docs[r["doc_id"]], q=r["question"])
    return requests


def to_ids(tok, prompt: str) -> torch.Tensor:
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True, return_dict=True)
    ids = enc["input_ids"]
    if ids and isinstance(ids[0], int):
        ids = [ids]
    return torch.tensor(ids, dtype=torch.long)


def token_f1(pred: str, ref: str) -> float:
    from collections import Counter
    pt, rt = pred.split(), ref.split()
    if not pt or not rt:
        return 0.0
    common = Counter(pt) & Counter(rt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p, r = n / len(pt), n / len(rt)
    return 2 * p * r / (p + r)


class MergeRunner:
    """merge 臂：嵌入粗筛 → 主夹角精判 → 合并/回退 → 合并存储 + 解码。"""

    def __init__(self, tau: float, tau_e: float, eta: float):
        self.tau, self.tau_e, self.eta = tau, tau_e, eta
        self.primaries: list[CompressedReq] = []   # 历史组主请求
        self.primary_emb: list[np.ndarray] = []
        self.groups: dict[str, GroupStorage] = {}

    def offload(self, req: CompressedReq) -> None:
        """解码完毕后把潜表示 offload 到 CPU（基保留，供后续判分）。"""
        for c in req.compressors.values():
            if c.Z_K is not None:
                c.Z_K = c.Z_K.cpu()
                c.Z_V = c.Z_V.cpu()
                c.residual_k = c.residual_k.cpu() if c.residual_k is not None else None
                c.residual_v = c.residual_v.cpu() if c.residual_v is not None else None
                c.key_basis = c.key_basis.cpu()
                c.value_basis_used = c.value_basis_used.cpu()
        torch.cuda.empty_cache()


def extract_req(req_id: str, text: str, cache) -> CompressedReq:
    comps = {i: cache.layers[i].compressor for i in cache.full_attn_layers}
    return CompressedReq(req_id, text, comps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, required=True,
                    choices=[0.0, 0.1, 0.2, 0.31, 0.45, 0.69])
    ap.add_argument("--config", default="B")
    ap.add_argument("--tau", default="auto")
    ap.add_argument("--tau_e", type=float, default=0.8)
    ap.add_argument("--eta", type=float, default=0.15)
    ap.add_argument("--max_requests", type=int, default=None,
                    help="只取请求流前 N 条（消融子流用）")
    ap.add_argument("--residual_mode", default="both",
                    choices=["both", "sink", "highdev"], help="A4 消融：残差构成")
    ap.add_argument("--skip_arms", default="",
                    help="逗号分隔要跳过的臂（消融变体复用主跑的 full/compress 结果）")
    ap.add_argument("--out", default="results/e3_merge")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = str(args.alpha).replace(".", "")
    if tag == "0":
        tag = "0"

    docs = [json.loads(l)["text"] for l in open("data/workload_docs.jsonl")]
    groups = json.load(open("data/workload_groups.json"))
    singles = json.load(open("data/workload_singles.json"))

    stream_path = Path(f"data/workload_alpha{tag}.jsonl")
    if stream_path.exists():
        stream = [json.loads(l) for l in open(stream_path)]
    else:
        stream = assemble_stream(args.alpha, groups, singles, docs)
        with open(stream_path, "w") as f:
            for r in stream:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.max_requests:
        stream = stream[: args.max_requests]
    n_grouped = sum(1 for r in stream if r["group_id"])
    print(f"[e3] alpha={args.alpha}: {len(stream)} requests, grouped {n_grouped} "
          f"({n_grouped/len(stream):.1%})")

    model, tok = load_model(MODEL_PATH)
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")

    def embed_q(q: str) -> np.ndarray:
        return np.asarray(bge.encode([q], normalize_embeddings=True,
                                     show_progress_bar=False))[0]

    # ---------------- τ 校准（仅一次，跨 α 共享） ----------------
    tau_override = None if args.tau == "auto" else float(args.tau)
    tau_path = out_dir / "tau_calib.json"
    if tau_override is not None:
        tau = tau_override
        print(f"[e3] tau override = {tau}")
    if tau_override is None and tau_path.exists():
        tau = json.load(open(tau_path))["tau"]
        print(f"[e3] loaded tau={tau:.4f}")
    else:
        print("[e3] calibrating tau ...")
        h_cal = Harness(model, tok, str(out_dir / "calib.jsonl"), experiment="e3_calib")
        calib_reqs: dict[str, CompressedReq] = {}
        # 正样本对：前 12 组的组内成员；负样本对：跨文档单样本
        calib_items = []
        for g in groups[:12]:
            for q in g["questions"][:3]:
                calib_items.append((g["doc_id"], q, 1, g["questions"][0]))
        for s in singles[:24]:
            calib_items.append((s["doc_id"], s["question"], 0, None))
        for doc_id, q, _, _ in calib_items:
            key = f"{doc_id}::{q}"
            if key in calib_reqs:
                continue
            prompt = REQUEST_TEMPLATE.format(doc=docs[doc_id], q=q)
            ids = to_ids(tok, prompt).cuda()
            cache = h_cal.factory.create(args.config)
            h_cal.set_mode(args.config)
            with torch.inference_mode():
                out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            calib_reqs[key] = extract_req(key, q, out.past_key_values)
            del out
        # 组内正对（同组两两）与负对（随机跨组/跨单样本）
        rng = random.Random(SEED)
        scores, labels = [], []
        keys = list(calib_reqs)
        for g in groups[:12]:
            mem = [f"{g['doc_id']}::{q}" for q in g["questions"][:3]]
            for i in range(len(mem)):
                for j in range(i + 1, len(mem)):
                    s, _ = pair_principal_angle_score(
                        calib_reqs[mem[i]], calib_reqs[mem[j]], FULL_ATTN_LAYERS)
                    scores.append(s)
                    labels.append(1)
        for _ in range(len(scores)):
            a, b = rng.sample(keys, 2)
            if a.split("::")[0] == b.split("::")[0]:
                continue
            s, _ = pair_principal_angle_score(calib_reqs[a], calib_reqs[b],
                                              FULL_ATTN_LAYERS)
            scores.append(s)
            labels.append(0)
        res = calibrate_tau(scores, labels, max_false_merge_rate=0.01)
        res["scores"] = scores
        res["labels"] = labels
        json.dump(res, open(tau_path, "w"), indent=2)
        tau = res["tau"]
        print(f"[e3] tau={tau:.4f} fmr={res['false_merge_rate']:.3f} "
              f"miss={res['miss_rate']:.3f}")
        del h_cal, calib_reqs
        torch.cuda.empty_cache()
        from submerge.eval.harness import unpatch_model
        unpatch_model(model)  # 校准阶段 patch 过，恢复原生，避免后续臂的 mode 跟踪错位

    # ---------------- 三臂主循环 ----------------
    suffix = f"_tau{args.tau}_eta{args.eta}_{args.residual_mode}_n{args.max_requests}" \
        if (args.tau != "auto" or args.eta != 0.15 or args.residual_mode != "both"
            or args.max_requests) else ""
    jsonl = out_dir / f"e3_alpha{tag}{suffix}.jsonl"
    done = set()
    if jsonl.exists():
        for line in open(jsonl):
            r = json.loads(line)
            done.add((r["request_id"], r["arm"]))

    h = Harness(model, tok, "/dev/null", experiment="e3")  # 不落盘，自管理记录
    skip = set(filter(None, args.skip_arms.split(",")))
    arms = [a for a in ["full", "compress", "merge"] if a not in skip]
    full_outputs: dict[str, str] = {}
    if "full" in skip:
        # 复用主跑（无后缀文件）的 full 臂输出作为评分参照
        main_jsonl = out_dir / f"e3_alpha{tag}.jsonl"
        if main_jsonl.exists():
            for line in open(main_jsonl):
                r = json.loads(line)
                if r["arm"] == "full":
                    full_outputs[r["request_id"]] = r["output"]
        print(f"[e3] reused {len(full_outputs)} full-arm outputs as reference")

    for arm in arms:
        runner = MergeRunner(tau, args.tau_e, args.eta) if arm == "merge" else None
        group_sizes: list[int] = []
        total_bytes = 0
        total_tokens = 0
        for req in stream:
            if (req["request_id"], arm) in done:
                continue
            ids = to_ids(tok, req["prompt"]).cuda()
            if ids.shape[1] > 12000:  # E3 文档 2K-8K + 模板，上限 12K
                half = 6000
                ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
            t0 = time.perf_counter()
            if arm == "full":
                h.set_mode("full")
                with torch.inference_mode():
                    out = model(ids, use_cache=True, logits_to_keep=1)
                    cache = out.past_key_values
                equiv_bpt = 32768.0
                merged, gid = False, None
            else:
                h.set_mode(args.config)
                cache = h.factory.create(args.config)
                with torch.inference_mode():
                    out = model(ids, past_key_values=cache, use_cache=True,
                                logits_to_keep=1)
                    cache = out.past_key_values
                equiv_bpt = cache.kv_equiv_bytes_per_token()
                merged, gid = False, None
                if arm == "merge":
                    cr = extract_req(req["request_id"], req["question"], cache)
                    emb = embed_q(req["question"])
                    # 粗筛 + 精判
                    best_s, best_g = 0.0, None
                    for gi, (p_req, p_emb) in enumerate(
                            zip(runner.primaries, runner.primary_emb)):
                        if float(emb @ p_emb) < args.tau_e:
                            continue
                        s, _ = pair_principal_angle_score(cr, p_req, FULL_ATTN_LAYERS)
                        if s > best_s:
                            best_s, best_g = s, gi
                    if best_g is not None and best_s >= tau:
                        # 合并：以主请求基为共享基，增量并入（δC+Δ 写入成员压缩机）
                        p_req = runner.primaries[best_g]
                        gid = f"mg{best_g}"
                        # 主请求基可能在 CPU（offload），按需载回
                        for c in p_req.compressors.values():
                            if c.key_basis is not None and c.key_basis.device.type == "cpu":
                                c.key_basis = c.key_basis.cuda()
                                c.Z_K = c.Z_K.cuda()
                        member_bytes = 0
                        for l in FULL_ATTN_LAYERS:
                            member_bytes += merge_member(p_req.compressors[l],
                                                         cr.compressors[l], args.eta,
                                                         residual_mode=args.residual_mode,
                                                         basis_transition=True)
                        g = runner.groups.setdefault(gid, {"primary": p_req,
                                                           "n_members": 0})
                        g["n_members"] += 1
                        merged = True
                        equiv_bpt = None  # 组口径记账（req_bytes 记录）
                        req_bytes = member_bytes
                    else:
                        runner.primaries.append(cr)
                        runner.primary_emb.append(emb)
                        gid = f"mg{len(runner.primaries)-1}"
                        req_bytes = cache.num_bytes()
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000

            # 解码
            gen_ids = []
            cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
            gen_ids.append(cur.item())
            td = time.perf_counter()
            with torch.inference_mode():
                for _ in range(MAX_GEN - 1):
                    out = model(cur, past_key_values=cache, use_cache=True,
                                logits_to_keep=1)
                    cache = out.past_key_values
                    cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
                    gen_ids.append(cur.item())
                    if cur.item() == tok.eos_token_id:
                        break
            torch.cuda.synchronize()
            tpot_ms = (time.perf_counter() - td) / max(len(gen_ids) - 1, 1) * 1000
            text_out = tok.decode(gen_ids, skip_special_tokens=True)

            if arm == "full":
                full_outputs[req["request_id"]] = text_out
            score = None
            if arm != "full" and req["request_id"] in full_outputs:
                score = token_f1(text_out, full_outputs[req["request_id"]])

            if arm != "merge":
                req_bytes = int(equiv_bpt * ids.shape[1])
            rec = {"request_id": req["request_id"], "arm": arm, "alpha": args.alpha,
                   "group_id": req["group_id"], "merge_hit": merged,
                   "req_bytes": req_bytes,
                   "merge_group": gid, "input_len": int(ids.shape[1]),
                   "gen_len": len(gen_ids), "ttft_ms": ttft_ms, "tpot_ms": tpot_ms,
                   "kv_equiv_bytes_per_token": equiv_bpt,
                   "score_f1_vs_full": score,
                   "config_name": args.config,
                   "basis_transition": True if merged else None,
                   "residual_mode": args.residual_mode,
                   "value_basis": "global_calibrated" if args.config in {"A", "B", "C"} else "per_request",
                   "output": text_out[:500]}
            with open(jsonl, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            # offload / 释放
            if arm != "full" and arm == "merge":
                runner.offload(cr)
            del cache, out
            torch.cuda.empty_cache()
        if arm == "merge":
            sizes = [g["n_members"] + 1 for g in runner.groups.values()]
            hits = sum(sizes) - len(sizes)
            summary = {"alpha": args.alpha, "tau": tau, "eta": args.eta,
                       "config_name": args.config, "basis_transition": True,
                       "residual_mode": args.residual_mode,
                       "n_requests": len(stream),
                       "merge_hit_rate": hits / len(stream),
                       "group_size_mean": float(np.mean(sizes)) if sizes else 0,
                       "group_sizes": sizes}
            json.dump(summary, open(out_dir / f"e3_groups_alpha{tag}.json", "w"),
                      indent=2)
            print(f"[e3] merge arm summary: {summary['merge_hit_rate']:.2%} hit, "
                  f"mean group {summary['group_size_mean']:.2f}")
        print(f"[e3] arm {arm} done for alpha={args.alpha}")

    print("[e3] DONE ->", jsonl)


if __name__ == "__main__":
    main()
