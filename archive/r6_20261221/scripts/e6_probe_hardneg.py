#!/usr/bin/env python
"""E6 补充实验（2026-08-24，论文完善用）。

E6a Teacher-Anchor 探针判定验证：
  探针基（sink 4 + 均匀采样 + 结尾窗口，n_probe∈{16,32,64,128}）与全序列基的
  对齐度 s(V_full, V_probe)，及探针判定的对级一致率（对全量判定为参照）。
  只验证"判定"质量，不声明 prefill 计算节省。

E6b 难负样本判据判别力：
  三类请求对的主夹角得分 s̄ 分布——正样本（同文档+改写相似问题）、
  难负样本（同文档+不同问题）、易负样本（跨文档不同问题）。

产出: results/e6/e6_summary.json
"""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HOME", str(Path("data/hf_cache").resolve()))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from submerge.constants import FULL_ATTN_LAYERS, HEAD_DIM, MODEL_PATH, NUM_KV_HEADS, SEED
from submerge.eval.harness import load_model
from submerge.compress.calibrate_value import capture_kv
from submerge.compress.svd_compressor import right_singular_basis
from submerge.merge.merger import layered_weighted_score, principal_angle_similarity
from build_workload import QA_PROMPT, REQUEST_TEMPLATE, generate_texts
from e3_merge import to_ids

R = 32           # 判定用截断秩（与配置 B 的 L3 rK 量级一致的工作点）
N_DOCS = 24


def probe_mask(T: int, n_probe: int) -> torch.Tensor:
    """sink 4 + 均匀采样 + 结尾窗口的探针行掩码（总数 ≈ n_probe）。"""
    idx = set(range(min(4, T)))
    idx.update(range(max(0, T - n_probe // 2), T))
    n_mid = max(0, n_probe - len(idx))
    if n_mid > 0 and T > len(idx):
        step = max(1, T // (n_mid + 1))
        idx.update(range(step, T - 1, step)[: n_mid * 2])
    idx = sorted(i for i in idx if i < T)[: n_probe]
    return torch.tensor(idx)


def basis_of(K: torch.Tensor, r: int) -> torch.Tensor:
    """K: [H, T, d] -> 逐头右奇异基 [H, d, r]。"""
    return torch.stack([right_singular_basis(K[h], min(r, K.shape[1]))[0]
                        for h in range(K.shape[0])])


def pair_sbar(bases_a: dict, bases_b: dict) -> float:
    per = {}
    for l in FULL_ATTN_LAYERS:
        Va, Vb = bases_a[l], bases_b[l]
        r = min(Va.shape[-1], Vb.shape[-1])
        per[l] = float(np.mean([principal_angle_similarity(Va[h, :, :r], Vb[h, :, :r])
                                for h in range(Va.shape[0])]))
    return layered_weighted_score(per, FULL_ATTN_LAYERS)


def main():
    out_dir = Path("results/e6")
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = [json.loads(l)["text"] for l in open("data/workload_docs.jsonl")]
    groups = json.load(open("data/workload_groups.json"))[:N_DOCS]

    model, tok = load_model(MODEL_PATH)

    # ---- 为难负样本生成"同文档不同问题"（与组内种子问题不同方面）----
    alt_path = Path("data/e6_alt_questions.json")
    if alt_path.exists():
        alt_qs = json.load(open(alt_path))
    else:
        prompts = [QA_PROMPT.format(doc=docs[g["doc_id"]][:24000]) for g in groups]
        alt_qs = generate_texts(model, tok, prompts, max_new=60, temperature=0.95,
                                seed=SEED + 1000)
        json.dump(alt_qs, open(alt_path, "w"), ensure_ascii=False)
    # 过滤与组内种子过近的（简单以首 6 词重合判重）
    alt_qs = [q if len(q) > 15 and q.split()[:6] != g["questions"][0].split()[:6]
              else g["questions"][0] + " (variant)" for q, g in zip(alt_qs, groups)]

    # ---- 预填并捕获 pre-RoPE K（组内种子 + 一个改写 + 一个不同问题，共 3×24 条）----
    reqs = []  # (doc_id, kind, question)
    for g, aq in zip(groups, alt_qs):
        reqs.append((g["doc_id"], "anchor", g["questions"][0]))
        reqs.append((g["doc_id"], "similar", g["questions"][1]))
        reqs.append((g["doc_id"], "different", aq))

    store = {}   # (doc_id, kind) -> {layer: k_pre [H,T,d] (cpu)}
    with capture_kv(model, FULL_ATTN_LAYERS) as caps:
        for doc_id, kind, q in reqs:
            ids = to_ids(tok, REQUEST_TEMPLATE.format(doc=docs[doc_id], q=q)).cuda()
            with torch.inference_mode():
                model(ids, use_cache=False)
            store[(doc_id, kind)] = {l: caps[l]["k_pre"].cpu() for l in FULL_ATTN_LAYERS}
            del ids
            torch.cuda.empty_cache()
    print(f"[e6] captured {len(store)} requests")

    # ---- E6b：三类对的 s̄ 分布 ----
    bases = {k: {l: basis_of(store[k][l], R) for l in FULL_ATTN_LAYERS} for k in store}
    pos, hard_neg, easy_neg = [], [], []
    rng = random.Random(SEED)
    doc_ids = [g["doc_id"] for g in groups]
    for g in groups:
        d = g["doc_id"]
        pos.append(pair_sbar(bases[(d, "anchor")], bases[(d, "similar")]))
        hard_neg.append(pair_sbar(bases[(d, "anchor")], bases[(d, "different")]))
    others = [(d, k) for (d, k) in store if k == "anchor"]
    for g in groups:
        d2 = rng.choice([x for x in doc_ids if x != g["doc_id"]])
        easy_neg.append(pair_sbar(bases[(g["doc_id"], "anchor")], bases[(d2, "anchor")]))

    def stats(x):
        return {"mean": float(np.mean(x)), "std": float(np.std(x)),
                "min": float(np.min(x)), "max": float(np.max(x))}

    e6b = {"pos": stats(pos), "hard_neg": stats(hard_neg), "easy_neg": stats(easy_neg),
           "pos_vals": pos, "hard_neg_vals": hard_neg, "easy_neg_vals": easy_neg}
    # 判据判别力：用难负样本校准 τ（误并率≤1%）后的漏判率
    from submerge.merge.merger import calibrate_tau
    scores = pos + hard_neg + easy_neg
    labels = [1] * len(pos) + [0] * (len(hard_neg) + len(easy_neg))
    cal = calibrate_tau(scores, labels, max_false_merge_rate=0.01)
    # 只用难负样本做负类的更严口径
    cal_hard = calibrate_tau(pos + hard_neg, [1] * len(pos) + [0] * len(hard_neg), 0.01)
    e6b["calib_all"] = cal
    e6b["calib_hard_only"] = cal_hard
    print(f"[e6b] pos={e6b['pos']['mean']:.3f} hard_neg={e6b['hard_neg']['mean']:.3f} "
          f"easy_neg={e6b['easy_neg']['mean']:.3f}")
    print(f"[e6b] calib(all)={cal}  calib(hard-only)={cal_hard}")

    # ---- E6a：探针判定验证 ----
    e6a = {}
    for n_probe in (16, 32, 64, 128):
        align_self, errs, agree = [], [], 0
        total = 0
        probe_bases = {}
        for k in store:
            probe_bases[k] = {}
            for l in FULL_ATTN_LAYERS:
                K = store[k][l]
                idx = probe_mask(K.shape[1], n_probe).to(K.device)
                probe_bases[k][l] = basis_of(K[:, idx], R)
        # 探针基与全量基的对齐度（同请求）
        for k in store:
            align_self.append(pair_sbar(bases[k], probe_bases[k]))
        # 对级判定一致率：以全量判定的 (s̄ >= tau_ref) 为参照，tau_ref 取全量中位数
        pairs = []
        for g in groups:
            d = g["doc_id"]
            pairs.append(((d, "anchor"), (d, "similar")))
            pairs.append(((d, "anchor"), (d, "different")))
        full_scores = [pair_sbar(bases[a], bases[b]) for a, b in pairs]
        probe_scores = [pair_sbar(probe_bases[a], probe_bases[b]) for a, b in pairs]
        tau_ref = float(np.median(full_scores))
        for fs, ps in zip(full_scores, probe_scores):
            errs.append(abs(ps - fs))
            agree += int((fs >= tau_ref) == (ps >= tau_ref))
            total += 1
        e6a[str(n_probe)] = {
            "self_alignment_mean": float(np.mean(align_self)),
            "self_alignment_min": float(np.min(align_self)),
            "pair_score_mae": float(np.mean(errs)),
            "decision_agreement": agree / total,
        }
        print(f"[e6a] n_probe={n_probe}: self_align={e6a[str(n_probe)]['self_alignment_mean']:.3f} "
              f"mae={e6a[str(n_probe)]['pair_score_mae']:.4f} "
              f"agree={e6a[str(n_probe)]['decision_agreement']:.2%}")

    summary = {"rank": R, "n_docs": N_DOCS, "e6b": e6b, "e6a": e6a}
    json.dump(summary, open(out_dir / "e6_summary.json", "w"), indent=2)
    print("[e6] DONE -> results/e6/e6_summary.json")


if __name__ == "__main__":
    main()
