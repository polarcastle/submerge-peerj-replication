#!/usr/bin/env python
"""由 E20 的 merge_candidates 离线生成 τ 标定曲线（无需重跑模型）。

原理：主夹角得分 s̄ 与阈值无关。`rev7_prefix_oracle.py` 已为每个请求记录全部候选
`merge_candidates: [{master_id, s_bar}]`，据此可在任意 τ 上重放决策：
  - 同文档对（request 与 master 的文档前缀一致）→ 应被接受（SafeRecall）
  - 跨文档对 → 应被拒绝（其接受比例即误并率 FMR）

用法：
    python3 scripts/rev7_tau_calibration.py \
      --samples results_rev7/e20_calib12/samples.jsonl \
      --out results_rev7/e20_calib12/tau_curve.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def doc_of(request_id: str) -> str:
    return str(request_id).split("__")[0]


def collect(samples_path: Path) -> list[dict]:
    pairs = []
    for line in samples_path.open(encoding="utf8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = rec["request_id"]
        for cand in rec.get("merge_candidates") or []:
            mid = cand["master_id"]
            pairs.append({
                "request_id": rid,
                "master_id": mid,
                "same_doc": doc_of(rid) == doc_of(mid),
                "s_bar": float(cand["s_bar"]),
            })
    return pairs


def curve(pairs: list[dict], taus: list[float]) -> dict:
    same = [p for p in pairs if p["same_doc"]]
    cross = [p for p in pairs if not p["same_doc"]]
    rows = []
    for tau in taus:
        acc_same = sum(1 for p in same if p["s_bar"] >= tau)
        acc_cross = sum(1 for p in cross if p["s_bar"] >= tau)
        rows.append({
            "tau": tau,
            "same_doc_accept_rate": acc_same / len(same) if same else None,
            "cross_doc_accept_rate": acc_cross / len(cross) if cross else None,
            "n_same_accepted": acc_same,
            "n_cross_accepted": acc_cross,
        })
    feasible = [r for r in rows
                if r["cross_doc_accept_rate"] == 0.0 and r["same_doc_accept_rate"] is not None]
    best = max(feasible, key=lambda r: r["same_doc_accept_rate"]) if feasible else None
    return {
        "n_pairs": len(pairs),
        "n_same_doc": len(same),
        "n_cross_doc": len(cross),
        "curve": rows,
        "zero_cross_acceptance": {
            "max_same_doc_accept_rate": best["same_doc_accept_rate"] if best else None,
            "tau_range": [min(r["tau"] for r in feasible), max(r["tau"] for r in feasible)] if feasible else None,
        },
    }


def quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {"n": n, "min": s[0], "p25": s[int(0.25 * (n - 1))],
            "median": s[n // 2], "p75": s[int(0.75 * (n - 1))], "max": s[-1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--taus", default="0.65,0.70,0.75,0.80,0.85,0.90,0.93,0.95,0.97,0.99,0.997")
    args = ap.parse_args()

    pairs = collect(Path(args.samples))
    if not pairs:
        raise SystemExit("no merge_candidates found; rerun rev7_prefix_oracle.py with candidate logging")
    taus = [float(x) for x in args.taus.split(",")]
    result = curve(pairs, taus)
    result["same_doc_s_bar"] = quantiles([p["s_bar"] for p in pairs if p["same_doc"]])
    result["cross_doc_s_bar"] = quantiles([p["s_bar"] for p in pairs if not p["same_doc"]])
    result["source"] = args.samples

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf8")

    print(f"pairs={result['n_pairs']} same={result['n_same_doc']} cross={result['n_cross_doc']}")
    print("same-doc s̄:", json.dumps(result["same_doc_s_bar"]))
    print("cross-doc s̄:", json.dumps(result["cross_doc_s_bar"]))
    print(f"\n{'tau':>7s} {'same_accept':>12s} {'cross_accept':>13s}")
    for r in result["curve"]:
        print(f"{r['tau']:7.3f} {r['same_doc_accept_rate']:12.3f} {r['cross_doc_accept_rate']:13.3f}")
    print("\nzero-cross-acceptance:", json.dumps(result["zero_cross_acceptance"]))


if __name__ == "__main__":
    main()
