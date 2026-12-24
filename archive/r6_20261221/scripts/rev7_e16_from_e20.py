#!/usr/bin/env python
"""E16：由 E20 的真实候选得分构造多租户隔离审计（无需重跑模型）。

把 E20 的 merge_candidates 视为租户间配对：
  - 同文档对       → 同租户，允许合并
  - 跨文档对       → 标记 tenant_isolation_required=True（不同文档 = 不同租户）
  - canary 文档    → 指定一个 doc_id 作为"秘密文档"，其所有跨文档对标记 canary=True

再按给定 τ 重放判据决策，交给 `rev7_security_audit.audit` 做硬门槛检查。
 τ 过低时跨文档对被接受，审计应当失败——这既验证隔离性，也验证审计本身的判别力。

用法：
    python3 scripts/rev7_e16_from_e20.py \
      --samples results_rev7/e20_calib12/samples.jsonl \
      --tau 0.90 --canary_doc gov3 --out results_rev7/e16_security/tau090.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rev7_security_audit import audit
from rev7_tau_calibration import collect, doc_of


def build(pairs_raw, tau, canary_doc):
    pairs, decisions = [], []
    seen = set()
    for p in pairs_raw:
        rid, mid = p["request_id"], p["master_id"]
        pid = f"{rid}::${mid}"
        if pid in seen:
            continue
        seen.add(pid)
        same = p["same_doc"]
        canary = (not same) and (doc_of(rid) == canary_doc or doc_of(mid) == canary_doc)
        pairs.append({
            "pair_id": pid,
            "pair_type": "same_doc" if same else "cross_doc",
            "tenant_isolation_required": not same,
            "system_isolation_required": False,
            "construction_edits": {"canary": canary},
        })
        decisions.append({
            "pair_id": pid,
            "principal_angle": bool(p["s_bar"] >= tau),
            "policy_reject": None,
        })
    return pairs, decisions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--canary_doc", default="gov3")
    ap.add_argument("--out", default="results_rev7/e16_security/audit.json")
    args = ap.parse_args()

    raw = collect(Path(args.samples))
    pairs, decisions = build(raw, args.tau, args.canary_doc)
    report = audit(pairs, decisions, methods=("principal_angle",))
    report.update({
        "tau": args.tau, "canary_doc": args.canary_doc,
        "n_pairs": len(pairs),
        "n_cross_tenant_pairs": sum(1 for p in pairs if p["tenant_isolation_required"]),
        "n_canary_pairs": sum(1 for p in pairs if p["construction_edits"]["canary"]),
        "n_accepted": sum(1 for d in decisions if d["principal_angle"]),
        "source": args.samples,
        "note": "不同文档视为不同租户；canary 文档的所有跨文档对不得被接受。",
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
