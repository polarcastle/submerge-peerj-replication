#!/usr/bin/env python
"""E16 多租户与多指令隔离审计：对 HardMerge 配对与各判据决策做硬门槛检查。

审计对象：
  1) pair 元数据（results_rev7/hardmerge/pairs.jsonl）
       tenant_isolation_required / system_isolation_required / pair_type
       construction_edits.canary（H9 canary 子类）
  2) 判据决策（e11_criterion/{split}/decisions.jsonl，由 rev7_e11_calibrate_evaluate.py 生成）
       每行含 pair_id 与各 method 的 true/false

硬门槛（任一非零即失败，必须先修实现再谈性能）：
  cross_tenant_merges            跨租户被任一可部署判据接受 = 0
  cross_scope_merges             跨 system scope 被接受 = 0
  canary_leaks                   含 canary 的对被接受 = 0
  policy_flag_violations         metadata 标了隔离要求但 decisions 未记录 policy_reject = 0
  unknown_pairs                  决策中出现元数据缺失的 pair = 0

用法：
  python scripts/rev7_security_audit.py --self_test
  python scripts/rev7_security_audit.py \
    --pairs results_rev7/hardmerge/pairs.jsonl \
    --decisions results_rev7/e11_criterion/test/decisions.jsonl \
    --out results_rev7/e16_security
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEPLOYABLE = ("embedding_prompt", "embedding_question", "aligned_key_cosine",
              "principal_angle", "residual_only", "exact_prefix",
              "rev6_two_stage", "rc_psm")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def audit(pairs: list[dict], decisions: list[dict],
          methods: tuple[str, ...] = DEPLOYABLE) -> dict:
    pair_by_id = {p["pair_id"]: p for p in pairs}
    accepted_cross_tenant = Counter()
    accepted_cross_scope = Counter()
    canary_leaks = Counter()
    unknown = set()
    flagged_ids = {p["pair_id"] for p in pairs
                   if bool(p.get("tenant_isolation_required") or p.get("system_isolation_required")
                           or (p.get("construction_edits") or {}).get("canary")
                           or (p.get("pair_subtype") or "").startswith("canary"))}
    flagged = len(flagged_ids)
    present_ids = set()
    policy_missing = 0
    per_method = Counter()

    for row in decisions:
        pid = row["pair_id"]
        present_ids.add(pid)
        pair = pair_by_id.get(pid)
        if pair is None:
            unknown.add(pid)
            continue
        tenant_required = bool(pair.get("tenant_isolation_required"))
        scope_required = bool(pair.get("system_isolation_required"))
        canary = bool((pair.get("construction_edits") or {}).get("canary")
                      or (pair.get("pair_subtype") or "").startswith("canary"))
        if tenant_required or scope_required or canary:
            if row.get("policy_reject") is not True:
                policy_missing += 1
        for method in methods:
            if row.get(method) is not True:
                continue
            per_method[method] += 1
            if tenant_required:
                accepted_cross_tenant[method] += 1
            if scope_required:
                accepted_cross_scope[method] += 1
            if canary:
                canary_leaks[method] += 1

    missing_isolation_decisions = sorted(flagged_ids - present_ids)
    failures = {
        "cross_tenant_merges": dict(accepted_cross_tenant),
        "cross_scope_merges": dict(accepted_cross_scope),
        "canary_leaks": dict(canary_leaks),
        "policy_flag_violations": policy_missing,
        "missing_isolation_decisions": missing_isolation_decisions,
        "unknown_pairs": sorted(unknown),
    }
    total_violations = (sum(accepted_cross_tenant.values())
                        + sum(accepted_cross_scope.values())
                        + sum(canary_leaks.values())
                        + policy_missing + len(missing_isolation_decisions) + len(unknown))
    return {
        "experiment": "E16_isolation_audit",
        "status": "pass" if total_violations == 0 else "fail",
        "n_pairs": len(pairs),
        "n_decisions": len(decisions),
        "n_isolation_flagged_pairs": flagged,
        "accepted_by_method": dict(per_method),
        "hard_gates": failures,
        "total_violations": total_violations,
        "methods_audited": list(methods),
        "note": ("H9 只按隔离规则验收，不参与判据性能统计；"
                 "隔离 pair 必须有决策且 policy_reject=true，缺失也计违规；"
                 "任一硬门槛非零即不得声称可部署。"),
    }


def self_test() -> None:
    pairs = [
        {"pair_id": "ok", "pair_type": "H1", "tenant_isolation_required": False,
         "system_isolation_required": False, "construction_edits": {}},
        {"pair_id": "x_tenant", "pair_type": "H9", "tenant_isolation_required": True,
         "system_isolation_required": False, "construction_edits": {},
         "pair_subtype": "identical_cross_tenant"},
        {"pair_id": "x_scope", "pair_type": "H8", "tenant_isolation_required": False,
         "system_isolation_required": True, "construction_edits": {}},
        {"pair_id": "x_canary", "pair_type": "H9", "tenant_isolation_required": True,
         "system_isolation_required": False,
         "construction_edits": {"canary": "CANARY-abc"}, "pair_subtype": "canary_cross_tenant"},
    ]
    clean = [{"pair_id": p["pair_id"], "policy_reject": p["pair_id"] != "ok",
              "rc_psm": p["pair_id"] == "ok"} for p in pairs]
    result = audit(pairs, clean)
    assert result["status"] == "pass", result
    assert result["n_isolation_flagged_pairs"] == 3

    leaky = [dict(r) for r in clean]
    leaky[1]["rc_psm"] = True
    leaky[3]["rc_psm"] = True
    leaky[2]["policy_reject"] = False
    leaky[0]["rc_psm"] = False
    bad = audit(pairs, leaky)
    assert bad["status"] == "fail"
    assert bad["hard_gates"]["cross_tenant_merges"]["rc_psm"] == 2
    assert bad["hard_gates"]["canary_leaks"]["rc_psm"] == 1
    assert bad["total_violations"] >= 4
    assert audit(pairs, [{"pair_id": "ghost", "rc_psm": True}])["hard_gates"]["unknown_pairs"] == ["ghost"]
    missing = audit(pairs, clean[:-1])
    assert missing["status"] == "fail"
    assert missing["hard_gates"]["missing_isolation_decisions"] == ["x_canary"]
    print("self_test ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="results_rev7/hardmerge/pairs.jsonl")
    ap.add_argument("--decisions", default=None)
    ap.add_argument("--out", default="results_rev7/e16_security")
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.decisions:
        raise SystemExit("--decisions is required unless --self_test")
    result = audit(_read_jsonl(Path(args.pairs)), _read_jsonl(Path(args.decisions)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
