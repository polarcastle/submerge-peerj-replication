#!/usr/bin/env python3
"""Verify the 20-document real-text threshold-transfer evidence."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "evidence" / "threshold_transfer" / "tau_curve_20docs.json"


def main() -> int:
    v = json.loads(DATA.read_text())
    assert v["n_pairs"] == 900 and v["n_same_doc"] == 60 and v["n_cross_doc"] == 840
    assert v["same_doc_s_bar"]["n"] == 60 and v["cross_doc_s_bar"]["n"] == 840
    assert v["zero_cross_acceptance"]["tau_range"] == [0.7, 0.997]
    by_tau = {r["tau"]: r for r in v["curve"]}
    t90 = by_tau[0.90]
    assert t90["n_same_accepted"] == 60 and t90["n_cross_accepted"] == 0
    safe = [r["tau"] for r in v["curve"] if r["same_doc_accept_rate"] == 1.0 and r["cross_doc_accept_rate"] == 0.0]
    print(f"documents=20 (12 gov_report + 8 Qasper), pairs={v['n_pairs']}, same={v['n_same_doc']}, cross={v['n_cross_doc']}")
    print(f"tau=0.90: same accepted {t90['n_same_accepted']}/60, cross accepted {t90['n_cross_accepted']}/840")
    print(f"full-recall/zero-cross window in sampled taus: [{min(safe)}, {max(safe)}]")
    print(f"zero-cross-only interval: {v['zero_cross_acceptance']['tau_range']}")
    print("sampling scope: constructed candidate pairs from 20 LongBench documents; not a distribution-free production risk bound")
    print("threshold-transfer reproduction: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
