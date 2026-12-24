#!/usr/bin/env python3
"""Recompute per-layer residual and bound-coverage statistics for Theorem 2."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence" / "theory" / "all_layers_4b.json"


def distribution(values):
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def build():
    source = json.loads(DATA.read_text())
    rows = source["rows"]
    assert source["n_cases"] == len(rows) == 32
    assert source["rank"] == 96
    by_layer = defaultdict(list)
    for row in rows:
        by_layer[str(row["layer"])].append(row)
    layers = {}
    for layer, group in sorted(by_layer.items(), key=lambda item: int(item[0])):
        assert len(group) == 4
        layers[layer] = {
            "sigma_perp": distribution([row["sigma_perp"] for row in group]),
            "logit_ratio": distribution([row["logit_ratio"] for row in group]),
            "out_ratio": distribution([row["out_ratio"] for row in group]),
            "bound_violations": sum(not (row["logit_covered"] and row["out_covered"]) for row in group),
        }
    result = {
        "model": source["model"],
        "rank": source["rank"],
        "n_cases": len(rows),
        "n_layers": len(layers),
        "n_kv_heads_per_layer": 4,
        "sigma_perp": distribution([row["sigma_perp"] for row in rows]),
        "logit_ratio": distribution([row["logit_ratio"] for row in rows]),
        "out_ratio": distribution([row["out_ratio"] for row in rows]),
        "bound_violations": sum(not (row["logit_covered"] and row["out_covered"]) for row in rows),
        "by_layer": layers,
        "theorem1_spectral_gap_and_perturbation": "not available in the saved tensors; the condition-violation proportion is unknown",
        "scope": "One same-document pair at 512 tokens on Qwen3.5-4B; local Theorem 2 implementation checks only",
    }
    assert result["bound_violations"] == 0
    assert all(row["bound_violations"] == 0 for row in layers.values())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = build()
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    overall = result["sigma_perp"]
    print(f"cases={result['n_cases']}; violations={result['bound_violations']}")
    print(f"sigma_perp min/median/max={overall['min']:.6f}/{overall['median']:.6f}/{overall['max']:.6f}")
    for layer, row in result["by_layer"].items():
        values = row["sigma_perp"]
        print(f"layer {layer}: sigma_perp={values['min']:.6f}/{values['median']:.6f}/{values['max']:.6f}; violations={row['bound_violations']}/4")
    print(result["theorem1_spectral_gap_and_perturbation"])
    print("theory-check reproduction: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
