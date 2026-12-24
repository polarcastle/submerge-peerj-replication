#!/usr/bin/env python
"""Render only completed, output-audited PD transfer measurements."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(single: dict, packed: dict, cohort_repeat: dict,
           independent_repeat: dict, out: Path) -> dict:
    if single["status"] != "pd_aligned_analysis_pass" \
            or packed["status"] != "packed_same_transport_analysis_pass":
        raise ValueError("PD analysis has not passed")
    if cohort_repeat["status"] != "packed_cohort_pd_repeat_complete" \
            or independent_repeat["status"] != "packed_cohort_pd_repeat_complete":
        raise ValueError("packed repeat is incomplete")
    single_arms = single["arms"]
    single_names = ["native_bf16", "native_fp8", "independent_svd"]
    single_nixl = [single_arms[name]["nixl_bytes"]["mean"] for name in single_names]
    single_control = [single_arms[name]["control_bytes"]["mean"] for name in single_names]
    pair_nixl = [independent_repeat["consumer_nixl_bytes"]["mean"],
                 cohort_repeat["consumer_nixl_bytes"]["mean"]]
    pair_control = [independent_repeat["control_bytes"]["mean"],
                    cohort_repeat["control_bytes"]["mean"]]
    values = {"single_nixl_bytes": single_nixl, "single_control_bytes": single_control,
              "pair_nixl_bytes": pair_nixl, "pair_control_bytes": pair_control,
              "single_reduction_vs_bf16":
                  single["comparisons"]["independent_vs_native_bf16"]["reduction_fraction"],
              "same_transport_sharing_reduction":
                  packed["same_transport_incremental_sharing"]["reduction_fraction"]}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5))
    for axis, nixl, control, labels, title in (
        (axes[0], single_nixl, single_control,
         ["Native\nBF16 KV", "Native\nFP8 KV", "Independent\nSVD"],
         "Single request"),
        (axes[1], pair_nixl, pair_control,
         ["Independent\npair", "SubMerge\ncohort"],
         "Two requests; same packed transport")):
        x = np.arange(len(labels))
        nixl_mib = np.asarray(nixl) / 2**20
        control_mib = np.asarray(control) / 2**20
        axis.bar(x, nixl_mib, color="#2C7FB8", width=0.62, label="NIXL data plane")
        axis.bar(x, control_mib, bottom=nixl_mib, color="#C46A1B", width=0.62,
                 label="Measured control payload")
        totals = nixl_mib + control_mib
        for position, total in zip(x, totals):
            axis.text(position, total + max(totals) * 0.025, f"{total:.2f}",
                      ha="center", fontsize=9)
        axis.set_xticks(x, labels)
        axis.set_ylabel("Actual PD payload (MiB)")
        axis.set_ylim(0, max(totals) * 1.18)
        axis.grid(axis="y", alpha=0.2)
        axis.set_title(title)
    axes[0].text(2, (single_nixl[2] + single_control[2]) / 2**20 * 1.10,
                 f"−{values['single_reduction_vs_bf16'] * 100:.2f}% vs BF16",
                 ha="center", fontsize=9, color="#7D3C98")
    pair_total = pair_nixl[1] + pair_control[1]
    axes[1].text(1, pair_total / 2**20 * 1.10,
                 f"−{values['same_transport_sharing_reduction'] * 100:.2f}% sharing",
                 ha="center", fontsize=9, color="#7D3C98")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=2, frameon=False)
    fig.suptitle("Measured PD transfer; ten independent process pairs per arm",
                 y=0.99, fontsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    return {"status": "pd_transfer_figure_complete", "out": str(out), **values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single_analysis", required=True)
    parser.add_argument("--packed_analysis", required=True)
    parser.add_argument("--cohort_repeat", required=True)
    parser.add_argument("--independent_repeat", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = render(json.loads(Path(args.single_analysis).read_text()),
        json.loads(Path(args.packed_analysis).read_text()),
        json.loads(Path(args.cohort_repeat).read_text()),
        json.loads(Path(args.independent_repeat).read_text()), Path(args.out))
    audit = Path(args.out).with_suffix(".json")
    audit.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
