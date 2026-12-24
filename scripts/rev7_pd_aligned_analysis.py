#!/usr/bin/env python
"""Independently compare PD-aligned native, prefix and compressed rounds."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_classroom_repeat import distribution
from scripts.rev7_pd_nixl_smoke import nixl_transfer_summary


def summarize_rounds(root: Path) -> dict:
    rounds = sorted(root.glob("round_[0-9][0-9]"))
    if not rounds:
        raise ValueError(f"no PD rounds under {root}")
    rows = []
    for round_dir in rounds:
        state = json.loads((round_dir / "run_state.json").read_text())
        record = json.loads((round_dir / "decode_record.json").read_text())
        if state["status"] != "pd_nixl_smoke_pass" or record["status"] != "ok":
            raise ValueError(f"failed or incomplete round: {round_dir}")
        transfer = state.get("consumer_nixl_transfer") or nixl_transfer_summary(
            (round_dir / "consumer" / "metrics.prom").read_text())
        control = state.get("compressed_control_channel", {}).get("payload_bytes", 0)
        total = state.get("total_pd_payload_bytes", transfer["bytes_transferred"] + control)
        if total != transfer["bytes_transferred"] + control:
            raise ValueError(f"PD payload accounting mismatch: {round_dir}")
        rows.append({
            "round": round_dir.name, "output_token_ids": record["output_token_ids"],
            "nixl_bytes": transfer["bytes_transferred"], "control_bytes": control,
            "total_payload_bytes": total, "ttft_ms": record["ttft_ms"],
            "tpot_ms": record["tpot_ms"], "e2e_ms": record["e2e_ms"],
            "gpu_peak_mib": state["gpu_memory_used_mib_max"],
            "producer_exit_whole_card_reduction_mib":
                state["producer_exit"]["whole_card_reduction_mib"],
            "dense_reference_bytes": state.get("compressed_consumer_audit", {}).get(
                "dense_reference_bytes", None),
            "latent_transfer_exact": state.get("latent_transfer_audit", {}).get("status") in
                (None, "latent_transfer_exact"),
            "native_output_match": state["aggregate_exact_token_match"],
            "producer_local_hits": state.get("producer_prefix_cache", {})
                .get("measurement_delta", {}).get("local_hits"),
            "consumer_local_hits": state.get("consumer_prefix_cache", {})
                .get("measurement_delta", {}).get("local_hits"),
            "consumer_external_hits": state.get("consumer_prefix_cache", {})
                .get("measurement_delta", {}).get("external_hits"),
        })
    outputs = {tuple(row["output_token_ids"]) for row in rows}
    return {
        "n_rounds": len(rows), "outputs_stable": len(outputs) == 1,
        "native_output_match_all": all(row["native_output_match"] for row in rows),
        "nixl_bytes": distribution([row["nixl_bytes"] for row in rows]),
        "control_bytes": distribution([row["control_bytes"] for row in rows]),
        "total_payload_bytes": distribution([row["total_payload_bytes"] for row in rows]),
        "ttft_ms": distribution([row["ttft_ms"] for row in rows]),
        "tpot_ms": distribution([row["tpot_ms"] for row in rows]),
        "e2e_ms": distribution([row["e2e_ms"] for row in rows]),
        "gpu_peak_mib": distribution([row["gpu_peak_mib"] for row in rows]),
        "producer_exit_whole_card_reduction_mib": distribution(
            [row["producer_exit_whole_card_reduction_mib"] for row in rows]),
        "dense_reference_bytes_all": sorted({row["dense_reference_bytes"] for row in rows}),
        "latent_transfer_exact_all": all(row["latent_transfer_exact"] for row in rows),
        "producer_local_hits": distribution([row["producer_local_hits"] for row in rows])
            if all(row["producer_local_hits"] is not None for row in rows) else None,
        "consumer_local_hits": distribution([row["consumer_local_hits"] for row in rows])
            if all(row["consumer_local_hits"] is not None for row in rows) else None,
        "consumer_external_hits": distribution([row["consumer_external_hits"] for row in rows])
            if all(row["consumer_external_hits"] is not None for row in rows) else None,
        "rounds": rows,
    }


def reduction(native: dict, treatment: dict) -> dict:
    baseline = native["total_payload_bytes"]["mean"]
    observed = treatment["total_payload_bytes"]["mean"]
    return {
        "baseline_bytes": baseline, "treatment_bytes": observed,
        "saved_bytes": baseline - observed,
        "reduction_fraction": (baseline - observed) / baseline,
        "n_native": native.get("n_rounds", native.get("n_independent_process_pairs")),
        "n_treatment": treatment.get("n_rounds", treatment.get("n_independent_process_pairs")),
        "scope": "descriptive actual-payload comparison over independent process pairs",
    }


def analyze(native_bf16: dict, native_fp8: dict, independent: dict,
            native_prefix: dict | None = None) -> dict:
    complete = all(item["outputs_stable"] and item["native_output_match_all"]
                   for item in (native_bf16, native_fp8, independent))
    complete = complete and independent["dense_reference_bytes_all"] == [0] \
        and independent["latent_transfer_exact_all"]
    result = {
        "status": "pd_aligned_analysis_pass" if complete else "pd_aligned_analysis_failed",
        "arms": {"native_bf16": native_bf16, "native_fp8": native_fp8,
                 "independent_svd": independent},
        "comparisons": {
            "independent_vs_native_bf16": reduction(native_bf16, independent),
            "independent_vs_native_fp8": reduction(native_fp8, independent),
        },
        "physical_memory_saving_claimed": False,
        "physical_memory_note": "Fixed reserved pools and whole-card peaks are reported; actual payload reduction does not imply allocator savings",
        "production_performance_claim_allowed": False,
    }
    if native_prefix is not None:
        zero = native_prefix["nixl_bytes"]["mean"] == 0
        local_hits = native_prefix["consumer_local_hits"]["mean"]
        prefix_valid = (zero and local_hits > 0) or (not zero and local_hits > 0)
        result["arms"]["native_exact_prefix"] = native_prefix
        result["exact_prefix_zero_transfer_observed"] = zero
        result["prefix_transfer_comparison"] = reduction(native_bf16, native_prefix)
        result["prefix_local_hits"] = local_hits
        result["status"] = "pd_aligned_analysis_pass" \
            if complete and prefix_valid else "pd_aligned_analysis_failed"
    return result


def analyze_packed(cohort: dict, independent: dict) -> dict:
    complete = cohort.get("status") == "packed_cohort_pd_repeat_complete" \
        and independent.get("status") == "packed_cohort_pd_repeat_complete" \
        and cohort.get("outputs_stable_and_match_native") is True \
        and independent.get("outputs_stable_and_match_native") is True
    return {
        "status": "packed_same_transport_analysis_pass" if complete
            else "packed_same_transport_analysis_failed",
        "same_transport_incremental_sharing": reduction(independent, cohort),
        "cohort_total_payload_bytes": cohort["total_payload_bytes"],
        "independent_total_payload_bytes": independent["total_payload_bytes"],
        "cohort_logical_total_bytes": cohort["logical_total_bytes"],
        "independent_logical_total_bytes": independent["logical_total_bytes"],
        "scope": "both arms use one packed HTTP bundle and two GDN-only NIXL transfers",
        "physical_memory_saving_claimed": False,
        "production_performance_claim_allowed": False,
    }


def analyze_native_pair(native: dict, cohort: dict, independent: dict) -> dict:
    native_complete = native.get("status") == "native_pair_pd_repeat_complete" \
        and native.get("outputs_stable_and_match_native") is True
    packed = analyze_packed(cohort, independent)
    return {"status": "native_pair_cohort_analysis_pass" if native_complete
                and packed["status"] == "packed_same_transport_analysis_pass"
                else "native_pair_cohort_analysis_failed",
            "cohort_vs_native_full_kv_pair": reduction(native, cohort),
            "cohort_vs_same_transport_independent":
                packed["same_transport_incremental_sharing"],
            "physical_memory_saving_claimed": False,
            "production_performance_claim_allowed": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("native_bf16", "native_fp8", "independent"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--native_prefix", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summaries = {name: summarize_rounds(Path(getattr(args, name)))
                 for name in ("native_bf16", "native_fp8", "independent")}
    prefix = summarize_rounds(Path(args.native_prefix)) if args.native_prefix else None
    result = analyze(summaries["native_bf16"], summaries["native_fp8"],
                     summaries["independent"], prefix)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite aligned analysis: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "arms"},
                     ensure_ascii=False, indent=2))
    if result["status"] != "pd_aligned_analysis_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
