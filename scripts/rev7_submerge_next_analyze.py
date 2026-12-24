#!/usr/bin/env python
"""Audit final aligned PD arms against native and same-transport independent outputs."""
import argparse
import hashlib
import json
from pathlib import Path


def agreement(actual, expected):
    return sum(a == b for a, b in zip(actual, expected)) / max(len(actual), len(expected), 1)


def analyze(root: Path) -> dict:
    root = Path(root)
    native_rows = [json.loads(line) for line in
                   (root / "final_native_reference_v2" / "records.jsonl").read_text().splitlines()]
    native = [row["output_token_ids"] for row in native_rows]
    arms = {}
    for name in ("independent", "longest", "aligned_longest", "aligned_allocated"):
        arm_root = root / f"final_pd_{name}_v2"
        state = json.loads((arm_root / "run_state.json").read_text())
        protocol_path = root / f"final_pd_{name}_v2.json"
        protocol = json.loads(protocol_path.read_text())
        if state["protocol_sha256"] != hashlib.sha256(protocol_path.read_bytes()).hexdigest():
            raise ValueError(f"protocol hash mismatch: {name}")
        order = protocol["aggregate_request_indices"]
        outputs = state.get("decode_output_token_ids")
        native_agreement = None
        independent_agreement = None
        if outputs is not None:
            native_agreement = [agreement(actual, native[index])
                                for actual, index in zip(outputs, order)]
        decode = [json.loads((arm_root / f"decode_record_{index}.json").read_text())
                  for index in range(len(order))] if outputs is not None else []
        arms[name] = {
            "driver_status": state["status"],
            "prompt_order": order,
            "output_token_ids": outputs,
            "native_agreement": native_agreement,
            "native_quality_pass": native_agreement is not None
                and all(value >= protocol["output_agreement_threshold"] for value in native_agreement),
            "total_pd_payload_bytes": state.get("total_pd_payload_bytes"),
            "packed_payload_bytes": (state.get("compressed_control_channel") or {}).get("payload_bytes"),
            "nixl_gdn_bytes": (state.get("consumer_nixl_transfer") or {}).get("bytes_transferred"),
            "logical_total_bytes": (state.get("packed_cohort_state") or {}).get("logical_total_bytes"),
            "merged_layers": (state.get("packed_cohort_state") or {}).get("merged_member_layers"),
            "fallback_layers": (state.get("packed_cohort_state") or {}).get("fallback_layers"),
            "consumer_prefill_avoided": ((state.get("packed_cohort_consumer_audit") or {})
                .get("checks", {}).get("consumer_prefill_avoided")),
            "dense_reference_released": ((state.get("packed_cohort_consumer_audit") or {})
                .get("checks", {}).get("dense_reference_released")),
            "ttft_ms_by_request": [row["ttft_ms"] for row in decode],
            "tpot_ms_by_request": [row["tpot_ms"] for row in decode],
            "gpu_peak_mib": state.get("gpu_memory_used_mib_max"),
            "gpu_after_mib": state.get("gpu_memory_after_mib"),
            "error": state.get("error"),
        }
    independent_outputs = arms["independent"]["output_token_ids"]
    if independent_outputs is not None:
        for name, row in arms.items():
            if row["output_token_ids"] is None:
                continue
            row["independent_agreement"] = [agreement(actual, independent_outputs[index])
                for actual, index in zip(row["output_token_ids"], row["prompt_order"])]
    baseline = arms["independent"]["total_pd_payload_bytes"]
    for row in arms.values():
        row["payload_saving_vs_independent_fraction"] = (
            (baseline - row["total_pd_payload_bytes"]) / baseline
            if baseline and row["total_pd_payload_bytes"] is not None else None)
    offline = json.loads((root / "alignment_final_v2.json").read_text())
    mechanics = all(row["consumer_prefill_avoided"] and row["dense_reference_released"]
                    and row["gpu_after_mib"] is not None and row["gpu_after_mib"] <= 64
                    for row in arms.values())
    quality = all(row["native_quality_pass"] for row in arms.values())
    return {"status": "submerge_next_final_analysis_pass" if mechanics and quality
            else "submerge_next_final_mechanics_pass_quality_failed" if mechanics
            else "submerge_next_final_analysis_failed",
        "arms": arms, "offline": {"summaries": offline["summaries"],
            "allocated": {key: value for key, value in offline["allocated"].items()}},
        "native_output_agreement_threshold": 0.90,
        "physical_allocator_saving_claimed": False,
        "production_performance_claimed": False,
        "natural_classroom_claimed": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = analyze(Path(args.root))
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"refuse to overwrite analysis: {out}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
