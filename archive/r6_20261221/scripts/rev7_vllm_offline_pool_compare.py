#!/usr/bin/env python
"""Compare token outputs from matched-batch offline independent-SVD engines."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_debug_pool_compare import compare_dirs
from scripts.rev7_vllm_latent_pool_compare import _memory_observation


def _prefill_schedule(directory: Path):
    path = directory / "gdn_metadata.jsonl"
    if not path.is_file():
        return None
    records = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("event") != "prepare_inputs" \
                or any(req.startswith("_") for req in row["request_ids"]):
            continue
        query = row["query_start_loc"]
        if max((end - start for start, end in zip(query, query[1:])), default=0) > 1:
            records.append({"num_tokens": row["num_tokens"], "query_start_loc": query})
    return records or None


def compare_offline(retained_dir: Path, pooled_dir: Path) -> dict:
    retained = json.loads((retained_dir / "summary.json").read_text())
    pooled = json.loads((pooled_dir / "summary.json").read_text())
    if retained["status"] != "submerge_multi_independent_smoke_pass" \
            or pooled["status"] != "submerge_latent_pool_smoke_pass" \
            or retained.get("latent_pool_enabled") is not False \
            or pooled.get("latent_pool_enabled") is not True:
        raise ValueError("invalid offline retained/pooled engine status")
    if retained["registry_manifest"] != pooled["registry_manifest"]:
        raise ValueError("offline prompt registration differs")
    before = retained["generated_token_ids"]
    after = pooled["generated_token_ids"]
    if len(before) != 2 or len(after) != 2 \
            or retained["generated_token_counts"] != pooled["generated_token_counts"]:
        raise ValueError("offline output protocol differs")
    outputs = [{"request_index": index,
                "exact_token_match": before_ids == after[index],
                "exact_text_match": retained["output_texts"][index] == pooled["output_texts"][index],
                "n_tokens": len(before_ids)}
               for index, before_ids in enumerate(before)]
    retained_bytes = sum(row["layer"]["compressed_bytes"] for row in retained["state_records"])
    pooled_bytes = sum(row["layer"]["compressed_bytes"] for row in pooled["state_records"])
    passed = all(row["exact_token_match"] and row["exact_text_match"] for row in outputs) \
        and retained_bytes == pooled_bytes
    schedules = {"retained": _prefill_schedule(retained_dir),
                 "pooled": _prefill_schedule(pooled_dir)}
    same_schedule = schedules["retained"] is not None \
        and schedules["retained"] == schedules["pooled"]
    if schedules["retained"] is None or schedules["pooled"] is None:
        status = "offline_latent_pool_schedule_unverified"
    elif not same_schedule:
        status = "offline_latent_pool_schedule_mismatch"
    else:
        status = "offline_latent_pool_output_consistency_pass" if passed \
            else "offline_latent_pool_output_consistency_failed"
    return {
        "status": status,
        "n_requests": len(outputs),
        "output_comparison": outputs,
        "exact_match_rate": sum(row["exact_token_match"] for row in outputs) / len(outputs),
        "retained_logical_bytes": retained_bytes,
        "pooled_logical_bytes": pooled_bytes,
        "same_logical_bytes": retained_bytes == pooled_bytes,
        "same_registered_prompts": True,
        "matched_batch_offline_engine": same_schedule,
        "same_prefill_schedule": same_schedule,
        "prefill_schedules": schedules,
        "dense_reference_released": pooled["dense_reference_released"],
        "memory_observation": {
            "retained": _memory_observation({"submerge_shadow_records": retained["state_records"]}),
            "pooled": _memory_observation({"submerge_shadow_records": pooled["state_records"]}),
        },
        "physical_memory_saving_claimed": False,
        "task_quality_evaluated": False,
        "source_sha256": {
            "retained": hashlib.sha256((retained_dir / "summary.json").read_bytes()).hexdigest(),
            "pooled": hashlib.sha256((pooled_dir / "summary.json").read_bytes()).hexdigest(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retained", required=True)
    parser.add_argument("--pooled", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--retained_debug")
    parser.add_argument("--pooled_debug")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite offline comparison: {out}")
    if (args.retained_debug is None) != (args.pooled_debug is None):
        raise SystemExit("both debug directories must be supplied together")
    result = compare_offline(Path(args.retained), Path(args.pooled))
    if args.retained_debug:
        result["tensor_comparison"] = compare_dirs(
            Path(args.retained_debug), Path(args.pooled_debug),
            allow_released_reference=result["dense_reference_released"])
        if result["tensor_comparison"]["status"] != "pool_tensor_consistency_pass" \
                and result["status"] == "offline_latent_pool_output_consistency_pass":
            result["status"] = "offline_latent_pool_output_consistency_failed"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "source_sha256"},
                     ensure_ascii=False, indent=2))
    if result["status"] != "offline_latent_pool_output_consistency_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
