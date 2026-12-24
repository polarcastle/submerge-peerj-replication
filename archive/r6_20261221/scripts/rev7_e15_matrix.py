#!/usr/bin/env python
"""生成同负载 E15 多臂原型对照矩阵。"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from submerge.constants import MODEL_PATH
from submerge.eval.output_agreement import output_agreement, read_decode_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="append", required=True,
                        help="arm=summary.json，FullKV 臂名必须为 fullkv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=MODEL_PATH)
    args = parser.parse_args()
    rows = {}
    for item in args.summary:
        arm, path = item.split("=", 1)
        if arm in rows:
            raise SystemExit(f"duplicate arm: {arm}")
        row = json.loads(Path(path).read_text())
        if row.get("status") != "prototype_concurrency_complete" or row["result"]["decode_skipped"]:
            raise SystemExit(f"incomplete E15 arm: {arm}")
        rows[arm] = {"path": path, "summary": row,
                     "manifest": json.loads((Path(path).parent / "run_manifest.json").read_text()),
                     "decode": read_decode_records(Path(path).parent / "records.jsonl")}
    if "fullkv" not in rows:
        raise SystemExit("comparison requires a fullkv baseline")
    base = rows["fullkv"]["summary"]
    matrix = {}
    for arm, item in rows.items():
        row = item["summary"]
        result = row["result"]

        def ratio(field):
            denominator = base["result"][field]
            return result[field] / denominator if denominator not in (None, 0) else None

        matrix[arm] = {
            "path": item["path"],
            "peak_mem_ratio_vs_fullkv": ratio("peak_mem_mib"),
            "logical_bytes_ratio_vs_fullkv": ratio("logical_bytes"),
            "batch_step_tpot_ratio_vs_fullkv": ratio("tpot_ms"),
            "throughput_ratio_vs_fullkv": row["throughput_completed_sequences_per_s"] /
                                           base["throughput_completed_sequences_per_s"],
            "resident_sequences": result["resident_sequences"],
            "logical_bytes": result["logical_bytes"],
            "batch_step_tpot_ms": result["tpot_ms"],
            "cache_assembly_ms": row["cache_assembly_ms_mean"],
            "wall_ms": row["wall_ms"],
        }
    output = {
        "status": "prototype_matrix_complete", "production_serving_claim_allowed": False,
        "cohort_request_ids": {arm: item["summary"].get("run_sha256") for arm, item in rows.items()},
        "arms": matrix,
    }
    request_sets = {arm: item["manifest"]["cohort_request_ids"] for arm, item in rows.items()}
    if len({json.dumps(value) for value in request_sets.values()}) != 1:
        raise SystemExit("E15 arms do not use identical request sets")
    for field in ("model", "dataset", "split", "group_size", "max_tokens", "decode_tokens",
                  "micro_batch", "kv_budget_gib"):
        if len({json.dumps(item["manifest"].get(field)) for item in rows.values()}) != 1:
            raise SystemExit(f"E15 arms do not use identical protocol field: {field}")
    compressed_manifests = [item["manifest"] for arm, item in rows.items() if arm != "fullkv"]
    if any(not item.get("rank_table_sha256") for item in compressed_manifests) \
            or len({item["rank_table_sha256"] for item in compressed_manifests}) > 1:
        raise SystemExit("E15 compressed arms do not share an auditable rank_table_sha256")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    for arm, item in rows.items():
        matrix[arm]["quality_vs_fullkv"] = output_agreement(
            item["decode"], rows["fullkv"]["decode"], tokenizer)
        matrix[arm]["quality_merge_induced_vs_svd_only"] = output_agreement(
            item["decode"], rows["svd_only"]["decode"], tokenizer
        ) if "svd_only" in rows and arm not in ("fullkv", "svd_only") else None
    output["cohort_request_ids"] = next(iter(request_sets.values()))
    output["quality_scope"] = (f"{rows['fullkv']['manifest']['max_tokens']}-token input, "
                               f"{rows['fullkv']['manifest']['decode_tokens']}-token greedy-output agreement; "
                               "not full task quality")
    output["goodput_evaluated"] = False
    output["notes"] = ["all arms use identical requests and protocol fields checked via run manifests",
                       "ratios are PyTorch prototype measurements, not production gains",
                       "quality is token-level agreement, not an SLO or a complete task-quality evaluation"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
