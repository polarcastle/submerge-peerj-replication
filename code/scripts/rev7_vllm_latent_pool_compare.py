#!/usr/bin/env python
"""Compare retained and latent-backed independent SVD without asserting physical savings."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from submerge.analysis.eta_sweep import token_f1


def cache_metrics(path: Path) -> dict:
    text = path.read_text()
    tokens = re.search(r"GPU KV cache size: ([\d,]+) tokens, Maximum concurrency for (\d+) tokens per request: ([\d.]+)x", text)
    memory = re.search(r"(\d+) KV cache blocks \(([\d.]+) GiB\)", text)
    block_size = re.search(r"Setting attention block size to (\d+) tokens", text)
    lcm = re.search(r"kv lcm block sizes (\d+)", text)
    return {
        "gpu_kv_cache_tokens": int(tokens.group(1).replace(",", "")) if tokens else None,
        "tokens_per_request": int(tokens.group(2)) if tokens else None,
        "reported_max_concurrency": float(tokens.group(3)) if tokens else None,
        "kv_cache_blocks": int(memory.group(1)) if memory else None,
        "kv_cache_gib": float(memory.group(2)) if memory else None,
        "attention_block_size": int(block_size.group(1)) if block_size else None,
        "lcm_block_size": int(lcm.group(1)) if lcm else None,
    }


def _strided_span_bytes(raw):
    if "stride" not in raw or "dtype" not in raw:
        return None
    dtype_sizes = {"torch.bfloat16": 2, "torch.float16": 2,
                   "torch.float32": 4, "torch.uint8": 1, "torch.int8": 1}
    if raw["dtype"] not in dtype_sizes:
        raise ValueError(f"unsupported cache-view dtype: {raw['dtype']}")
    return (sum((size - 1) * abs(stride) for size, stride in
                zip(raw["shape"], raw["stride"])) + 1) * dtype_sizes[raw["dtype"]]


def cache_view_metrics(directory: Path):
    path = directory / "cache_views.jsonl"
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or any(len(row["raw"]["shape"]) != 4 for row in rows):
        raise ValueError("native cache view audit is missing four-dimensional views")
    layers = list({row["layer_idx"]: row for row in rows}.values())
    return {
        "n_layers": len(layers),
        "n_binding_events": len(rows),
        "raw_bytes_per_layer_sum": sum(row["raw"]["bytes"] for row in layers),
        "raw_strided_span_bytes_per_layer_sum": sum(
            _strided_span_bytes(row["raw"]) for row in layers)
            if all(_strided_span_bytes(row["raw"]) is not None for row in layers) else None,
        "byte_accounting": "raw_bytes_per_layer_sum is logical shape numel; "
                           "raw_strided_span includes non-contiguous strides and padding",
        "content_widths": sorted({row["raw"]["shape"][-1] for row in rows}),
        "layers": layers,
        "binding_events": rows,
    }


def _memory_observation(summary):
    rows = summary["submerge_shadow_records"]
    return {
        "max_allocated_bytes": max((row["layer"].get("cuda_allocated_bytes", 0) for row in rows),
                                   default=None),
        "max_reserved_bytes": max((row["layer"].get("cuda_reserved_bytes", 0) for row in rows),
                                  default=None),
        "dense_reference_bytes": sum(row["layer"]["dense_reference_bytes"] for row in rows),
        "scope": "per-layer write snapshots; not a full-server peak",
    }


def compare(retained_dir: Path, pooled_dir: Path) -> dict:
    retained = json.loads((retained_dir / "summary.json").read_text())
    pooled = json.loads((pooled_dir / "summary.json").read_text())
    records = []
    for name, directory, summary, expect_pool in (
            ("retained", retained_dir, retained, False), ("pooled", pooled_dir, pooled, True)):
        if summary["status"] != "production_server_smoke_pass" \
                or summary["latent_pool_enabled"] is not expect_pool:
            raise ValueError(f"invalid {name} serving status or pool flag")
        bound = {row.get("latent_backing_bound") for row in summary["submerge_shadow_records"]}
        if bound != {expect_pool}:
            raise ValueError(f"unexpected {name} latent binding state: {bound}")
    if retained.get("kv_cache_memory_bytes") != pooled.get("kv_cache_memory_bytes"):
        raise ValueError("retained and pooled KV budgets differ")
    retained_records = {row["request_id"]: row for row in
                        (json.loads(line) for line in (retained_dir / "records.jsonl").read_text().splitlines())}
    pooled_records = {row["request_id"]: row for row in
                      (json.loads(line) for line in (pooled_dir / "records.jsonl").read_text().splitlines())}
    if retained_records.keys() != pooled_records.keys():
        raise ValueError("request IDs are not aligned")
    for request_id, before in retained_records.items():
        after = pooled_records[request_id]
        if before["prompt_tokens"] != after["prompt_tokens"] \
                or before["completion_tokens"] != after["completion_tokens"]:
            raise ValueError(f"input/output protocol differs: {request_id}")
        records.append({"request_id": request_id,
                        "exact_output_match": before["text"] == after["text"],
                        "token_f1": token_f1(after["text"], before["text"])})
    retained_bytes = sum(row["layer"]["compressed_bytes"] for row in retained["submerge_shadow_records"])
    pooled_bytes = sum(row["layer"]["compressed_bytes"] for row in pooled["submerge_shadow_records"])
    passed = all(row["exact_output_match"] for row in records) and retained_bytes == pooled_bytes
    retained_views = cache_view_metrics(retained_dir)
    pooled_views = cache_view_metrics(pooled_dir)
    raw_bytes_ratio = None
    raw_span_ratio = None
    if retained_views is not None and pooled_views is not None:
        raw_bytes_ratio = pooled_views["raw_bytes_per_layer_sum"] / retained_views["raw_bytes_per_layer_sum"]
        if retained_views["raw_strided_span_bytes_per_layer_sum"] is not None \
                and pooled_views["raw_strided_span_bytes_per_layer_sum"] is not None:
            raw_span_ratio = (pooled_views["raw_strided_span_bytes_per_layer_sum"]
                              / retained_views["raw_strided_span_bytes_per_layer_sum"])
    result = {
        "status": "latent_pool_output_consistency_pass" if passed else "latent_pool_output_consistency_failed",
        "n_requests": len(records),
        "exact_match_rate": sum(row["exact_output_match"] for row in records) / len(records),
        "min_token_f1": min(row["token_f1"] for row in records),
        "output_comparison": records,
        "retained_logical_bytes": retained_bytes,
        "pooled_logical_bytes": pooled_bytes,
        "same_logical_bytes": retained_bytes == pooled_bytes,
        "cache_metrics": {"retained": cache_metrics(retained_dir / "server.log"),
                          "pooled": cache_metrics(pooled_dir / "server.log")},
        "requested_kv_cache_memory_bytes": retained.get("kv_cache_memory_bytes"),
        "cache_views": {"retained": retained_views, "pooled": pooled_views},
        "raw_view_bytes_pooled_over_retained": raw_bytes_ratio,
        "raw_strided_span_bytes_pooled_over_retained": raw_span_ratio,
        "raw_view_bytes_metric_scope": "logical shape numel only; not physical allocation",
        "raw_strided_span_metric_scope": "per-layer address span including padding; not standalone allocator bytes",
        "dense_reference_retained": retained["reference_storage_not_freed"] \
            and pooled["reference_storage_not_freed"],
        "reference_storage_not_freed": {
            "retained": retained["reference_storage_not_freed"],
            "pooled": pooled["reference_storage_not_freed"],
        },
        "memory_observation": {"retained": _memory_observation(retained),
                               "pooled": _memory_observation(pooled)},
        "native_consistency_evaluated": False,
        "task_quality_evaluated": False,
        "physical_memory_saving_claimed": False,
        "source_sha256": {
            "retained": hashlib.sha256((retained_dir / "summary.json").read_bytes()).hexdigest(),
            "pooled": hashlib.sha256((pooled_dir / "summary.json").read_bytes()).hexdigest(),
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retained", default="results_rev7/e15_submerge_independent_corrected")
    parser.add_argument("--pooled", default="results_rev7/e15_submerge_latent_pool_retain_v4")
    parser.add_argument("--out", default="results_rev7/e15_submerge_latent_binding/retained_vs_pool.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing comparison: {out}")
    result = compare(Path(args.retained), Path(args.pooled))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "latent_pool_output_consistency_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
