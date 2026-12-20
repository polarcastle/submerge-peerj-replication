#!/usr/bin/env python
"""Compare native, independent-SVD and cohort serving without hiding negative results."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.analysis.eta_sweep import token_f1


def _ratio(value, baseline):
    if baseline == 0:
        raise ValueError("zero baseline in serving comparison")
    return value / baseline


def _validate_protocol(arms, records):
    fields = ("model", "n_requests", "concurrency", "max_tokens", "prompt_mode",
              "ignore_eos", "enable_prefix_caching", "enable_chunked_prefill",
              "repetitions", "warmup_requests",
              "disable_thinking", "default_chat_template_kwargs")
    for name, summary in arms.items():
        if summary.get("status") != "production_server_smoke_pass":
            raise ValueError(f"{name} has not passed")
        if summary["n_failed"] or summary["n_ok"] != summary["n_requests"] * summary["repetitions"]:
            raise ValueError(f"incomplete serving arm: {name}")
        for field in fields:
            if arms["native"].get(field) != summary.get(field):
                raise ValueError(f"protocol mismatch: {field}")
        if not summary["ignore_eos"] or summary["enable_prefix_caching"]:
            raise ValueError("comparison requires fixed output length and no prefix caching")
        if any(record.get("status") != "ok" or record.get("completion_tokens") != summary["max_tokens"]
               for record in records[name]):
            raise ValueError(f"invalid request record in {name}")
        if len(records[name]) != summary["n_ok"]:
            raise ValueError(f"request count differs from summary in {name}")


def _metrics(summary):
    return {
        "wall_ms": summary["wall_ms"],
        "throughput_completion_tokens_per_s": summary["throughput_completion_tokens_per_s"],
        "ttft_ms_p50": summary["ttft_ms"]["p50"],
        "tpot_ms_p50": summary["tpot_ms"]["p50"],
        "tpot_ms_p95": summary["tpot_ms"]["p95"],
        "e2e_ms_p50": summary["e2e_ms"]["p50"],
        "gpu_memory_used_mib_max": summary["gpu_memory_used_mib_max"],
        "completion_tokens": summary["completion_tokens"],
    }


def _storage_comparison(independent, cohort):
    if not independent.get("submerge_shadow_records") or not cohort.get("submerge_shadow_records"):
        return None
    baseline = {}
    merged = {}
    for row in independent["submerge_shadow_records"]:
        layer = row["layer"]
        baseline.setdefault((layer["content_hash"], layer["layer_idx"]), []).append(layer)
    for row in cohort["submerge_shadow_records"]:
        layer = row["layer"]
        merged.setdefault((layer["content_hash"], layer["layer_idx"]), []).append(layer)
    if baseline.keys() != merged.keys():
        raise ValueError("cohort storage records are not aligned")
    per_layer = []
    for content_hash, layer_idx in sorted(baseline, key=lambda item: (item[1], item[0])):
        before_rows = baseline[(content_hash, layer_idx)]
        after_rows = merged[(content_hash, layer_idx)]
        if len(before_rows) != len(after_rows):
            raise ValueError("cohort version counts differ")
        before = sum(row["compressed_bytes"] for row in before_rows)
        after = sum(row["compressed_bytes"] for row in after_rows)
        per_layer.append({"content_hash": content_hash, "layer_idx": layer_idx,
                          "independent_bytes": before, "cohort_bytes": after,
                          "cohort_over_independent": _ratio(after, before),
                          "n_versions": len(after_rows),
                          "roles": sorted({row["role"] for row in after_rows})})
    independent_total = sum(row["independent_bytes"] for row in per_layer)
    cohort_total = sum(row["cohort_bytes"] for row in per_layer)
    after_rows = [row["layer"] for row in cohort["submerge_shadow_records"]]
    before_rows = [row["layer"] for row in independent["submerge_shadow_records"]]
    presence = {bool(row.get("bytes_breakdown")) for row in after_rows}
    if len(presence) > 1:
        raise ValueError("some cohort states lack seven-component accounting")
    components = None
    if presence == {True}:
        names = set(after_rows[0]["bytes_breakdown"])
        if any(set(row["bytes_breakdown"]) != names for row in after_rows):
            raise ValueError("inconsistent cohort accounting components")
        components = {name: sum(int(row["bytes_breakdown"][name]) for row in after_rows)
                      for name in sorted(names)}
        if sum(components.values()) != cohort_total:
            raise ValueError("cohort seven-component sum differs from logical bytes")
    retained = bool(cohort.get("reference_storage_not_freed",
                               cohort.get("submerge_multi_audit", {}).get("reference_storage_not_freed", True)))
    return {
        "logical_cohort_over_independent": _ratio(cohort_total, independent_total),
        "logical_savings_fraction": 1.0 - _ratio(cohort_total, independent_total),
        "independent_bytes": independent_total, "cohort_bytes": cohort_total,
        "bytes_breakdown": components, "per_layer": per_layer,
        "scope": "all active request versions, including warmup",
        "dense_reference_retained": retained,
        "independent_dense_reference_bytes": sum(int(row.get("dense_reference_bytes", 0))
                                                  for row in before_rows),
        "cohort_dense_reference_bytes": sum(int(row.get("dense_reference_bytes", 0))
                                             for row in after_rows),
        "physical_memory_saving_claimed": False,
    }


def _output_rows(records, baseline_name, arm_name):
    baseline = {row["request_id"]: row for row in records[baseline_name]}
    arm = {row["request_id"]: row for row in records[arm_name]}
    if baseline.keys() != arm.keys():
        raise ValueError("request IDs are not aligned")
    rows = []
    for request_id, a in sorted(baseline.items()):
        b = arm[request_id]
        if a["prompt_tokens"] != b["prompt_tokens"]:
            raise ValueError(f"prompt mismatch: {request_id}")
        rows.append({"request_id": request_id,
                     "token_f1": token_f1(b["text"], a["text"]),
                     "exact_output_match": a["text"] == b["text"]})
    return rows


def _quality_summary(rows):
    return {
        "token_f1_mean": sum(row["token_f1"] for row in rows) / len(rows),
        "token_f1_min": min(row["token_f1"] for row in rows),
        "exact_match_rate": sum(row["exact_output_match"] for row in rows) / len(rows),
        "per_request": rows,
    }


def _validate_slo_configuration(arms, protocol):
    workload = protocol.get("workload", {})
    fields = ("model", "prompt_mode", "concurrency", "warmup_requests", "max_tokens",
              "ignore_eos", "max_model_len", "enable_prefix_caching", "enable_chunked_prefill",
              "disable_thinking", "default_chat_template_kwargs")
    for name, summary in arms.items():
        for field in fields:
            if field in workload and summary.get(field) != workload[field]:
                raise ValueError(f"SLO workload mismatch: {name}, {field}")
        for actual, frozen in (("n_requests", "n_requests_per_arm_round"),
                               ("repetitions", "repetitions_per_arm_round")):
            if frozen in workload and summary.get(actual) != workload[frozen]:
                raise ValueError(f"SLO workload mismatch: {name}, {frozen}")
    if "expected_request_states_per_submerge_arm" in protocol:
        for name in ("independent_svd", "cohort"):
            audit = arms[name].get("submerge_multi_audit", {})
            if audit.get("expected_states") != protocol["expected_request_states_per_submerge_arm"] \
                    or audit.get("expected_prefill_count") != protocol["expected_prefill_count_per_layer"] \
                    or audit.get("expected_warmup_states") != protocol["workload"]["warmup_requests"]:
                raise ValueError(f"SLO request lifecycle mismatch: {name}")
    cohort = protocol.get("cohort", {})
    for record in arms["cohort"].get("submerge_shadow_records", []):
        merge = record["layer"].get("merge")
        if not merge or not merge.get("merged"):
            continue
        for field in ("tau", "eta", "basis_transition"):
            if field in cohort and merge.get(field) != cohort[field]:
                raise ValueError(f"SLO cohort configuration mismatch: {field}")


def _slo_evaluation(arms, records, protocol):
    thresholds = protocol["latency"]
    quality = protocol["quality"]
    results = {}
    for name in arms:
        passed = []
        for row in records[name]:
            latency_ok = row["tpot_ms"] <= thresholds["tpot_ms_max"] \
                and row["ttft_ms"] <= thresholds["ttft_ms_max"]
            reference = {item["request_id"]: item for item in records["independent_svd"]}
            f1 = token_f1(row["text"], reference[row["request_id"]]["text"])
            quality_ok = f1 >= quality["min_token_f1_vs_independent"]
            passed.append({"request_id": row["request_id"], "latency_ok": latency_ok,
                           "quality_ok": quality_ok, "slo_ok": latency_ok and quality_ok,
                           "token_f1_vs_independent": f1})
        wall_s = arms[name]["wall_ms"] / 1000
        completion_ok = arms[name].get("completion_rate", 0.0) >= protocol["completion_rate_min"] \
            and arms[name].get("oom_count", 0) <= protocol["oom_count_max"] \
            and arms[name].get("warmup_failed", 0) <= protocol.get("warmup_failed_allowed", 0)
        count = sum(row["slo_ok"] for row in passed) if completion_ok else 0
        results[name] = {
            "n_slo_pass": count,
            "slo_pass_fraction": count / len(passed) if passed else 0.0,
            "slo_goodput_requests_per_s": count / wall_s if wall_s > 0 else None,
            "completion_ok": completion_ok,
            "completion_rate": arms[name].get("completion_rate"),
            "oom_count": arms[name].get("oom_count"),
            "per_request": passed,
        }
    return {"slo_goodput_evaluated": True, "protocol": protocol, "arms": results,
            "scope": "engineering output-consistency and latency SLO, not full task-quality certification"}


def compare_serving(arms, records, slo_protocol=None):
    _validate_protocol(arms, records)
    metrics = {name: _metrics(summary) for name, summary in arms.items()}
    ratios = {
        "independent_over_native_throughput": _ratio(
            metrics["independent_svd"]["throughput_completion_tokens_per_s"],
            metrics["native"]["throughput_completion_tokens_per_s"]),
        "cohort_over_native_throughput": _ratio(
            metrics["cohort"]["throughput_completion_tokens_per_s"],
            metrics["native"]["throughput_completion_tokens_per_s"]),
        "cohort_over_independent_throughput": _ratio(
            metrics["cohort"]["throughput_completion_tokens_per_s"],
            metrics["independent_svd"]["throughput_completion_tokens_per_s"]),
        "cohort_over_native_tpot_p50": _ratio(metrics["cohort"]["tpot_ms_p50"],
                                              metrics["native"]["tpot_ms_p50"]),
        "independent_over_native_tpot_p50": _ratio(metrics["independent_svd"]["tpot_ms_p50"],
                                                   metrics["native"]["tpot_ms_p50"]),
        "cohort_over_independent_tpot_p50": _ratio(metrics["cohort"]["tpot_ms_p50"],
                                                   metrics["independent_svd"]["tpot_ms_p50"]),
        "cohort_over_independent_ttft_p50": _ratio(metrics["cohort"]["ttft_ms_p50"],
                                                   metrics["independent_svd"]["ttft_ms_p50"]),
    }
    output = {
        "cohort_vs_independent": _quality_summary(_output_rows(records, "independent_svd", "cohort")),
        "cohort_vs_native": _quality_summary(_output_rows(records, "native", "cohort")),
    }
    storage = _storage_comparison(arms["independent_svd"], arms["cohort"])
    result = {
        "status": "serving_comparison_complete",
        "metrics": metrics,
        "ratios": ratios,
        "output_comparison": output,
        "storage_comparison": storage,
        "gpu_memory_peak_delta_mib": {
            "independent_minus_native": metrics["independent_svd"]["gpu_memory_used_mib_max"]
                - metrics["native"]["gpu_memory_used_mib_max"],
            "cohort_minus_independent": metrics["cohort"]["gpu_memory_used_mib_max"]
                - metrics["independent_svd"]["gpu_memory_used_mib_max"],
        },
        "dense_reference_retained": storage["dense_reference_retained"] if storage is not None else None,
        "physical_memory_saving_claimed": False,
        "task_quality_evaluated": False,
        "slo_goodput_evaluated": False,
    }
    if slo_protocol is not None:
        if not slo_protocol.get("pre_registered") or slo_protocol.get("test_tuning_allowed", True):
            raise ValueError("SLO protocol was not pre-registered and frozen")
        _validate_slo_configuration(arms, slo_protocol)
        result["slo"] = _slo_evaluation(arms, records, slo_protocol)
        result["slo_goodput_evaluated"] = True
    return result


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results_rev7/e15_submerge_serving_v6")
    parser.add_argument("--out", default=None)
    parser.add_argument("--slo_protocol", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out or root / "comparison.json")
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing comparison: {out}")
    arm_dirs = {"native": "native", "independent_svd": "independent", "cohort": "cohort"}
    arms = {name: json.loads((root / directory / "summary.json").read_text())
            for name, directory in arm_dirs.items()}
    records = {name: _read_jsonl(root / directory / "records.jsonl")
               for name, directory in arm_dirs.items()}
    protocol = json.loads(Path(args.slo_protocol).read_text()) if args.slo_protocol else None
    if protocol is not None:
        protocol_mtime = Path(args.slo_protocol).stat().st_mtime_ns
        earliest_summary = min((root / arm_dirs[name] / "summary.json").stat().st_mtime_ns
                               for name in arms)
        if protocol_mtime > earliest_summary:
            raise SystemExit("SLO protocol was written after serving results and is not pre-registered")
    result = compare_serving(arms, records, protocol)
    result["sources"] = {name: str(root / arm_dirs[name] / "summary.json") for name in arms}
    result["source_sha256"] = {
        name: hashlib.sha256((root / arm_dirs[name] / "summary.json").read_bytes()).hexdigest()
        for name in arms}
    if args.slo_protocol:
        result["slo_protocol_path"] = args.slo_protocol
        result["slo_protocol_sha256"] = hashlib.sha256(Path(args.slo_protocol).read_bytes()).hexdigest()
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
