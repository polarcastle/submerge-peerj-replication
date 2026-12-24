#!/usr/bin/env python
"""Run a two-request packed-SubMerge cohort across real P/D processes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_pd_nixl_smoke import (_post_binary, _post_json, _stop, _wait_health,
    cache_config_summary, decode_transfer_params, find_field, nixl_transfer_summary,
    prefix_cache_summary, server_command)
from scripts.rev7_vllm_server_bench import (GPUMemoryMonitor, ProcessTreeMemoryMonitor,
    _prompts, _query_gpu_memory_mib, _read_metrics, _stream_request)


def protocol_prompts(protocol: dict) -> list[str]:
    prompt_indices = protocol.get("prompt_indices", [0, 1])
    if "prompt_spec" not in protocol:
        prompt_pool = _prompts("classroom", max(prompt_indices) + 1)
        return [prompt_pool[index] for index in prompt_indices]
    path = Path(protocol["prompt_spec"])
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != protocol["prompt_spec_sha256"]:
        raise ValueError("cohort prompt specification hash mismatch")
    spec = json.loads(payload)
    document = spec["document"] * int(spec["repetitions"])
    prompt_pool = [f"{row['student_context']}\n\n{document}\nQuestion: {row['question']}"
                   for row in spec["requests"]]
    return [prompt_pool[index] for index in prompt_indices]


def expected_prompt_counts(protocol: dict) -> list[int]:
    if "prompt_token_counts" in protocol:
        return protocol["prompt_token_counts"]
    return [protocol["expected_prompt_tokens"], protocol["expected_prompt_tokens"]]


def token_ids(tokenizer, prompt: str) -> list[int]:
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
        add_generation_prompt=True, enable_thinking=False, tokenize=True)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(token) for token in ids]


def write_registry(protocol: dict, prompts: list[str], path: Path) -> None:
    import transformers
    from submerge.serving.schema import PromptEnvelope, token_ids_sha256
    from submerge.eval.vllm_request_registry import RequestRegistration
    tokenizer = transformers.AutoTokenizer.from_pretrained(protocol["model"])
    tokenizer_hash = hashlib.sha256((Path(protocol["model"]) / "tokenizer_config.json").read_bytes()).hexdigest()
    template_hash = hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest()
    config = json.loads((Path(protocol["model"]) / "config.json").read_text())
    text_config = config.get("text_config", config)
    rope_hash = hashlib.sha256(json.dumps(text_config.get("rope_parameters", {}),
        sort_keys=True).encode()).hexdigest()
    registrations = []
    merge_policy = protocol.get("registry_merge_policy", "principal_angle")
    layer_mask = None
    plan_sha256 = None
    if merge_policy == "frozen_rc_psm":
        plan_bytes = Path(protocol["frozen_plan"]).read_bytes()
        plan = json.loads(plan_bytes)
        layer_mask = tuple(tuple(row) for row in plan["layer_mask"])
        plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
        if protocol.get("frozen_plan_sha256") not in (None, plan_sha256):
            raise ValueError("frozen RC-PSM plan SHA-256 mismatch")
    cached_hashes = []
    for index, prompt in enumerate(prompts):
        request_id = "master" if index == 0 else "member"
        ids = token_ids(tokenizer, prompt)
        expected_counts = expected_prompt_counts(protocol)
        if len(ids) != expected_counts[index]:
            raise ValueError("cohort prompt length mismatch")
        cached_hashes.append(token_ids_sha256(ids[:-1]))
        envelope = PromptEnvelope(request_id=request_id, tenant_id="tenant-a",
            system_scope_id="classroom-pd", model_key=Path(protocol["model"]).name,
            tokenizer_hash=tokenizer_hash, chat_template_hash=template_hash,
            prompt_token_ids=tuple(ids[:-1]), rope_config_hash=rope_hash, dtype="bf16")
        registrations.append(RequestRegistration(envelope, "cohort-pd-0", "master",
            merge_policy=merge_policy, layer_mask=layer_mask, plan_sha256=plan_sha256))
    if merge_policy == "frozen_rc_psm" \
            and plan.get("validation_prompt_hashes") != cached_hashes:
        raise ValueError("validation prompts differ from the frozen RC-PSM plan")
    path.write_text(json.dumps({"registrations": [
        {"envelope": row.envelope.to_dict(), "cohort_id": row.cohort_id,
         "master_request_id": row.master_request_id, "merge_policy": row.merge_policy,
         "layer_mask": row.layer_mask, "plan_sha256": row.plan_sha256}
        for row in registrations]}, indent=2) + "\n")


def cohort_audit(out: Path, *, require_merged: bool = True,
                 require_fallback: bool = True) -> dict:
    records = [json.loads(path.read_text()) for path in
               sorted((out / "consumer" / "shadow").glob("block_*/layer_*.json"))]
    roles = sorted(set(record["layer"]["role"] for record in records))
    merged_layers = sorted({record["layer"]["layer_idx"] for record in records
                            if record["layer"]["role"] == "cohort_member"})
    fallback_layers = sorted({record["layer"]["layer_idx"] for record in records
                              if record["layer"]["role"] == "independent_svd"})
    checks = {
        "sixteen_layer_member_records": len(records) == 16,
        "valid_roles": set(roles) <= {"cohort_master", "cohort_member", "independent_svd"},
        "merged_and_fallback_layers": (bool(merged_layers)
            and (bool(fallback_layers) or not require_fallback))
            if require_merged else not merged_layers and len(fallback_layers) == 8,
        "remote_state_imported": all(row["layer"]["remote_state_imported"] for row in records),
        "consumer_prefill_avoided": all(row["layer"]["prefill_count"] == 0 for row in records),
        "dense_reference_released": all(not row["reference_storage_not_freed"] for row in records),
        "compressed_attention": all(row["attention_uses_compressed_reconstruction"] for row in records),
    }
    return {"status": "packed_cohort_consumer_pass" if all(checks.values())
            else "packed_cohort_consumer_failed", "checks": checks,
            "merged_member_layers": merged_layers, "fallback_layers": fallback_layers,
            "dense_reference_bytes": sum(row["layer"]["dense_reference_bytes"] for row in records)}


def run(protocol_path: Path, out: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "frozen_before_inference" \
            or protocol.get("representation") not in ("packed_submerge_cohort",
                                                       "native_full_kv_pair") \
            or protocol.get("allow_concurrent_p_d") is not True:
        raise ValueError("invalid packed-cohort PD protocol")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refuse to overwrite packed cohort: {out}")
    native_pair = protocol["representation"] == "native_full_kv_pair"
    pass_status = "native_pair_pd_smoke_pass" if native_pair else "packed_cohort_pd_smoke_pass"
    fail_status = "native_pair_pd_smoke_failed" if native_pair else "packed_cohort_pd_smoke_failed"
    out.mkdir(parents=True)
    protocol_bytes = protocol_path.read_bytes()
    (out / "protocol.json").write_bytes(protocol_bytes)
    if protocol.get("rate_plan") is not None:
        plan_path = Path(protocol["rate_plan"])
        plan_bytes = plan_path.read_bytes()
        plan = json.loads(plan_bytes)
        if hashlib.sha256(plan_bytes).hexdigest() != protocol["rate_plan_sha256"]:
            raise ValueError("rate plan hash mismatch")
        if plan["prompt_spec_sha256"] != protocol["prompt_spec_sha256"] \
                or plan["layer_eta"] != protocol.get("cohort_eta_by_layer"):
            raise ValueError("rate plan does not match the frozen prompt or eta map")
    prompts = protocol_prompts(protocol)
    registry = out / "registry.json"
    write_registry(protocol, prompts, registry)
    result = {"status": "native_pair_pd_running" if native_pair else "packed_cohort_pd_running",
              "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
              "policy": protocol["cohort_policy"],
              "physical_kv_reduction_claimed": False,
              "online_pd_performance_claim_allowed": False}
    processes = {"producer": None, "consumer": None}
    monitors = {}
    gpu_monitor = GPUMemoryMonitor()
    gpu_monitor.start()
    try:
        from submerge.eval.vllm_env import configure_vllm_environment
        from submerge.eval.vllm_submerge_model import submerge_architecture
        configure_vllm_environment(protocol["workspace"])
        for role in ("producer", "consumer"):
            role_out = out / role
            role_out.mkdir()
            env = os.environ.copy()
            expected_tokens = expected_prompt_counts(protocol)
            expected_env = json.dumps(expected_tokens)
            env.update({"VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
                "VLLM_NIXL_SIDE_CHANNEL_PORT": str(protocol[f"{role}_side_channel_port"]),
                "VLLM_SSM_CONV_STATE_LAYOUT": "DS", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "PYTHONDONTWRITEBYTECODE": "1", "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
                "SUBMERGE_ACTIVE": "1", "SUBMERGE_VALIDATE_NATIVE": "0",
                "SUBMERGE_MULTI_INDEPENDENT": "1", "SUBMERGE_COHORT_ENABLE": "1",
                "SUBMERGE_COHORT_TAU": str(protocol["cohort_tau"]),
                "SUBMERGE_COHORT_ETA": str(protocol["cohort_eta"]),
                "SUBMERGE_RELEASE_DENSE_REFERENCES": "1", "SUBMERGE_LATENT_POOL": "0",
                "SUBMERGE_PD_PACKED_COHORT": "1", "SUBMERGE_RK": str(protocol["rank_k"]),
                "SUBMERGE_RV": str(protocol["rank_v"]),
                "SUBMERGE_PROMPT_REGISTRY_FILE": str(registry.resolve()),
                "SUBMERGE_PD_EXPECTED_PROMPT_TOKENS": expected_env,
                "SUBMERGE_PD_POSITION_ROWS": "3" if submerge_architecture(
                    protocol["model"]).endswith("ConditionalGeneration") else "1",
                "SUBMERGE_SHADOW_OUT": str((role_out / "shadow").resolve()),
                "SUBMERGE_SHADOW_ARMED_FILE": str((role_out / "armed.flag").resolve()),
                "SUBMERGE_PD_TRANSFER_AUDIT": str((role_out / "transfer_groups.jsonl").resolve()),
            })
            if protocol.get("cohort_eta_by_layer") is not None:
                env["SUBMERGE_COHORT_ETA_BY_LAYER"] = json.dumps(protocol["cohort_eta_by_layer"])
            if protocol.get("cohort_alignment") is not None:
                env["SUBMERGE_COHORT_ALIGNMENT"] = protocol["cohort_alignment"]
            if protocol.get("max_packed_payload_bytes") is not None:
                env["SUBMERGE_PD_MAX_PAYLOAD_BYTES"] = str(protocol["max_packed_payload_bytes"])
            if native_pair:
                for key in list(env):
                    if key.startswith("SUBMERGE_"):
                        env.pop(key)
            if role == "producer" and not native_pair:
                env["SUBMERGE_PD_COHORT_EXPORT_DIR"] = str((role_out / "export").resolve())
            elif not native_pair:
                env["SUBMERGE_PD_IMPORT_FILE"] = str((role_out / "import" / "state.pdstate").resolve())
            if not native_pair:
                Path(env["SUBMERGE_SHADOW_ARMED_FILE"]).unlink(missing_ok=True)
            command = server_command(protocol, role)
            (role_out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            with (role_out / "server.log").open("w") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, preexec_fn=os.setsid)
            processes[role] = process
            monitors[role] = ProcessTreeMemoryMonitor(process.pid)
            monitors[role].start()
            _wait_health(protocol[f"{role}_port"], process, protocol["startup_timeout_s"])
            if not native_pair:
                Path(env["SUBMERGE_SHADOW_ARMED_FILE"]).touch()
            result[f"{role}_healthy"] = True
            if role == "producer" and _query_gpu_memory_mib() > protocol["max_memory_before_peer_mib"]:
                raise RuntimeError("producer leaves insufficient consumer headroom")
        prefill_records = []
        for index, prompt in enumerate(prompts):
            payload = {"model": protocol["model"],
                "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
                "max_tokens": 1, "ignore_eos": True, "return_token_ids": True,
                "kv_transfer_params": {"do_remote_decode": True}}
            response = _post_json(protocol["producer_port"], payload)
            actual_ids = find_field(response, "prompt_token_ids")
            expected_counts = expected_prompt_counts(protocol)
            if not isinstance(actual_ids, list) or len(actual_ids) != expected_counts[index]:
                raise ValueError("producer response prompt length differs from frozen workload")
            (out / f"prefill_response_{index}.json").write_text(json.dumps(response, indent=2) + "\n")
            prefill_records.append(response)
        if protocol["representation"] == "native_full_kv_pair":
            payload = b""
            result["packed_cohort_state"] = None
            result["compressed_control_channel"] = {"payload_bytes": 0,
                "accounting_rule": "native pair has no compressed control payload"}
        else:
            payload = _post_binary(protocol["producer_port"], b"", "/_pd/compressed/export")
            (out / "packed_cohort_payload.bin").write_bytes(payload)
            from submerge.eval.pd_cohort_state import unpack_cohort_bundle
            bundle_header, bundle_layers = unpack_cohort_bundle(payload)
            result["packed_cohort_state"] = {
                "layers": bundle_header["layers"],
                "packed_tensor_bytes": sum(layer.stored_tensor_bytes()
                                           for layer in bundle_layers.values()),
                "logical_master_bytes": sum(layer.metadata["master_bytes"]
                                            for layer in bundle_layers.values()),
                "logical_member_bytes": sum(layer.metadata["member_bytes"]
                                            for layer in bundle_layers.values()),
                "logical_total_bytes": sum(layer.metadata["master_bytes"] + layer.metadata["member_bytes"]
                                           for layer in bundle_layers.values()),
                "member_full_key_cache_bytes_excluded": sum(
                    layer.metadata["member_full_key_cache_bytes_excluded"]
                    for layer in bundle_layers.values()),
                "original_runtime_dense_residual_bytes": sum(
                    layer.metadata["original_runtime_dense_residual_bytes"]
                    for layer in bundle_layers.values()),
                "basis_versions": {str(layer): packed.metadata["basis_version"]
                                   for layer, packed in bundle_layers.items()},
                "merged_member_layers": sorted(layer for layer, packed in bundle_layers.items()
                    if packed.metadata["layer_mode"] == "shared_key_subspace"),
                "fallback_layers": sorted(layer for layer, packed in bundle_layers.items()
                    if packed.metadata["layer_mode"] == "independent_svd_fallback"),
                "merge_policy": bundle_header["merge_policy"],
            }
            receipt = json.loads(_post_binary(protocol["consumer_port"], payload,
                                              "/_pd/compressed/import"))
            result["compressed_control_channel"] = {"payload_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(), "consumer_receipt": receipt,
                "accounting_rule": "one packed cohort payload added once to both NIXL GDN transfers"}
        records = []
        for index, (prompt, prefill) in enumerate(zip(prompts, prefill_records)):
            transfer = decode_transfer_params(prefill)
            record = _stream_request(protocol["consumer_port"], protocol["model"], prompt,
                protocol["max_tokens"], f"remote_decode_{index}", ignore_eos=True,
                return_token_ids=True, kv_transfer_params=transfer)
            (out / f"decode_record_{index}.json").write_text(json.dumps(record, indent=2) + "\n")
            if record["status"] != "ok":
                raise RuntimeError(f"cohort decode failed: {record.get('error')}")
            records.append(record)
        reference_rows = [json.loads(line) for line in
            Path(protocol["aggregate_records"]).read_text().splitlines() if line.strip()]
        output_matches = []
        output_agreements = []
        reference_indices = protocol.get("aggregate_request_indices", [0, 1])
        for index, record in enumerate(records):
            reference = next(row for row in reference_rows
                             if row["request_id"] == f"measurement_00_{reference_indices[index]:03d}")
            expected_ids = reference["output_token_ids"]
            actual_ids = record["output_token_ids"]
            output_matches.append(actual_ids == expected_ids)
            output_agreements.append(sum(a == b for a, b in zip(actual_ids, expected_ids))
                                     / max(len(actual_ids), len(expected_ids), 1))
        result["native_output_match"] = output_matches
        result["native_output_agreement"] = output_agreements
        result["decode_output_token_ids"] = [row["output_token_ids"] for row in records]
        nixl_bytes = 0
        for role, port in (("producer", protocol["producer_port"]),
                           ("consumer", protocol["consumer_port"])):
            metrics = _read_metrics(port)
            (out / role / "metrics.prom").write_text(metrics)
            result[f"{role}_nixl_transfer"] = nixl_transfer_summary(metrics)
            result[f"{role}_cache_config"] = cache_config_summary(metrics)
            result[f"{role}_prefix_cache"] = prefix_cache_summary(metrics)
        nixl_bytes = result["consumer_nixl_transfer"]["bytes_transferred"]
        result["total_pd_payload_bytes"] = nixl_bytes + len(payload)
        result["packed_cohort_consumer_audit"] = None if native_pair else cohort_audit(
            out, require_merged=protocol.get("expect_merged_layers", True),
            require_fallback=protocol.get("require_fallback_layers", True))
        before = _query_gpu_memory_mib()
        result["producer_stopped"] = _stop(processes["producer"])
        after = _query_gpu_memory_mib()
        result["producer_exit"] = {"gpu_before_mib": before,
            "gpu_after_consumer_only_mib": after, "whole_card_reduction_mib": before - after,
            "released_producer_kv_pool_bytes": protocol["kv_cache_memory_bytes"],
            "includes_model_process_release": True}
        result["physical_kv_pool_release_observed"] = after < before
        result["checks"] = {"producer_healthy": True, "consumer_healthy": True,
            "native_output_match": all(output_matches),
            "packed_consumer": native_pair or result["packed_cohort_consumer_audit"]["status"] ==
                "packed_cohort_consumer_pass",
            "positive_nixl_gdn_transfer": nixl_bytes > 0,
            "producer_exit_release": result["physical_kv_pool_release_observed"]}
        result["status"] = pass_status if all(result["checks"].values()) else fail_status
    except Exception as exc:
        result.update({"status": fail_status,
                       "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        for role in ("consumer", "producer"):
            result[f"{role}_stopped"] = _stop(processes[role])
            if monitors.get(role) is not None:
                result[f"{role}_host_rss"] = monitors[role].stop()
        result.update(gpu_monitor.stop())
        result["gpu_memory_after_mib"] = _query_gpu_memory_mib()
        if (result.get("gpu_memory_used_mib_max") or 0) > protocol["memory_warning_threshold_mib"] \
                or result["gpu_memory_after_mib"] > 64:
            result["status"] = fail_status
        (out / "run_state.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != pass_status:
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    run(Path(args.protocol), Path(args.out_dir))


if __name__ == "__main__":
    main()
