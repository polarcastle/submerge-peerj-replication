import json
from types import SimpleNamespace

import torch

from submerge.compress.accounting import merged_svd_breakdown
from submerge.compress.svd_compressor import SVDCompressor
from submerge.eval.pd_cohort_state import (PackedCohortCompressor, PackedCohortLayer,
    bundle_cohort_layers, pack_cohort_layer, unpack_cohort_bundle,
    write_producer_cohort_layer)
from submerge.eval.pd_compressed_state import install_consumer_payload
from submerge.eval.vllm_request_state import (RequestStateStore,
                                               request_state_bytes_breakdown)
from submerge.serving.schema import token_ids_sha256
from submerge.merge.merger import merge_member


def identity(request_id, tokens=3):
    registration = SimpleNamespace(envelope=SimpleNamespace(request_id=request_id,
                                       prompt_token_ids=tuple(range(tokens))),
                                   cohort_id="cohort-a", merge_policy="principal_angle",
                                   plan_sha256=None)
    return SimpleNamespace(registration=registration)


def test_packed_cohort_excludes_full_member_key_cache_and_dense_zero_rows(tmp_path, monkeypatch):
    torch.manual_seed(13)
    heads, tokens, dim = 2, 6, 8
    master_compressor = SVDCompressor(3, heads, dim, 2, 3)
    member_compressor = SVDCompressor(3, heads, dim, 2, 3)
    master_compressor.compress_prefill(torch.randn(heads, tokens, dim).bfloat16(),
                                       torch.randn(heads, tokens, dim).bfloat16())
    member_compressor.compress_prefill(torch.randn(heads, tokens, dim).bfloat16(),
                                       torch.randn(heads, tokens, dim).bfloat16())
    breakdown = {}
    member_bytes = merge_member(master_compressor, member_compressor, 0.34,
                                basis_transition=True, breakdown=breakdown)
    master = SimpleNamespace(compressor=master_compressor, identity=identity("master", tokens))
    member = SimpleNamespace(compressor=member_compressor, identity=identity("member", tokens),
                             role="cohort_member", basis_version=1,
                             accounting_bytes=member_bytes,
                             merge_report={"bytes_breakdown": merged_svd_breakdown(breakdown),
                                           "merge_policy": "principal_angle", "plan_sha256": None})
    expected = member_compressor.reconstruct()
    payload = pack_cohort_layer(master, member, layer_idx=3)
    packed = PackedCohortLayer.from_bytes(payload)
    actual = packed.reconstruct_member()
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert "member_z_k" not in packed.tensors
    assert packed.tensors["residual_values"].shape[1] == \
        packed.metadata["residual_rows"]
    assert packed.stored_tensor_bytes() <= len(payload)
    assert packed.metadata["member_id"] == "member"
    write_producer_cohort_layer(str(tmp_path), master, member, layer_idx=3)
    bundle = bundle_cohort_layers(str(tmp_path), expected_prompt_tokens=tokens + 1)
    bundle_metadata, bundle_layers = unpack_cohort_bundle(bundle)
    assert bundle_metadata["trailing_tokens_on_consumer"] == 1
    assert torch.equal(bundle_layers[3].reconstruct_member()[0], expected[0])
    destination = tmp_path / "import.pdstate"
    install_consumer_payload(str(destination), bundle)
    monkeypatch.setenv("SUBMERGE_PD_IMPORT_FILE", str(destination))
    store = RequestStateStore(3, heads, dim, rK=2, rV=3, retain_reference=False)
    imported_master = store.begin_remote_packed_cohort(4, torch.tensor([tokens]))
    imported_member = store.begin_remote_packed_cohort(5, torch.tensor([tokens]))
    assert imported_master.role == "cohort_master"
    assert imported_member.role == "cohort_member"
    assert store.prefill_count == 0 and store.remote_import_count == 2
    assert torch.equal(imported_member.compressor.reconstruct()[0], expected[0])
    assert sum(request_state_bytes_breakdown(imported_member).values()) == member_bytes
    packed_compressor = PackedCohortCompressor(packed, layer_idx=3,
        num_kv_heads=heads, head_dim=dim, member_bytes=member_bytes)
    new_key = torch.randn(heads, 1, dim).bfloat16()
    new_value = torch.randn(heads, 1, dim).bfloat16()
    member_compressor.update_decode(new_key, new_value)
    packed_compressor.update_decode(new_key, new_value)
    expected_next = member_compressor.reconstruct()
    actual_next = packed_compressor.reconstruct()
    assert torch.equal(actual_next[0], expected_next[0])
    assert torch.equal(actual_next[1], expected_next[1])
    assert packed_compressor.n_tokens == tokens + 1


def test_packed_cohort_preserves_independent_fallback_layers(tmp_path, monkeypatch):
    torch.manual_seed(17)
    heads, tokens, dim = 2, 3, 8
    compressors = []
    for _ in range(2):
        compressor = SVDCompressor(7, heads, dim, 2, 3)
        compressor.compress_prefill(torch.randn(heads, tokens, dim).bfloat16(),
                                    torch.randn(heads, tokens, dim).bfloat16())
        compressors.append(compressor)
    master = SimpleNamespace(compressor=compressors[0], identity=identity("master"))
    member = SimpleNamespace(compressor=compressors[1], identity=identity("member"),
        role="independent_svd", basis_version=2,
        merge_report={"merged": False, "reason": "below_tau"})
    expected = compressors[1].reconstruct()
    write_producer_cohort_layer(str(tmp_path), master, member, layer_idx=7)
    bundle = bundle_cohort_layers(str(tmp_path), expected_prompt_tokens=4)
    header, layers = unpack_cohort_bundle(bundle)
    assert layers[7].metadata["layer_mode"] == "independent_svd_fallback"
    assert torch.equal(layers[7].reconstruct_member()[0], expected[0])
    destination = tmp_path / "fallback.pdstate"
    install_consumer_payload(str(destination), bundle)
    monkeypatch.setenv("SUBMERGE_PD_IMPORT_FILE", str(destination))
    store = RequestStateStore(7, heads, dim, rK=2, rV=3, retain_reference=False)
    master_state = store.begin_remote_packed_cohort(2, torch.tensor([3]))
    member_state = store.begin_remote_packed_cohort(3, torch.tensor([3]))
    assert master_state.role == "independent_svd"
    assert member_state.role == "independent_svd"
    assert member_state.merge_report["reason"] == "below_tau"
    assert torch.equal(member_state.compressor.reconstruct()[0], expected[0])
    member_state = store.append_decode(3, torch.randn(1, heads, dim).bfloat16(),
        torch.randn(1, heads, dim).bfloat16(), torch.tensor([3]))
    assert sum(request_state_bytes_breakdown(member_state).values()) == \
        member_state.logical_bytes
    assert store.prefill_count == 0


def test_cohort_consumer_audit_requires_merged_and_fallback_roles(tmp_path):
    from scripts.rev7_pd_packed_cohort_smoke import cohort_audit
    for layer in (3, 7, 11, 15, 19, 23, 27, 31):
        for role_index in range(2):
            merged = layer in (3, 7)
            role = ("cohort_master" if role_index == 0 else "cohort_member") if merged \
                else "independent_svd"
            record = {"reference_storage_not_freed": False,
                      "attention_uses_compressed_reconstruction": True,
                      "layer": {"layer_idx": layer, "role": role,
                                "remote_state_imported": True, "prefill_count": 0,
                                "dense_reference_bytes": 0}}
            directory = tmp_path / "consumer" / "shadow" / f"block_{role_index}_generation_1"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"layer_{layer}.json").write_text(json.dumps(record))
    result = cohort_audit(tmp_path)
    assert result["status"] == "packed_cohort_consumer_pass"
    assert result["merged_member_layers"] == [3, 7]
    assert result["fallback_layers"] == [11, 15, 19, 23, 27, 31]
    for path in (tmp_path / "consumer" / "shadow").glob("block_*/layer_*.json"):
        record = json.loads(path.read_text())
        record["layer"]["role"] = "independent_svd"
        path.write_text(json.dumps(record))
    independent = cohort_audit(tmp_path, require_merged=False)
    assert independent["status"] == "packed_cohort_consumer_pass"
    assert independent["merged_member_layers"] == []


def test_frozen_plan_binds_layer_mask_plan_hash_and_validation_prompts(tmp_path, monkeypatch):
    import hashlib
    import transformers
    from scripts.rev7_pd_packed_cohort_smoke import write_registry
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer_config.json").write_text("{}")
    (model / "config.json").write_text(json.dumps({"text_config": {"rope_parameters": {}}}))
    plan = {"layer_mask": [[3, True], [7, False]],
            "validation_prompt_hashes": [token_ids_sha256([1, 2, 3]),
                                         token_ids_sha256([5, 6, 7])]}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    protocol = {"model": str(model), "expected_prompt_tokens": 4,
                "registry_merge_policy": "frozen_rc_psm", "frozen_plan": str(plan_path)}
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda path: SimpleNamespace(chat_template="template"))
    sequences = iter([[1, 2, 3, 4], [5, 6, 7, 8]])
    import scripts.rev7_pd_packed_cohort_smoke as driver
    monkeypatch.setattr(driver, "token_ids", lambda tokenizer, prompt: next(sequences))
    registry_path = tmp_path / "registry.json"
    write_registry(protocol, ["a", "b"], registry_path)
    registry = json.loads(registry_path.read_text())
    assert registry["registrations"][0]["layer_mask"] == [[3, True], [7, False]]
    assert registry["registrations"][0]["plan_sha256"] == hashlib.sha256(
        plan_path.read_bytes()).hexdigest()
    plan["validation_prompt_hashes"][0] = "0" * 64
    plan_path.write_text(json.dumps(plan))
    sequences = iter([[1, 2, 3, 4], [5, 6, 7, 8]])
    monkeypatch.setattr(driver, "token_ids", lambda tokenizer, prompt: next(sequences))
    try:
        write_registry(protocol, ["a", "b"], tmp_path / "wrong.json")
    except ValueError as exc:
        assert "validation prompts" in str(exc)
    else:
        raise AssertionError("frozen plan accepted different validation prompts")


def test_packed_remote_import_separates_request_ids_when_block_is_reused(tmp_path, monkeypatch):
    torch.manual_seed(29)
    heads, tokens, dim = 2, 3, 8
    states = []
    for _ in range(2):
        compressor = SVDCompressor(3, heads, dim, 2, 3)
        compressor.compress_prefill(torch.randn(heads, tokens, dim).bfloat16(),
                                    torch.randn(heads, tokens, dim).bfloat16())
        states.append(compressor)
    master = SimpleNamespace(compressor=states[0], identity=identity("master", tokens))
    member = SimpleNamespace(compressor=states[1], identity=identity("member", tokens),
        role="independent_svd", basis_version=2,
        merge_report={"merged": False, "reason": "test"})
    destination = tmp_path / "import.pdstate"
    install_consumer_payload(str(destination), bundle_cohort_layers(
        write_producer_cohort_layer(str(tmp_path), master, member, layer_idx=3) or str(tmp_path), 4))
    monkeypatch.setenv("SUBMERGE_PD_IMPORT_FILE", str(destination))
    monkeypatch.setenv("SUBMERGE_PD_PACKED_COHORT", "1")
    store = RequestStateStore(3, heads, dim, rK=2, rV=3, retain_reference=False)
    key = torch.randn(1, heads, dim).bfloat16()
    value = torch.randn(1, heads, dim).bfloat16()
    first = store.append_decode(4, key, value, torch.tensor([tokens]), request_key="first")
    second = store.append_decode(4, key, value, torch.tensor([tokens]), request_key="second")
    assert store.remote_import_count == 2
    assert first.identity.block_id != second.identity.block_id
    assert len(store.active_states()) == 2
    assert store.get(first.identity.block_id, request_key="first") is first
    assert store.get(second.identity.block_id, request_key="second") is second
