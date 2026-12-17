import json

import pytest

from scripts.rev7_e15_matrix import main as matrix_main
from submerge.eval.output_agreement import output_agreement, read_decode_records


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        words = {97: "alpha", 98: "beta", 99: "gamma"}
        return " ".join(words.get(token, "") for token in ids).strip()


def _decode(request_id, ids):
    return {"sample_id": request_id, "phase": "decode", "gen_len": len(ids), "output_ids": ids}


def test_output_agreement_distinguishes_exact_and_token_f1(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps({"phase": "prefill", "request_id": "ignored"}) + "\n"
                    + json.dumps(_decode("a", [97, 32, 98, 248044, 1])) + "\n")
    reference = [_decode("a", [97, 32, 98, 248044, 2]), _decode("b", [97, 32, 99])]
    predicted = read_decode_records(path) + [_decode("b", [97, 32, 98])]
    result = output_agreement(predicted, reference, FakeTokenizer())
    assert result["token_f1_mean"] == 0.75
    assert result["token_f1_min"] == 0.5
    assert result["exact_match_rate"] == 0.5
    assert result["goodput_evaluated"] is False


def test_output_agreement_rejects_missing_duplicate_or_misaligned_lengths():
    with pytest.raises(ValueError, match="different decode request sets"):
        output_agreement([_decode("a", [97])], [_decode("b", [97])], FakeTokenizer())
    with pytest.raises(ValueError, match="duplicate decode"):
        output_agreement([_decode("a", [97]), _decode("a", [97])],
                         [_decode("a", [97])], FakeTokenizer())
    with pytest.raises(ValueError, match="decode lengths"):
        output_agreement([_decode("a", [97])], [_decode("a", [97, 98])], FakeTokenizer())


def _write_arm(root, arm, output_ids, decode_tokens=2):
    directory = root / arm
    directory.mkdir()
    (directory / "summary.json").write_text(json.dumps({
        "status": "prototype_concurrency_complete", "wall_ms": 1000,
        "throughput_completed_sequences_per_s": 1.0, "cache_assembly_ms_mean": 10.0,
        "result": {"peak_mem_mib": 1000, "logical_bytes": 100, "tpot_ms": 20,
                   "resident_sequences": 1, "decode_skipped": False},
    }))
    manifest = {"cohort_request_ids": [["a"]], "model": "fake", "dataset": "frozen", "split": "development",
                "rank_table_sha256": None if arm == "fullkv" else "table",
                "group_size": 2, "max_tokens": 512, "decode_tokens": decode_tokens,
                "micro_batch": 2, "kv_budget_gib": 6.5}
    (directory / "run_manifest.json").write_text(json.dumps(manifest))
    (directory / "records.jsonl").write_text(json.dumps(_decode("a", output_ids)) + "\n")


def test_e15_matrix_reports_quality_and_rejects_protocol_mismatch(tmp_path, monkeypatch):
    _write_arm(tmp_path, "fullkv", [97, 98])
    _write_arm(tmp_path, "svd_only", [97, 99])
    _write_arm(tmp_path, "rev6_static", [97, 99])
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: FakeTokenizer())
    args = ["rev7_e15_matrix.py", "--model", "unused", "--out", str(tmp_path / "matrix.json")]
    for arm in ("fullkv", "svd_only", "rev6_static"):
        args += ["--summary", f"{arm}={tmp_path / arm / 'summary.json'}"]
    monkeypatch.setattr("sys.argv", args)
    matrix_main()
    matrix = json.loads((tmp_path / "matrix.json").read_text())
    assert matrix["arms"]["fullkv"]["quality_vs_fullkv"]["token_f1_mean"] == 1.0
    assert matrix["arms"]["svd_only"]["quality_vs_fullkv"]["token_f1_mean"] == 0.5
    assert matrix["arms"]["rev6_static"]["quality_merge_induced_vs_svd_only"]["exact_match_rate"] == 1.0
    assert matrix["goodput_evaluated"] is False
    assert "16-token" not in matrix["quality_scope"]

    manifest_path = tmp_path / "svd_only" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["micro_batch"] = 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="micro_batch"):
        matrix_main()
    manifest["micro_batch"] = 2
    manifest["rank_table_sha256"] = "different"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="rank_table_sha256"):
        matrix_main()


def test_load_model_uses_device_map_only_with_cuda(monkeypatch):
    import torch
    from submerge.eval import harness

    calls = []

    class FakeModel:
        def eval(self):
            calls.append("eval")

    monkeypatch.setattr(harness.AutoTokenizer, "from_pretrained", lambda _: "tokenizer")
    monkeypatch.setattr(harness.AutoModelForCausalLM, "from_pretrained",
                        lambda _, **kwargs: calls.append(kwargs) or FakeModel())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, tokenizer = harness.load_model("unused")
    assert tokenizer == "tokenizer"
    assert "device_map" not in calls[0]
    assert calls[-1] == "eval"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    harness.load_model("unused")
    assert calls[2]["device_map"] == "cuda"


def test_concurrency_decode_logs_keep_group_for_each_member(tmp_path):
    from submerge.eval.cohort_harness import CohortHarness, GroupResult, MemberState

    harness = CohortHarness(None, None, out_jsonl=str(tmp_path / "records.jsonl"))
    groups = []
    states = []
    for index in range(2):
        state = MemberState(request={"request_id": f"r{index}", "cohort_id": f"g{index}",
                                     "member_idx": 0, "question_text": "q"},
                            member_idx=0, input_len=8, next_token=10)
        groups.append(GroupResult(cohort_id=f"g{index}", m=1, eta=0.15, master_idx=0,
                                  members=[state], group_total_bytes=0, group_total_tokens=0))
        states.append(state)
    batches = []

    def fake_decode(chunk, n_steps, stop_at_eos, include_prefill_token):
        batches.append(len(chunk))
        return [{"request_id": str(state.request["request_id"]), "member_idx": 0,
                 "gen_len": 1, "output_ids": [11], "tpot_ms": 2.0,
                 "decode_micro_batch": len(chunk), "reconstruct_overhead_ms": 1.0,
                 "peak_mem_mib": None} for state in chunk]

    harness._decode_microbatch = fake_decode
    harness._member_record = lambda state, cohort_id, m, eta, master: {
        "request_id": state.request["request_id"], "cohort_id": cohort_id,
        "member_idx": state.member_idx, "group_size_m": m, "eta": eta,
    }
    harness._decode_members(states, 1, micro_batch=2, stop_at_eos=False, groups=groups)
    records = read_decode_records(tmp_path / "records.jsonl")
    assert batches == [2]
    assert [(r["cohort_id"], r["request_id"]) for r in records] == [("g0", "r0"), ("g1", "r1")]
    assert all(r["output_ids"] == [11] and r["gen_len"] == 1 for r in records)
