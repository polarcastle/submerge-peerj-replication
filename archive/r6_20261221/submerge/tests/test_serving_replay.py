import json
import subprocess
import sys
from pathlib import Path

from submerge.serving.replay import TraceReplayAnalyzer
from submerge.serving.schema import ContextChunk, PromptEnvelope


def request(request_id, tokens, chunks=(), *, tenant="a", question=None):
    return PromptEnvelope(
        request_id=request_id, tenant_id=tenant, system_scope_id="s", model_key="m",
        tokenizer_hash="t", chat_template_hash="c", prompt_token_ids=tuple(tokens),
        context_chunks=tuple(ContextChunk(f"c{i}", tuple(x), embedding=e)
                             for i, (x, e) in enumerate(chunks)),
        question_embedding=question)


def test_trace_replay_separates_reuse_mechanisms_and_tenants():
    base = request("base", [1, 2, 3, 4, 5, 6],
                   [([10, 11, 12, 13], (1.0, 0.0))], question=(1.0, 0.0))
    duplicate = request("duplicate", [1, 2, 3, 4, 5, 6])
    prefix = request("prefix", [1, 2, 3, 4, 7, 8])
    chunk = request("chunk", [20, 21, 22, 23], [([10, 11, 12, 13], None)])
    near = request("near", [30, 31, 32, 33], [([10, 11, 14, 15], None)], question=(0.0, 1.0))
    semantic = request("semantic", [40, 41, 42, 43], [([90, 91], None)], question=(1.0, 0.0))
    none = request("none", [50, 51, 52, 53], [([98, 99], None)], question=(-1.0, 0.0))
    isolated = request("isolated", [1, 2, 3, 4, 5, 6], tenant="b")

    analyzer = TraceReplayAnalyzer(block_size=4, shingle_width=2, shingle_step=1,
                                   content_overlap_threshold=0.1,
                                   context_similarity_threshold=0.85,
                                   question_similarity_threshold=0.9)
    summary, rows = analyzer.analyze([base, duplicate, prefix, chunk, near, semantic, none, isolated])
    categories = {x.request_id: x.category for x in rows}
    assert categories == {
        "base": "no_reuse", "duplicate": "full_duplicate", "prefix": "exact_prefix",
        "chunk": "chunk_reuse", "near": "submerge_candidate", "semantic": "semantic_only",
        "none": "no_reuse", "isolated": "no_reuse",
    }
    assert summary["n_requests"] == 8
    assert summary["reusable_prefix_tokens"] == 10
    assert summary["status"] == "offline_unbounded_history_upper_bound"
    assert all(x.request_id != "base" or x.reusable_prefix_tokens == 0 for x in rows)


def test_trace_replay_cli_end_to_end(tmp_path):
    records = [request("a", [1, 2, 3, 4]), request("b", [1, 2, 3, 4])]
    source = tmp_path / "trace.jsonl"
    source.write_text("\n".join(json.dumps(x.to_dict()) for x in records) + "\n")
    out = tmp_path / "out"
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, str(root / "scripts/serving_replay.py"),
                    "--input", str(source), "--out_dir", str(out), "--block_size", "4"],
                   cwd=root, check=True, capture_output=True, text=True)
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(x) for x in (out / "requests.jsonl").read_text().splitlines()]
    assert summary["category_counts"] == {"full_duplicate": 1, "no_reuse": 1}
    assert rows[1]["reusable_prefix_tokens"] == 4
    assert "prompt_token_ids" in source.read_text()
    assert "prompt_token_ids" not in (out / "requests.jsonl").read_text()
