#!/usr/bin/env python
"""E22 强基线核心：token 级 LSH 匹配（SemShareKV 式）与高偏差重算（DHD 式）。

本脚本只实现**判据与选择逻辑**（纯 Python，可无 GPU 自检）：
  1) 把参考请求与当前请求切成 token shingle，用 MinHash 签名；
  2) 按 band 做 LSH 粗筛，得到候选；
  3) 对候选做逐 token 对齐，返回可复用的参考位置与需要重算的位置；
  4) `select_recompute`：按逐 token 偏差分 + sink/window 预算选重算位置；
  5) 输出 byte/质量记账所需的 reuse_tokens / recompute_tokens。

模型侧（真正复用 KV）复用 `rev7_prefix_oracle.py` 的缓存接口；本文件不重复实现
前向，避免两套口径漂移。

纪律：
  - LSH 只负责召回；是否复用必须由调用方按对齐结果决定；
  - 不做"整段搬运"，只允许逐 token 对齐后的位置复用；
  - 质量差异必须以同负载 FullKV 为参照，不能只报加速。

用法：
  python scripts/rev7_baseline_compare.py --self_test
  python scripts/rev7_baseline_compare.py \
    --pairs results_rev7/hardmerge/pairs.jsonl \
    --out results_rev7/e22_baselines --bands 16 --rows 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def shingles(tokens: list[int], width: int) -> list[bytes]:
    if width < 1:
        raise ValueError("width must be positive")
    if not tokens:
        return []
    if len(tokens) <= width:
        return [hashlib.blake2b(json.dumps(tokens).encode(), digest_size=8).digest()]
    return [hashlib.blake2b(json.dumps(tokens[i:i + width]).encode(), digest_size=8).digest()
            for i in range(len(tokens) - width + 1)]


def minhash(shingle_hashes: list[bytes], rows: int, seed: int = 42) -> tuple[int, ...]:
    """返回 rows 个最小值（相当于一个 MinHash 签名）。"""
    if rows < 1:
        raise ValueError("rows must be positive")
    if not shingle_hashes:
        return tuple([2 ** 64 - 1] * rows)
    sig = []
    for r in range(rows):
        base = int.from_bytes(hashlib.blake2b(f"{seed}:{r}".encode(), digest_size=8).digest(), "big")
        sig.append(min((int.from_bytes(h, "big") ^ base) % (2 ** 63 - 1)
                       for h in shingle_hashes))
    return tuple(sig)


def bands(signature: tuple[int, ...], bands_count: int) -> list[tuple[int, tuple[int, ...]]]:
    if bands_count < 1 or len(signature) % bands_count:
        raise ValueError("bands must divide signature length")
    size = len(signature) // bands_count
    return [(b, signature[b * size:(b + 1) * size]) for b in range(bands_count)]


def lsh_candidates(signatures: dict[str, tuple[int, ...]], bands_count: int) -> dict[str, set[str]]:
    """返回 request_id -> 候选 request_id 集合（同 band 同桶即候选）。"""
    buckets: dict[tuple[int, tuple[int, ...]], set[str]] = {}
    for rid, sig in signatures.items():
        for band in bands(sig, bands_count):
            buckets.setdefault(band, set()).add(rid)
    out: dict[str, set[str]] = {rid: set() for rid in signatures}
    for members in buckets.values():
        if len(members) < 2:
            continue
        for rid in members:
            out[rid].update(members - {rid})
    return out


def align_and_select(ref: list[int], cur: list[int], width: int,
                     min_run: int = 1, max_shift: int | None = None) -> dict:
    """逐 token 对齐：返回可复用位置与需重算位置（保守：只接受连续等长匹配段）。

    max_shift：允许的匹配位置偏移 |i-p|。RoPE 模型上，位置不同的 token KV **不能**
    直接复用（需位置重映射或重算），因此：
      max_shift=None  文本层面的可匹配率（上界，不能直接当作 KV 复用率）
      max_shift=0     同位置匹配率，对应前缀缓存/同位置重叠真正可白拿的部分
    """
    if width < 1 or min_run < 1:
        raise ValueError("width/min_run must be positive")
    ref_index: dict[bytes, list[int]] = {}
    for i in range(max(0, len(ref) - width + 1)):
        h = hashlib.blake2b(json.dumps(ref[i:i + width]).encode(), digest_size=8).digest()
        ref_index.setdefault(h, []).append(i)
    reuse: list[int] = []
    i = 0
    while i <= len(cur) - width:
        h = hashlib.blake2b(json.dumps(cur[i:i + width]).encode(), digest_size=8).digest()
        positions = ref_index.get(h)
        if not positions:
            i += 1
            continue
        best = 0
        for p in positions:
            if max_shift is not None and abs(i - p) > max_shift:
                continue
            run = 0
            while (i + run < len(cur) and p + run < len(ref)
                   and cur[i + run] == ref[p + run]):
                run += 1
            best = max(best, run)
        if best >= min_run:
            reuse.extend(range(i, i + best))
            i += best
        else:
            i += 1
    reuse_set = set(reuse)
    recompute = [i for i in range(len(cur)) if i not in reuse_set]
    return {
        "reuse_positions": sorted(reuse_set),
        "recompute_positions": recompute,
        "reuse_tokens": len(reuse_set),
        "recompute_tokens": len(recompute),
        "reuse_fraction": len(reuse_set) / len(cur) if cur else 0.0,
    }


def chunk_aligned_reuse(ref_chunks: list[list[int]], cur_chunks: list[list[int]],
                        boundary: int = 8, min_chunk: int = 8) -> dict:
    """CacheBlend 式片段复用：相同 chunk 可落在任意位置，拼接边界需重算。

    - 以 chunk 的 token 内容为键匹配（不要求位置相同）；
    - 匹配到的 chunk 内部可复用，但**前 `boundary` 个与后 `boundary` 个 token**
      标记为重算（模拟 cacheblend 对跨 chunk 注意力的修补）；
    - 短于 `min_chunk` 的 chunk 一律不复用（避免碎片化收益为负）。
    返回当前序列坐标系下的位置集合与字节/计算记账所需的计数。
    """
    if boundary < 0 or min_chunk < 1:
        raise ValueError("boundary >= 0 and min_chunk >= 1")
    key = lambda toks: hashlib.blake2b(
        json.dumps(list(toks)).encode(), digest_size=8).hexdigest()
    ref_index: dict[str, list[int]] = {}
    for chunk in ref_chunks:
        ref_index.setdefault(key(chunk), []).append(len(chunk))

    reuse, recompute, matched = [], [], []
    offset = 0
    for chunk in cur_chunks:
        n = len(chunk)
        spans = [offset, offset + n]
        hit = ref_index.get(key(chunk))
        if hit and n >= min_chunk and n in hit:
            matched.append({"offset": offset, "length": n})
            for i in range(n):
                if i < boundary or i >= n - boundary:
                    recompute.append(offset + i)
                else:
                    reuse.append(offset + i)
        else:
            recompute.extend(range(offset, offset + n))
        offset += n
    total = offset
    return {
        "reuse_positions": reuse,
        "recompute_positions": sorted(set(recompute) | set(
            p for p in range(total) if p not in set(reuse))),
        "reuse_tokens": len(reuse),
        "recompute_tokens": total - len(reuse),
        "reuse_fraction": len(reuse) / total if total else 0.0,
        "matched_chunks": matched,
        "n_chunks": len(cur_chunks),
        "total_tokens": total,
        "boundary": boundary,
    }


def select_recompute(deviation: list[float], budget_frac: float,
                     sink: int = 4, window: int = 64) -> dict:
    """KVShare/DHD 式选择：sink + 最近窗口必重算，其余按偏差从高到低补足预算。

    deviation 为逐 token 偏差分（越大越应重算）。返回位置列表与统计。
    与 `merge_member` 的残差选择口径一致（sink 4 + window 64 为项目默认）。
    """
    if not 0.0 <= budget_frac <= 1.0:
        raise ValueError("budget_frac must be in [0,1]")
    n = len(deviation)
    if n == 0:
        return {"recompute_positions": [], "recompute_tokens": 0,
                "recompute_fraction": 0.0, "budget": 0}
    if any(not math.isfinite(float(x)) for x in deviation):
        raise ValueError("deviation must be finite")
    fixed = set(range(min(sink, n))) | set(range(max(0, n - window), n))
    budget = max(len(fixed), int(round(budget_frac * n)))
    ranked = sorted(range(n), key=lambda i: (-float(deviation[i]), i))
    chosen = set(fixed)
    for i in ranked:
        if len(chosen) >= budget:
            break
        chosen.add(i)
    return {
        "recompute_positions": sorted(chosen),
        "recompute_tokens": len(chosen),
        "recompute_fraction": len(chosen) / n,
        "budget": budget,
        "n_fixed": len(fixed),
    }


def self_test() -> None:
    ref = list(range(200))
    cur = list(range(50, 150)) + list(range(500, 560))
    aligned = align_and_select(ref, cur, width=8)
    assert aligned["reuse_tokens"] == 100, aligned["reuse_tokens"]
    assert aligned["recompute_tokens"] == 60
    assert aligned["reuse_fraction"] == 100 / 160

    disjoint = align_and_select(ref, list(range(900, 960)), width=8)
    assert disjoint["reuse_tokens"] == 0
    assert disjoint["recompute_tokens"] == 60

    sig_a = minhash(shingles(ref, 4), rows=16, seed=1)
    sig_b = minhash(shingles(cur, 4), rows=16, seed=1)
    sig_c = minhash(shingles(list(range(900, 960)), 4), rows=16, seed=1)
    cands = lsh_candidates({"a": sig_a, "b": sig_b, "c": sig_c}, bands_count=8)
    assert "b" in cands["a"] and "a" in cands["b"], cands
    assert "c" not in cands["a"], cands

    short = align_and_select([], [1, 2, 3], width=4)
    assert short["reuse_tokens"] == 0 and short["recompute_tokens"] == 3

    # 高偏差重算：sink/window 必选，其余按分数补足预算
    dev = [0.1] * 100
    dev[50] = 9.0
    sel = select_recompute(dev, budget_frac=0.20, sink=4, window=10)
    assert sel["budget"] == 20, sel
    assert sel["recompute_tokens"] == 20
    assert 50 in sel["recompute_positions"]
    assert set(range(4)).issubset(sel["recompute_positions"])
    assert 50 not in select_recompute([0.1] * 100, 0.05, sink=0, window=0)["recompute_positions"]
    tight = select_recompute(dev, budget_frac=0.01, sink=4, window=10)
    assert tight["recompute_tokens"] == tight["n_fixed"] == 14
    assert select_recompute([], 0.2)["recompute_tokens"] == 0
    try:
        select_recompute([0.1], 1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("budget_frac > 1 must raise")
    _position_selftest()
    _chunk_selftest()
    print("self_test ok")


def _position_selftest() -> None:
    """任意位置匹配率与同位置匹配率必须可分：整体平移的序列同位置复用应显著更低。"""
    ref = list(range(200))
    same = list(range(200))
    any_pos = align_and_select(ref, same, width=8)
    same_pos = align_and_select(ref, same, width=8, max_shift=0)
    assert any_pos["reuse_fraction"] > 0.9
    assert abs(any_pos["reuse_fraction"] - same_pos["reuse_fraction"]) < 1e-9

    shifted = [999, 998, 997] + list(range(197))   # 前缀插入导致整体偏移
    a2 = align_and_select(ref, shifted, width=8)
    s2 = align_and_select(ref, shifted, width=8, max_shift=0)
    assert a2["reuse_fraction"] > 0.8, a2["reuse_fraction"]
    assert s2["reuse_fraction"] < 0.2, s2["reuse_fraction"]
    assert s2["reuse_fraction"] < a2["reuse_fraction"]


def _chunk_selftest() -> None:
    a = list(range(40))
    b = list(range(100, 140))
    c = list(range(200, 220))
    ref = [a, b]
    same = chunk_aligned_reuse(ref, [a, b], boundary=8)
    assert same["reuse_tokens"] == 2 * (40 - 16), same
    assert same["recompute_tokens"] == 2 * 16
    reordered = chunk_aligned_reuse(ref, [b, a], boundary=8)
    assert reordered["reuse_tokens"] == same["reuse_tokens"]
    assert reordered["matched_chunks"] == [{"offset": 0, "length": 40},
                                          {"offset": 40, "length": 40}]
    mixed = chunk_aligned_reuse(ref, [a, c, b], boundary=8)
    assert mixed["total_tokens"] == 100
    assert mixed["reuse_tokens"] == 2 * 24
    assert mixed["recompute_tokens"] == 100 - 48
    assert len(mixed["matched_chunks"]) == 2
    tiny = chunk_aligned_reuse([c], [list(c[:5])], boundary=1, min_chunk=8)
    assert tiny["reuse_tokens"] == 0
    assert tiny["recompute_tokens"] == 5
    assert chunk_aligned_reuse([], [], boundary=0)["reuse_tokens"] == 0


def summarize(pairs_path: Path, bands_count: int, rows: int, width: int) -> dict:
    """对 pairs.jsonl 计算 LSH 召回与对齐复用率（需 pairs 内带 token 序列）。"""
    rows_out = []
    for line in pairs_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        pair = json.loads(line)
        a = pair.get("tokens_a")
        b = pair.get("tokens_b")
        if not a or not b:
            continue
        sig_a = minhash(shingles(a, width), rows=rows)
        sig_b = minhash(shingles(b, width), rows=rows)
        cands = lsh_candidates({pair["request_id_a"]: sig_a, pair["request_id_b"]: sig_b},
                               bands_count=bands_count)
        recalled = pair["request_id_b"] in cands[pair["request_id_a"]]
        aligned = align_and_select(a, b, width=width) if recalled else None
        rows_out.append({"pair_id": pair["pair_id"], "pair_type": pair.get("pair_type"),
                         "lsh_recalled": recalled,
                         "reuse_fraction": aligned["reuse_fraction"] if aligned else 0.0,
                         "reuse_tokens": aligned["reuse_tokens"] if aligned else 0,
                         "recompute_tokens": (aligned["recompute_tokens"] if aligned else len(b))})
    if not rows_out:
        return {"status": "no_token_pairs",
                "note": "pairs.jsonl 未包含 tokens_a/tokens_b；需在构造负载时落盘 token 序列。"}
    return {
        "status": "measured",
        "n_pairs": len(rows_out),
        "lsh_recall": sum(r["lsh_recalled"] for r in rows_out) / len(rows_out),
        "mean_reuse_fraction": sum(r["reuse_fraction"] for r in rows_out) / len(rows_out),
        "mean_recompute_tokens": sum(r["recompute_tokens"] for r in rows_out) / len(rows_out),
        "parameters": {"bands": bands_count, "rows": rows, "shingle_width": width},
        "rows": rows_out,
    }


def proxy_tokens(text: str) -> list[int]:
    """无 tokenizer 时的代理 token 序列：词/标点切分后取稳定哈希。

    仅用于**选择器复用率**的离线对照；真实 E22 数字必须改用模型自带 tokenizer
    （`rev7_e20_workload` 的 prompt 在完整环境中先 encode 再落盘 token 序列）。
    """
    pieces = re.findall(r"\w+|[^\w\s]", text)
    return [int.from_bytes(hashlib.blake2b(p.encode("utf8"), digest_size=4).digest(), "big")
            for p in pieces]


def summarize_requests(requests_path: Path, bands_count: int, rows: int, width: int,
                       block: int = 16, tokenizer_path: str | None = None) -> dict:
    """直接消费 E20 负载：按 shared_with 配对，对比三类基线在不同变体上的可复用率。

    回答的问题：在"内容重叠但前缀不同"的请求上，LSH/对齐重算/片段融合各能复用多少？
    """
    encode = proxy_tokens
    tokenizer_name = "whitespace_hash_proxy"
    if tokenizer_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_path)
        encode = lambda text: list(tok(text, add_special_tokens=False)["input_ids"])
        tokenizer_name = tokenizer_path
    reqs = [json.loads(x) for x in requests_path.open(encoding="utf8") if x.strip()]
    by_id = {str(r.get("request_id") or r.get("id")): r for r in reqs}
    seen, out_rows = set(), []
    for r in reqs:
        other = r.get("shared_with")
        rid = str(r.get("request_id") or r.get("id"))
        if not other or other not in by_id:
            continue
        key = tuple(sorted((rid, other)))
        if key in seen:
            continue
        seen.add(key)
        a = encode(by_id[other]["prompt"])
        b = encode(r["prompt"])
        sig_a = minhash(shingles(a, width), rows=rows)
        sig_b = minhash(shingles(b, width), rows=rows)
        cands = lsh_candidates({"a": sig_a, "b": sig_b}, bands_count=bands_count)
        recalled = "b" in cands["a"]
        aligned = align_and_select(a, b, width=width)
        aligned_pos = align_and_select(a, b, width=width, max_shift=0)
        chunks_a = [a[i:i + block] for i in range(0, len(a), block)]
        chunks_b = [b[i:i + block] for i in range(0, len(b), block)]
        blended = chunk_aligned_reuse(chunks_a, chunks_b, boundary=2, min_chunk=block)
        out_rows.append({
            "pair_id": f"{other}__{rid}",
            "variant": r.get("variant"),
            "n_tokens_a": len(a), "n_tokens_b": len(b),
            "lsh_recalled": recalled,
            "align_reuse_fraction": aligned["reuse_fraction"],
            "align_reuse_fraction_same_position": aligned_pos["reuse_fraction"],
            "align_recompute_tokens": aligned["recompute_tokens"],
            "chunk_reuse_fraction": blended["reuse_tokens"] / max(1, len(b)),
            "chunk_recompute_tokens": blended["recompute_tokens"],
        })
    if not out_rows:
        return {"status": "no_pairs", "note": "requests.jsonl 需要 shared_with 字段（由 rev7_e20_workload 生成）"}
    by_variant: dict[str, list[dict]] = {}
    for row in out_rows:
        by_variant.setdefault(str(row["variant"]), []).append(row)
    table = {}
    for variant, items in sorted(by_variant.items()):
        n = len(items)
        table[variant] = {
            "n": n,
            "lsh_recall": sum(x["lsh_recalled"] for x in items) / n,
            "align_reuse_fraction": sum(x["align_reuse_fraction"] for x in items) / n,
            "align_reuse_fraction_same_position": sum(
                x["align_reuse_fraction_same_position"] for x in items) / n,
            "chunk_reuse_fraction": sum(x["chunk_reuse_fraction"] for x in items) / n,
        }
    return {"status": "measured", "tokenizer": tokenizer_name,
            "n_pairs": len(out_rows), "by_variant": table,
            "parameters": {"bands": bands_count, "rows": rows, "width": width, "block": block},
            "note": ("使用模型 tokenizer 时结果为真实 token 级复用率；whitespace_hash_proxy 仅用于无 tokenizer 环境下的方法自检。"),
            "interpretation": ("align_reuse_fraction 允许任意位置匹配，是文本可匹配率的上界；"
                               "RoPE 下不同位置的 KV 不能直接复用，因此同位置匹配率 "
                               "align_reuse_fraction_same_position 才对应前缀缓存可白拿的部分。"
                               "两者之差即'非对齐复用'必须额外付出的位置处理/重算代价。"),
            "rows": out_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--requests", default=None,
                    help="E20 requests.jsonl（含 shared_with），按变体对比 LSH/对齐/片段复用率")
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--tokenizer", default=None,
                    help="模型 tokenizer 路径；提供后替代空白分词代理，得到可用于论文的复用率")
    ap.add_argument("--out", default="results_rev7/e22_baselines")
    ap.add_argument("--bands", type=int, default=16)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.requests:
        result = summarize_requests(Path(args.requests), args.bands, args.rows, args.width,
                                    args.block, args.tokenizer)
    else:
        if not args.pairs:
            raise SystemExit("--pairs or --requests is required unless --self_test")
        result = summarize(Path(args.pairs), args.bands, args.rows, args.width)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = result.pop("rows", [])
    (out / "lsh_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    (out / "lsh_rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
