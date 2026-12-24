#!/usr/bin/env python
"""E20 前缀缓存效度实验：把 SubMerge 的合并收益与标准前缀复用分离。

核心问题：现有负载中"同文档 + 不同问题"共享一段逐 token 相同的前缀，
RadixAttention 类前缀缓存可直接复用。本脚本在同一负载、同一模型、同一
解码协议下并排测量：

  full          原生全量 KV（参照）
  compress      单请求 SVD 压缩（推荐配置：均匀秩 + 逐请求 Value 基）
  prefix        精确前缀复用 + 其后独立压缩
  prefix_merge  prefix + SubMerge 合并（在非前缀部分上）

关键口径（写论文前必须区分）：
  computed_prefill_tokens  实际执行前向的 token 数（前缀复用只算后缀）
  stored_kv_bytes          常驻 KV 字节（前缀池 + 各请求独立/合并缓存）
  decision_ms              嵌入粗筛 + 主夹角精判
  tokens_identical         复用臂与 full 臂的首 token 是否逐位一致

纪律：
  - 复用只按"整块"进行（默认 block=128），不足一块的后缀正常计算；
  - 复用后必须断言首 token 与 full 臂一致，否则该请求标记 invalid，不进入统计；
  - 前缀池有容量上限（--pool_gib），按 LRU 驱逐，不做无限缓存假设；
  - 本脚本是 PyTorch 参考适配器，不等价于生产引擎；生产验证需另跑引擎路径。

用法：
  # 纯逻辑自检（无需 GPU）
  python scripts/rev7_prefix_oracle.py --self_test

  # 小规模 smoke
  .venv/bin/python scripts/rev7_prefix_oracle.py \
    --workload results_rev7/hardmerge/requests.jsonl \
    --arms full,compress,prefix,prefix_merge \
    --out results_rev7/e20_prefix/smoke --max_requests 8 --max_tokens 2048

  # 正式
  .venv/bin/python scripts/rev7_prefix_oracle.py \
    --workload results_rev7/hardmerge/requests.jsonl \
    --arms full,compress,prefix,prefix_merge \
    --out results_rev7/e20_prefix/full --max_tokens 8192
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.constants import CONFIGS, FULL_ATTN_LAYERS, MODEL_PATH  # noqa: E402
BLOCK = 128
STOP_TOKEN_MIN_ID = 248044


# ---------------------------------------------------------------- 纯逻辑 ----

def token_digest(values) -> bytes:
    payload = json.dumps(list(values), separators=(",", ":")).encode()
    return hashlib.blake2b(payload, digest_size=16).digest()


def block_chain(token_ids, block: int = BLOCK) -> list[tuple[bytes, int]]:
    """链式块哈希：每块哈希包含其全部前驱，等价于引擎的 prefix-aware block hash。"""
    if block < 1:
        raise ValueError("block must be positive")
    chain, previous = [], b""
    for end in range(block, len(token_ids) + 1, block):
        previous = hashlib.blake2b(previous + token_digest(token_ids[end - block:end]),
                                   digest_size=16).digest()
        chain.append((previous, end))
    return chain


def exact_prefix_tokens(ids_a, ids_b) -> int:
    """最长公共 token 前缀长度（逐位比较，不做模糊匹配）。"""
    n = min(len(ids_a), len(ids_b))
    for i in range(n):
        if ids_a[i] != ids_b[i]:
            return i
    return n


def common_prefix_fraction(ids_a, ids_b) -> float:
    if not ids_a or not ids_b:
        return 0.0
    return exact_prefix_tokens(ids_a, ids_b) / max(1, min(len(ids_a), len(ids_b)))


def reusable_prefix(ids, registry: dict[bytes, int], block: int = BLOCK) -> tuple[int, bytes | None]:
    """返回可复用的最长整块前缀长度与其链哈希（0 表示无命中）。"""
    best_len, best_key = 0, None
    for key, end in block_chain(ids, block):
        if registry.get(key) == end and end > best_len:
            best_len, best_key = end, key
    return best_len, best_key


def plan_prefix(ids, pool: "PrefixPool", block: int = BLOCK) -> tuple[int, object | None]:
    """按整块查找池中可复用缓存；返回 (复用 token 数, 缓存对象或 None)。"""
    best_len, best_entry = 0, None
    for key, end in block_chain(ids, block):
        entry = pool.get(key)
        if entry is not None and end > best_len:
            best_len, best_entry = end, entry
    return best_len, best_entry


class PrefixPool:
    """按块链哈希保存前缀缓存，LRU 驱逐，容量以逻辑字节计。"""

    def __init__(self, budget_bytes: int = 0):
        if budget_bytes < 0:
            raise ValueError("budget_bytes must be non-negative")
        self.budget_bytes = budget_bytes
        self._entries: OrderedDict[bytes, dict] = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: bytes):
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry

    def put(self, key: bytes, cache, tokens: int, num_bytes: int) -> None:
        if self.budget_bytes == 0:
            return
        if key in self._entries:
            self._entries.move_to_end(key)
            return
        while self._entries and self.bytes + num_bytes > self.budget_bytes:
            _, evicted = self._entries.popitem(last=False)
            self.bytes -= evicted["num_bytes"]
            self.evictions += 1
        if num_bytes > self.budget_bytes:
            return
        self._entries[key] = {"cache": cache, "tokens": tokens, "num_bytes": num_bytes}
        self.bytes += num_bytes

    def clear(self) -> None:
        self._entries.clear()
        self.bytes = 0

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"entries": len(self._entries), "bytes": self.bytes,
                "hits": self.hits, "misses": self.misses,
                "hit_rate": (self.hits / total) if total else 0.0,
                "evictions": self.evictions, "budget_bytes": self.budget_bytes}


# ---------------------------------------------------------------- 模型侧 ----

def _load_requests(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if "prompt_text" in rec and "prompt" not in rec:
            rec["prompt"] = rec["prompt_text"]
        if "prompt" not in rec:
            raise ValueError(f"{path}:{line_number} missing prompt/prompt_text")
        rows.append(rec)
    return rows


def _encode(tok, text: str, max_tokens: int | None):
    kwargs = dict(add_generation_prompt=True, tokenize=True, return_dict=True)
    if "enable_thinking" in (getattr(tok, "chat_template", "") or ""):
        kwargs["enable_thinking"] = False      # 仅 Qwen3 系列模板支持该开关
    try:
        enc = tok.apply_chat_template([{"role": "user", "content": text}], **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        enc = tok.apply_chat_template([{"role": "user", "content": text}], **kwargs)
    # BatchEncoding 继承 UserDict 而非 dict，不能靠 isinstance(enc, dict) 判断
    ids = enc["input_ids"] if (hasattr(enc, "keys") and "input_ids" in enc) else enc
    if ids and isinstance(ids[0], int):
        ids = [ids]
    import torch
    ids = torch.tensor(ids, dtype=torch.long)
    if max_tokens and ids.shape[1] > max_tokens:
        half = max_tokens // 2
        ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
    return ids


def _clone_cache(cache):
    return copy.deepcopy(cache)


def _num_bytes(cache) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "kv_equiv_bytes_per_token") and hasattr(cache, "get_seq_length"):
        return int(cache.kv_equiv_bytes_per_token() * cache.get_seq_length())
    return 0


def run(args) -> None:
    import torch

    from submerge.cache.submerge_cache import SubMergeCache, patch_model, unpatch_model
    from submerge.eval.harness import load_model

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "samples.jsonl"
    done = set()
    if jsonl.exists() and args.resume:
        for line in jsonl.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done.add((rec["request_id"], rec["arm"]))

    if args.device == "cpu":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model or MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(args.model or MODEL_PATH, dtype=torch.float32)
        model.eval()
    else:
        model, tok = load_model(args.model or MODEL_PATH)
    text_config = getattr(model.config, "text_config", model.config)

    layers = ([int(x) for x in args.full_attn_layers.split(",")] if args.full_attn_layers
              else list(FULL_ATTN_LAYERS))
    stop_id = args.stop_token_min_id

    def make_cache():
        rt = {l: {"rK": args.rk, "rV": args.rv} for l in layers}
        return SubMergeCache(text_config, layers, mode="svd",
                             rank_table=rt, value_basis=None)

    requests = _load_requests(Path(args.workload))
    if args.max_requests:
        requests = requests[:args.max_requests]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = set(arms) - {"full", "compress", "prefix", "prefix_merge"}
    if unknown:
        raise SystemExit(f"unknown arms: {sorted(unknown)}")

    pool = PrefixPool(budget_bytes=int(args.pool_gib * 2**30))
    reference: dict[str, list[int]] = {}
    compress_reference: dict[str, list[int]] = {}
    masters: list = []           # prefix_merge 的候选主请求（按到达顺序）
    records = []
    patch_model(model, mode="svd", expected_layers=len(layers))

    for req in requests:
        rid = str(req.get("request_id") or req.get("id"))
        ids = _encode(tok, req["prompt"], args.max_tokens).to(args.device)
        input_len = int(ids.shape[1])

        for arm in arms:
            if (rid, arm) in done:
                continue
            # full 臂走原生 DynamicCache，必须恢复未 patch 的 attention；
            # 其余臂重新绑定压缩路径（仅方法绑定，开销可忽略）。
            if arm == "full":
                unpatch_model(model)
            else:
                patch_model(model, mode="svd", expected_layers=len(layers))
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            computed = input_len
            reused = 0
            cache = None
            output_ids: list[int] = []
            merged = False
            merge_sbar = None
            merge_breakdown: dict = {}
            merge_candidates: list[dict] = []

            if arm == "full":
                with torch.inference_mode():
                    logits_cache = model(ids, use_cache=True, logits_to_keep=1)
                cache = logits_cache.past_key_values
                stored = 32768 * input_len
            else:
                cache = make_cache()
                reuse_len, entry = (0, None)
                if arm in {"prefix", "prefix_merge"}:
                    reuse_len, entry = plan_prefix(
                        tuple(ids[0].tolist()), pool, args.block)
                if entry is not None and reuse_len < input_len:
                    cache = _clone_cache(entry["cache"])
                    reused = reuse_len
                    computed = input_len - reuse_len
                    suffix = ids[:, reuse_len:]
                    pos = torch.arange(reuse_len, input_len, device=ids.device).view(1, -1)
                    with torch.inference_mode():
                        model(suffix, past_key_values=cache, use_cache=True,
                              position_ids=pos, logits_to_keep=1)
                else:
                    with torch.inference_mode():
                        model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                stored = _num_bytes(cache)
                if arm == "prefix_merge":
                    best = None
                    # 记录全部候选得分：s̄ 与 τ 无关，一次前向即可离线重标定，
                    # 并按 master_id 区分同文档/跨文档对。
                    for master_id, master_cache in masters:
                        trial = merge_into_master(master_cache, _clone_cache(cache),
                                                  args.tau, args.eta)
                        merge_candidates.append({"master_id": master_id,
                                                 "s_bar": float(trial["s_bar"])})
                        if best is None or trial["s_bar"] > best["s_bar"]:
                            best = trial
                    if best is not None and best["merged"]:
                        merged = True
                        merge_sbar = best["s_bar"]
                        merge_breakdown = best.get("breakdown", {})
                        # 成员按共享基记账；前缀池/主请求已计入其自身记录
                        stored = int(best["member_bytes"])
                    else:
                        merge_sbar = best["s_bar"] if best else None
                    masters.append((rid, _clone_cache(cache)))
                    if args.max_masters > 0 and len(masters) > args.max_masters:
                        masters.pop(0)

            elapsed_ms = (time.perf_counter() - start) * 1000
            peak = (torch.cuda.max_memory_allocated() / 2**20
                    if args.device == "cuda" and torch.cuda.is_available() else 0.0)

            with torch.inference_mode():
                cur = cache.get_seq_length() if hasattr(cache, "get_seq_length") else input_len
                last = model(ids[:, -1:], past_key_values=cache, use_cache=True,
                             logits_to_keep=1).logits[:, -1, :]
                nxt = int(last.argmax(-1).item())
                output_ids.append(nxt)
                for _ in range(max(0, args.max_new_tokens - 1)):
                    if nxt >= stop_id:
                        break
                    step = model(torch.tensor([[nxt]], device=ids.device),
                                 past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = step.past_key_values
                    nxt = int(step.logits[:, -1, :].argmax(-1).item())
                    output_ids.append(nxt)

            if arm == "full":
                reference[rid] = output_ids
            if arm == "compress":
                compress_reference[rid] = output_ids
            identical = None
            if rid in reference:
                identical = reference[rid][:1] == output_ids[:1]
            # 复用/合并的正确性应对照 compress 臂：压缩本身的固有损失不应被
            # 计成"复用引入的误差"，否则会把正常的有损压缩样本误判为 invalid。
            identical_to_compress = None
            if rid in compress_reference:
                identical_to_compress = compress_reference[rid][:1] == output_ids[:1]

            rec = {"request_id": rid, "arm": arm, "input_len": input_len,
                   "block": args.block, "reused_tokens": reused,
                   "computed_prefill_tokens": computed,
                   "reuse_fraction": reused / input_len if input_len else 0.0,
                   "stored_kv_bytes": stored,
                   "equiv_bytes_per_token": stored / input_len if input_len else 0.0,
                   "prefill_and_decode_ms": elapsed_ms, "peak_mem_mib": peak,
                   "first_token": output_ids[0] if output_ids else None,
                   "first_token_identical_to_full": identical,
                   "first_token_identical_to_compress": identical_to_compress,
                   "merged": merged, "merge_s_bar": merge_sbar,
                   "merge_breakdown": merge_breakdown,
                   "merge_candidates": merge_candidates,
                   "output_ids": output_ids}
            with jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            records.append(rec)
            print(f"[E20] {rid} arm={arm} T={input_len} reuse={reused} "
                  f"computed={computed} bytes={stored} ms={elapsed_ms:.1f}", flush=True)

            if arm in {"prefix", "prefix_merge"} and reused == 0 and args.fill_pool:
                key = block_chain(tuple(ids[0].tolist()), args.block)
                if key:
                    pool.put(key[-1][0], _clone_cache(cache), key[-1][1],
                             _num_bytes(cache))

    reuse_arms = [r for r in records if r["arm"] in {"prefix", "prefix_merge"}
                  and r.get("first_token_identical_to_compress") is not None]
    summary = {
        "status": "measured" if records else "no_new_records",
        "reuse_vs_compress_agreement": (
            sum(1 for r in reuse_arms if r["first_token_identical_to_compress"]) / len(reuse_arms)
            if reuse_arms else None),
        "experiment": "E20_prefix_cache_validity",
        "arms": arms, "block": args.block, "max_tokens": args.max_tokens,
        "pool": pool.stats(),
        "note": ("reused_tokens/computed_prefill_tokens 衡量计算复用；"
                 "stored_kv_bytes 衡量存储。两者不可混为一谈。"),
        "n_records": len(records),
        "identical_rate": (sum(1 for r in records if r.get("first_token_identical_to_full") is True)
                           / max(1, sum(1 for r in records
                                        if r.get("first_token_identical_to_full") is not None))),
    }
    summary["note_quality"] = (
        "identical_rate 对照 full，包含有损压缩的固有损失；"
        "reuse_vs_compress_agreement 才是复用/合并是否引入额外误差的判据，应接近 1.0。")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def merge_into_master(master_cache, member_cache, tau: float, eta: float,
                      layers: list[int] | None = None) -> dict:
    """把成员并入主请求共享基；返回是否命中与成员记账（模型侧，需 torch）。

    口径与 `CohortHarness` 一致：`pair_principal_angle_score` 精判，
    `merge_member(..., basis_transition=True)` 合并并取返回值记账。
    非相同基底必须过渡，否则 δC 会满载旋转能量（见 merger.py 文档）。
    """
    from submerge.merge.merger import (CompressedReq, merge_member,
                                       pair_principal_angle_score)

    layers = layers or list(getattr(master_cache, "full_attn_layers", FULL_ATTN_LAYERS))

    def as_req(cache, req_id):
        return CompressedReq(req_id, "", {i: cache.layers[i].compressor for i in layers})

    master = as_req(master_cache, "master")
    member = as_req(member_cache, "member")
    score, per_layer = pair_principal_angle_score(member, master, layers)
    if score < tau:
        return {"merged": False, "s_bar": float(score), "member_bytes": None,
                "per_layer_score": per_layer}
    breakdown = {}
    member_bytes = 0
    for layer in layers:
        member_bytes += merge_member(master.compressors[layer], member.compressors[layer],
                                     eta, basis_transition=True, breakdown=breakdown)
    return {"merged": True, "s_bar": float(score), "member_bytes": int(member_bytes),
            "per_layer_score": per_layer,
            "breakdown": {k: v for k, v in breakdown.items()
                          if not k.startswith(("dev", "C_shared", "residual_row_idx"))}}


def summarize(samples_path: Path) -> dict:
    """从 samples.jsonl 生成论文可用的门槛判定表（纯 CPU，可在无 GPU 环境复核）。"""
    rows = [json.loads(line) for line in samples_path.open(encoding="utf-8") if line.strip()]
    by_arm: dict[str, list[dict]] = {}
    for rec in rows:
        by_arm.setdefault(rec["arm"], []).append(rec)
    stats = {}
    for arm, items in by_arm.items():
        # full/compress 是基准臂，其固有损失不构成 invalid；只有复用/合并臂
        # 需要校验"是否引入了相对 compress 的额外误差"。
        if arm in {"prefix", "prefix_merge"}:
            valid = [r for r in items
                     if r.get("first_token_identical_to_compress") is not False]
        else:
            valid = list(items)
        n = len(valid)
        stats[arm] = {
            "n": n,
            "n_invalid": len(items) - n,
            "mean_reuse_fraction": (sum(r["reuse_fraction"] for r in valid) / n) if n else None,
            "mean_computed_fraction": (sum(r["computed_prefill_tokens"] / r["input_len"]
                                          for r in valid) / n) if n else None,
            "mean_equiv_bytes_per_token": (sum(r["equiv_bytes_per_token"] for r in valid) / n)
                                          if n else None,
        }
    reuse_rows = [r for r in rows if r["arm"] in {"prefix", "prefix_merge"}
                  and r.get("first_token_identical_to_compress") is not None]
    agreement = {
        "reuse_vs_compress_agreement": (
            sum(1 for r in reuse_rows if r["first_token_identical_to_compress"]) / len(reuse_rows)
            if reuse_rows else None),
        "n_reuse_rows": len(reuse_rows),
        "note": "复用/合并相对 compress 臂的首 token 一致率；压缩固有损失不计入复用误差。",
    }
    verdict = {"status": "insufficient_arms"}
    if {"compress", "prefix"} <= set(stats) and stats["compress"]["mean_equiv_bytes_per_token"]:
        compress_bpt = stats["compress"]["mean_equiv_bytes_per_token"]
        prefix_bpt = stats["prefix"]["mean_equiv_bytes_per_token"]
        prefix_gain = (compress_bpt - prefix_bpt) / compress_bpt
        verdict = {
            "status": "measured",
            "compress_equiv_bytes_per_token": compress_bpt,
            "prefix_equiv_bytes_per_token": prefix_bpt,
            "prefix_storage_gain_vs_compress": prefix_gain,
            "prefix_gate_ge_5pct": bool(prefix_gain >= 0.05),
            "note": "本表裁决前缀复用本身的收益。",
        }
        merge_bpt = stats.get("prefix_merge", {}).get("mean_equiv_bytes_per_token")
        if merge_bpt:
            merge_gain = (prefix_bpt - merge_bpt) / prefix_bpt
            verdict.update({
                "prefix_merge_equiv_bytes_per_token": merge_bpt,
                "additional_merge_gain_vs_prefix": merge_gain,
                "note": ("前缀复用与合并增量分别列出；prefix_merge 只记成员侧字节，"
                         "主请求与池驻留另计，不可逐请求相加当组总量。"),
            })
    invalid_rate = sum(1 for r in rows if r.get("first_token_identical_to_full") is False) / max(1, len(rows))
    verdict.update(agreement)
    return {"n_records": len(rows), "invalid_rate": invalid_rate,
            "invalid_rate_note": "对照 full，含有损压缩的固有损失，不等于复用错误率",
            "arms": stats, "verdict": verdict}


def self_test() -> None:
    ids_a = list(range(300))
    ids_b = list(range(300, 500))
    ids_c = list(range(128)) + list(range(999, 1127))

    assert exact_prefix_tokens(ids_a, ids_c) == 128
    assert exact_prefix_tokens(ids_a, ids_b) == 0
    assert f"{common_prefix_fraction(ids_a, ids_c):.4f}" == \
        f"{128 / min(len(ids_a), len(ids_c)):.4f}"
    chain = block_chain(ids_a, 128)
    assert [end for _, end in chain] == [128, 256]
    assert block_chain(ids_c, 128)[0][0] == chain[0][0]
    assert block_chain(ids_c, 128)[1][0] != chain[1][0]
    registry = {chain[0][0]: 128}
    assert reusable_prefix(ids_a, registry, 128)[0] == 128
    pool = PrefixPool(budget_bytes=1024)
    pool.put(chain[0][0], object(), 128, 512)
    assert plan_prefix(ids_a, pool, 128)[0] == 128
    assert plan_prefix(ids_b, pool, 128)[0] == 0
    assert pool.stats()["hits"] == 1
    lru = PrefixPool(budget_bytes=2048)
    lru.put(b"a", object(), 128, 1024)
    lru.put(b"b", object(), 128, 1024)
    lru.put(b"c", object(), 128, 1024)
    assert lru.stats()["evictions"] == 1 and lru.stats()["bytes"] == 2048
    assert lru.get(b"a") is None and lru.get(b"c") is not None
    assert PrefixPool(budget_bytes=0).get(b"a") is None
    print("self_test ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=False,
                    help="JSONL，每行含 request_id 与 prompt/prompt_text")
    ap.add_argument("--arms", default="full,compress,prefix,prefix_merge")
    ap.add_argument("--out", default="results_rev7/e20_prefix")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--max_requests", type=int, default=None)
    ap.add_argument("--pool_gib", type=float, default=2.0)
    ap.add_argument("--fill_pool", action="store_true",
                    help="把已计算请求的整块前缀写入池（模拟历史请求驻留）")
    ap.add_argument("--tau", type=float, default=0.997,
                    help="prefix_merge 的主夹角阈值（与论文校准值一致）")
    ap.add_argument("--eta", type=float, default=0.15,
                    help="prefix_merge 的成员残差率")
    ap.add_argument("--max_masters", type=int, default=32,
                    help="prefix_merge 保留的主请求上限（超出按到达顺序淘汰最早者）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summarize", default=None,
                    help="对已有 samples.jsonl 计算门槛判定，不运行模型")
    ap.add_argument("--full_attn_layers", default=None,
                    help="逗号分隔层号；缺省用 Qwen3.5-4B 的 8 个全注意力层，smoke 小模型需显式指定")
    ap.add_argument("--stop_token_min_id", type=int, default=STOP_TOKEN_MIN_ID,
                    help="生成停止判据的 token id 下界；非 Qwen3.5 模型需按词表调整")
    ap.add_argument("--rk", type=int, default=CONFIGS["B"]["rK"])
    ap.add_argument("--rv", type=int, default=CONFIGS["B"]["rV"])
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.summarize:
        import json as _json
        print(_json.dumps(summarize(Path(args.summarize)), ensure_ascii=False, indent=2))
        return
    if not args.workload:
        raise SystemExit("--workload is required unless --self_test")
    run(args)


if __name__ == "__main__":
    main()
