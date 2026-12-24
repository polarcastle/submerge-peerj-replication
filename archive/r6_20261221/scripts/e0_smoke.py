#!/usr/bin/env python
"""E0 正确性冒烟（实验说明书 Sec. 5 E0）——必须先于一切实验通过。

内容：
1. 单元测试（pytest，由调用方先跑）；
2. 小输入端到端：512 token 输入，FullKV 与配置 A 压缩重构后的 logits 最大绝对误差；
3. 合并前后输出一致性 sanity：完全相同文本的请求对，强制共享基（合并的核心操作），
   成员请求解码输出与独立压缩解码输出的前 32 token 完全一致；
4. GDN 层无 KV 断言：压缩结构中不存在 GDN 层条目。

产出: results/e0_smoke/e0_smoke.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 仓库根目录入 path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from submerge.constants import CONFIGS, FULL_ATTN_LAYERS, MODEL_PATH, NUM_KV_HEADS, HEAD_DIM
from submerge.cache.submerge_cache import SubMergeCache, patch_model

OUT = Path("results/e0_smoke")
OUT.mkdir(parents=True, exist_ok=True)

PROMPT = ("The history of artificial intelligence began in antiquity, with myths, stories "
          "and rumors of artificial beings endowed with intelligence or consciousness by "
          "master craftsmen. ") * 30  # 远超 512 token，截断用


def uniform_rank_table(cfg_name: str) -> dict[int, dict[str, int]]:
    r = CONFIGS[cfg_name]
    return {i: {"rK": r["rK"], "rV": r["rV"]} for i in FULL_ATTN_LAYERS}


@torch.inference_mode()
def prefill_logits(model, ids, cache=None):
    out = model(ids, past_key_values=cache, use_cache=True)
    return out.logits, out.past_key_values


@torch.inference_mode()
def greedy_decode(model, first_token, cache, n_tokens=32):
    """first_token: [1,1] 首个生成 token（prefill logits 的 argmax）；cache 已含 prompt。"""
    generated = [first_token.item()]
    cur = first_token
    for _ in range(n_tokens - 1):
        out = model(cur, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
        generated.append(cur.item())
    return generated


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    text_config = model.config

    ids = tok(PROMPT, return_tensors="pt").input_ids[:, :512].to("cuda")
    T = ids.shape[1]
    print(f"[e0] prompt tokens = {T}")

    results: dict = {"prompt_tokens": T}

    # ---- 0. GDN 层无 KV 断言（结构性） ----
    n_patched_probe = 0
    for i, layer in enumerate(model.model.layers):
        has_attn = hasattr(layer, "self_attn")
        if i in FULL_ATTN_LAYERS:
            assert has_attn, f"全注意力层 {i} 缺 self_attn"
            n_patched_probe += 1
        else:
            assert not has_attn, f"GDN 层 {i} 不应有 self_attn"
    assert n_patched_probe == 8
    results["gdn_no_kv_assertion"] = "pass (8 个全注意力层有 self_attn，24 个 GDN 层无)"

    # ---- 1. FullKV 原生路径（不 patch，原生 DynamicCache）----
    logits_full, cache_full = prefill_logits(model, ids)
    gen_full = greedy_decode(model, logits_full[:, -1, :].argmax(-1, keepdim=True), cache_full)
    results["fullkv_first_tokens"] = gen_full[:8]
    del cache_full
    torch.cuda.empty_cache()

    # ---- 2. patch + 配置 A 压缩 ----
    patch_model(model, mode="svd")
    cache_a = SubMergeCache(text_config, FULL_ATTN_LAYERS, mode="svd",
                            rank_table=uniform_rank_table("A"))
    logits_a, cache_a = prefill_logits(model, ids, cache_a)
    assert cache_a is not None and cache_a.get_seq_length() == T, \
        f"压缩 cache 长度错误: {cache_a.get_seq_length()} vs {T}"
    # GDN 层在压缩 cache 中仍是原生线性注意力层（无压缩结构）
    from transformers.cache_utils import LinearAttentionCacheLayerMixin
    gdn_ok = all(isinstance(cache_a.layers[i], LinearAttentionCacheLayerMixin)
                 for i in range(32) if i not in FULL_ATTN_LAYERS)
    assert gdn_ok, "GDN 层 cache 被改动"
    results["gdn_layer_untouched_in_submerge_cache"] = "pass"

    max_abs_err = (logits_full - logits_a).abs().max().item()
    logits_std = logits_full.std().item()
    results["logits_max_abs_err_fullkv_vs_A"] = max_abs_err
    results["logits_std_fullkv"] = logits_std
    results["logits_err_relative"] = max_abs_err / logits_std
    print(f"[e0] logits max|err| = {max_abs_err:.4f} (std={logits_std:.4f})")
    # 等效字节数口径 sanity：配置 A 应显著低于 32 KiB/token
    equiv = cache_a.kv_equiv_bytes_per_token()
    results["config_A_equiv_bytes_per_token_measured"] = equiv
    results["config_A_equiv_bytes_per_token_analytic"] = 20 * 1024
    print(f"[e0] 配置 A 等效 {equiv:.0f} B/token（解析 20480，基矩阵摊销使短序列上偏）")

    # ---- 3. 强制合并一致性：完全相同文本，成员共享主请求 Key 基 ----
    # 主请求：独立压缩
    cache_main = SubMergeCache(text_config, FULL_ATTN_LAYERS, mode="svd",
                               rank_table=uniform_rank_table("A"))
    logits_main, cache_main = prefill_logits(model, ids, cache_main)
    gen_main = greedy_decode(model, logits_main[:, -1, :].argmax(-1, keepdim=True), cache_main, 32)
    # 成员请求：强制合并 = 复用主请求各层 Key 基，自身系数投影（相同文本 → 系数应一致）
    cache_member = SubMergeCache(text_config, FULL_ATTN_LAYERS, mode="svd",
                                 rank_table=uniform_rank_table("A"))
    for i in FULL_ATTN_LAYERS:
        main_comp = cache_main.layers[i].compressor
        member_comp = cache_member.layers[i].compressor
        member_comp.key_basis = main_comp.key_basis  # 共享特征基（合并的核心操作）
        member_comp.value_basis_used = main_comp.value_basis_used
    logits_member, cache_member = prefill_logits(model, ids, cache_member)
    gen_member = greedy_decode(model, logits_member[:, -1, :].argmax(-1, keepdim=True), cache_member, 32)
    match = gen_main == gen_member
    results["forced_merge_32token_match"] = match
    print(f"[e0] 强制合并 32 token 一致性: {match}")
    assert match, "相同文本强制合并后解码输出不一致"

    # ---- 4. 压缩路径 vs FullKV 的解码一致性（记录，不设硬门槛） ----
    cache_a2 = SubMergeCache(text_config, FULL_ATTN_LAYERS, mode="svd",
                             rank_table=uniform_rank_table("A"))
    logits_a2, cache_a2 = prefill_logits(model, ids, cache_a2)
    gen_a = greedy_decode(model, logits_a2[:, -1, :].argmax(-1, keepdim=True), cache_a2, 32)
    overlap = sum(1 for a, b in zip(gen_full[:32], gen_a[:32]) if a == b)
    results["decode_overlap_fullkv_vs_A_32"] = overlap
    print(f"[e0] FullKV vs 配置 A 前 32 token 重合数: {overlap}/32（记录项，不设门槛）")

    json.dump(results, open(OUT / "e0_smoke.json", "w"), indent=2, ensure_ascii=False)
    print("[e0] SMOKE PASS ->", OUT / "e0_smoke.json")


if __name__ == "__main__":
    main()
