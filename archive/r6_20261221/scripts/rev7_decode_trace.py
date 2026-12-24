#!/usr/bin/env python
"""rev7 解码适配诊断：初始缓存逐元素核验 + teacher-forced logits 轨迹。"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from submerge.constants import MODEL_PATH
from submerge.eval.cohort_harness import make_uniform_cache_factory
from submerge.eval.hardmerge_runner import load_hardmerge
from submerge.eval.harness import Harness, load_model, unpatch_model
from submerge.cache.submerge_cache import patch_model


@torch.inference_mode()
def main() -> None:
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    out_dir = Path("results_rev7/decode_trace")
    out_dir.mkdir(parents=True, exist_ok=True)
    requests, _ = load_hardmerge("results_rev7/hardmerge")
    req = requests["hm_000000"]
    model, tokenizer = load_model(MODEL_PATH)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": req["prompt_text"]}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=True)["input_ids"]
    if ids and isinstance(ids[0], int):
        ids = [ids]
    ids = torch.tensor(ids, dtype=torch.long)
    if ids.shape[1] > 8192:
        ids = torch.cat([ids[:, :4096], ids[:, -4096:]], dim=1)
    ids = ids.cuda()
    reference = Harness(model, tokenizer, str(out_dir / "reference.jsonl"),
                        "rev7_decode_trace").run_sample(
                            "trace", req["task"], ids, "uniform_svd", 16)
    reference_ids = reference["output_ids"]
    factory = make_uniform_cache_factory(model.config)

    def prefill():
        patch_model(model, "svd")
        cache = factory()
        out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.past_key_values, int(out.logits[:, -1, :].argmax(-1).item())

    def to_native(cache):
        text_model = model.model
        rotary = text_model.rotary_emb
        native = DynamicCache(config=text_model.config)
        for layer in cache.full_attn_layers:
            comp = cache.layers[layer].compressor
            K_pre, V = comp.reconstruct()
            T = K_pre.shape[1]
            pos = torch.arange(T, device=K_pre.device).view(1, 1, -1).expand(3, 1, -1)
            cos, sin = rotary(K_pre.unsqueeze(0), pos)
            K_rope, _ = apply_rotary_pos_emb(K_pre.unsqueeze(0), K_pre.unsqueeze(0), cos, sin)
            native.layers[layer].update(K_rope, V.unsqueeze(0))
        for layer_idx, layer in enumerate(cache.layers):
            if layer_idx in cache.full_attn_layers:
                continue
            conv = layer.conv_states[0]
            recurrent = layer.recurrent_states[0]
            target = native.layers[layer_idx]
            target.lazy_initialization(conv_states=conv.clone(), recurrent_states=recurrent.clone())
            target.conv_states[0].copy_(conv)
            target.recurrent_states[0].copy_(recurrent)
            target.has_previous_state[0] = True
        return native

    cache, next_token = prefill()
    native = to_native(cache)
    initial = {"key_value_exact": True, "gdn_conv_exact": True, "gdn_recurrent_exact": True}
    for layer in cache.full_attn_layers:
        K_pre, V = cache.layers[layer].compressor.reconstruct()
        T = K_pre.shape[1]
        pos = torch.arange(T, device=K_pre.device).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = model.model.rotary_emb(K_pre.unsqueeze(0), pos)
        K_rope, _ = apply_rotary_pos_emb(K_pre.unsqueeze(0), K_pre.unsqueeze(0), cos, sin)
        initial["key_value_exact"] &= bool(torch.equal(native.layers[layer].keys, K_rope)
                                           and torch.equal(native.layers[layer].values, V.unsqueeze(0)))
    for layer_idx, layer in enumerate(cache.layers):
        if layer_idx in cache.full_attn_layers:
            continue
        target = native.layers[layer_idx]
        initial["gdn_conv_exact"] &= bool(torch.equal(target.conv_states[0], layer.conv_states[0]))
        initial["gdn_recurrent_exact"] &= bool(torch.equal(target.recurrent_states[0],
                                                            layer.recurrent_states[0]))
    del native, cache
    torch.cuda.empty_cache()

    def trace(native_path: bool):
        cache, next_tok = prefill()
        if native_path:
            cache = to_native(cache)
            unpatch_model(model)
        cur = torch.tensor([[next_tok]], device="cuda")
        logits = []
        first_step_layers = {}
        hooks = []

        def make_hook(layer_idx):
            def hook(_module, _args, output):
                value = output[0] if isinstance(output, tuple) else output
                if torch.is_tensor(value) and layer_idx not in first_step_layers:
                    first_step_layers[layer_idx] = value.detach().float().cpu()
            return hook

        for layer_idx, layer in enumerate(model.model.layers):
            hooks.append(layer.register_forward_hook(make_hook(layer_idx)))
        for step in range(len(reference_ids) - 1):
            if native_path:
                past_len = cache.get_seq_length()
                mask = torch.ones(1, past_len + 1, dtype=torch.long, device="cuda")
                pos = torch.tensor([[past_len]], dtype=torch.long, device="cuda")
                out = model(cur, attention_mask=mask, position_ids=pos,
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
            else:
                out = model(cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits.append(out.logits[0, -1].float().cpu())
            cur = torch.tensor([[reference_ids[step + 1]]], device="cuda")
        for hook in hooks:
            hook.remove()
        del cache
        torch.cuda.empty_cache()
        return logits, first_step_layers

    compressed_logits, compressed_layers = trace(False)
    native_logits, native_layers = trace(True)
    steps = []
    for i, (a, b) in enumerate(zip(compressed_logits, native_logits)):
        diff = (a - b).abs()
        top_a = int(a.argmax().item())
        top_b = int(b.argmax().item())
        steps.append({"step": i, "input_token": reference_ids[i],
                      "compressed_top1": top_a, "native_top1": top_b,
                      "top1_equal": top_a == top_b,
                      "max_abs_logit_diff": float(diff.max()),
                      "mean_abs_logit_diff": float(diff.mean()),
                      "logit_l2_relative": float((a - b).norm() / (a.norm() + 1e-12))})
    layer_diffs = []
    for layer_idx in sorted(compressed_layers):
        a, b = compressed_layers[layer_idx], native_layers[layer_idx]
        layer_diffs.append({"layer": layer_idx,
                            "layer_type": model.model.config.layer_types[layer_idx],
                            "relative_error": float((a - b).norm() / (a.norm() + 1e-12)),
                            "max_abs_error": float((a - b).abs().max())})
    result = {"initial_cache_checks": initial, "reference_output_ids": reference_ids,
              "first_step_layer_differences": layer_diffs,
              "next_token_matches_reference": next_token == reference_ids[0], "steps": steps,
              "all_top1_equal": all(s["top1_equal"] for s in steps)}
    (out_dir / "trace.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
