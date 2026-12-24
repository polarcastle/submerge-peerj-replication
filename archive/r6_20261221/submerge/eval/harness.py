"""T6 评测 harness（实验说明书 Sec. 3 T6）。

职责：统一推理循环（贪婪解码）、计时打点（TTFT/TPOT/峰值显存）、
样本级 JSONL 落盘与断点续跑、实验级 CSV 汇总。
同一进程内先跑 FullKV 再跑压缩配置，共享权重加载与显存基线。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..cache.submerge_cache import SubMergeCache, patch_model
from ..constants import (CONFIGS, FULL_ATTN_LAYERS, HEAD_DIM, MODEL_PATH,
                         NUM_KV_HEADS, STREAMING_CONFIGS)


def load_model(model_path: str = MODEL_PATH):
    tok = AutoTokenizer.from_pretrained(model_path)
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if torch.cuda.is_available():
        kwargs["device_map"] = "cuda"
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    return model, tok


class CacheFactory:
    """按配置名构造 cache；full 返回 None（原生路径）。"""

    def __init__(self, text_config, rank_table_path: str = "results/env/rank_table.json",
                 value_basis_path: str = "results/env/value_basis.pt"):
        self.text_config = text_config
        self._rank_tables = None
        self._value_basis_full = None
        self._rank_table_path = rank_table_path
        self._value_basis_path = value_basis_path
        self._custom = {}

    def _load_rank_tables(self):
        if self._rank_tables is None:
            meta = json.load(open(self._rank_table_path))
            self._rank_tables = {name: {int(l): r for l, r in tbl.items()}
                                 for name, tbl in meta["tables"].items()}
        return self._rank_tables

    def _load_value_basis(self):
        if self._value_basis_full is None:
            raw = torch.load(self._value_basis_path, map_location="cuda")
            self._value_basis_full = {int(l): v["basis"].cuda() for l, v in raw.items()}
        return self._value_basis_full

    def register_custom(self, name: str, rank_table: dict, use_calib_value: bool = True,
                        rV_override: int | None = None):
        """注册消融用自定义配置（A1 秩扫描等）。

        rank_table: {layer: {"rK","rV"}}；use_calib_value=False 时 Value 用逐请求 SVD 基；
        rV_override 统一覆写 rV（隔离 Key 秩扫描时使用）。
        """
        if rV_override is not None:
            rank_table = {l: {"rK": r["rK"], "rV": rV_override}
                          for l, r in rank_table.items()}
        vb = None
        if use_calib_value:
            vb_full = self._load_value_basis()
            vb = {l: vb_full[l][:, :, : rank_table[l]["rV"]].contiguous()
                  for l in rank_table}
        self._custom[name] = (rank_table, vb)

    def create(self, config_name: str):
        """返回 (cache 或 None, mode)。"""
        if config_name == "full":
            return None
        if getattr(self, "_custom", None) and config_name in self._custom:
            rt, vb = self._custom[config_name]
            return SubMergeCache(self.text_config, FULL_ATTN_LAYERS, mode="svd",
                                 rank_table=rt, value_basis=vb)
        if config_name in STREAMING_CONFIGS:
            sc = STREAMING_CONFIGS[config_name]
            return SubMergeCache(self.text_config, FULL_ATTN_LAYERS, mode="streaming",
                                 sink=sc["sink"], window=sc["window"])
        if config_name == "uniform_svd":
            # 均匀单层 SVD 基线：与配置 B 等总预算，均匀逐层、无 Value 校准基
            rB = CONFIGS["B"]
            rt = {i: {"rK": rB["rK"], "rV": rB["rV"]} for i in FULL_ATTN_LAYERS}
            return SubMergeCache(self.text_config, FULL_ATTN_LAYERS, mode="svd",
                                 rank_table=rt, value_basis=None)
        if config_name.endswith("_nocalv"):
            # 消融变体：逐层秩表照用，但 Value 改逐请求 SVD 基（隔离校准基的贡献）
            base = config_name[:-len("_nocalv")]
            rt = self._load_rank_tables()[base]
            return SubMergeCache(self.text_config, FULL_ATTN_LAYERS, mode="svd",
                                 rank_table=rt, value_basis=None)
        if config_name in ("A", "B", "C"):
            rt = self._load_rank_tables()[config_name]
            vb_full = self._load_value_basis()
            vb = {l: vb_full[l][:, :, : rt[l]["rV"]].contiguous() for l in FULL_ATTN_LAYERS}
            return SubMergeCache(self.text_config, FULL_ATTN_LAYERS, mode="svd",
                                 rank_table=rt, value_basis=vb)
        raise ValueError(f"unknown config {config_name}")


def config_mode(config_name: str) -> str | None:
    """patch 模式：full 不 patch；streaming* 用 streaming；其余 svd。"""
    if config_name == "full":
        return None
    if config_name in STREAMING_CONFIGS:
        return "streaming"
    return "svd"


class Harness:
    def __init__(self, model, tok, out_jsonl: str, experiment: str):
        self.model, self.tok = model, tok
        self.out_jsonl = Path(out_jsonl)
        self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.factory = CacheFactory(model.config)
        self._done = self._load_done()
        self.current_mode: str | None = None  # 当前 patch 状态

    def _load_done(self) -> set[tuple[str, str, str]]:
        done = set()
        if self.out_jsonl.exists():
            for line in open(self.out_jsonl):
                try:
                    r = json.loads(line)
                    done.add((r["experiment"], r["sample_id"], r["config"]))
                except Exception:  # noqa: BLE001
                    continue
        return done

    def is_done(self, sample_id: str, config: str) -> bool:
        return (self.experiment, sample_id, config) in self._done

    def set_mode(self, config_name: str) -> None:
        mode = config_mode(config_name)
        if mode == self.current_mode:
            return
        if mode is None:
            unpatch_model(self.model)
        else:
            kw = {}
            if config_name in STREAMING_CONFIGS:
                kw = STREAMING_CONFIGS[config_name]
            patch_model(self.model, mode=mode, **kw)
        self.current_mode = mode

    @torch.inference_mode()
    def run_sample(self, sample_id: str, task: str, input_ids: torch.Tensor,
                   config_name: str, max_gen: int, seed: int = 42,
                   score_fn=None, extra: dict | None = None) -> dict:
        """单样本推理：prefill + 贪婪解码，返回样本级记录（6.2 schema）。

        score_fn(output_ids) -> dict：解码后计算分数，键值并入记录（如 score/metric）。
        """
        self.set_mode(config_name)
        assert input_ids.dim() == 2 and input_ids.shape[0] == 1, \
            f"input_ids 必须 [1, T]，得到 {tuple(input_ids.shape)}"
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        cache = self.factory.create(config_name)

        t0 = time.perf_counter()
        # 生成任务只需末位 logits（全量 logits [T,248K] 在长序列下会爆显存）
        out = self.model(input_ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1)
        cache = out.past_key_values
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000

        gen_ids = []
        cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
        gen_ids.append(cur.item())
        t_dec0 = time.perf_counter()
        for _ in range(max_gen - 1):
            out = self.model(cur, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
            gen_ids.append(cur.item())
            # 任一特殊 token（id >= 248044：<|endoftext|>/<|im_start|>/<|im_end|>…）即停止；
            # 压缩扰动可能使模型跳过 eos 直接吐出 im_start，仅查 eos 会导致停不下来
            if cur.item() >= 248044:
                break
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec0
        n_dec = max(len(gen_ids) - 1, 0)
        tpot_ms = dec_s / n_dec * 1000 if n_dec > 0 else 0.0

        peak_mib = torch.cuda.max_memory_allocated() / 2**20
        equiv_bpt = 32768.0 if config_name == "full" else cache.kv_equiv_bytes_per_token()

        rec = {
            "experiment": self.experiment,
            "config": config_name,
            "sample_id": sample_id,
            "task": task,
            "input_len": int(input_ids.shape[1]),
            "gen_len": len(gen_ids),
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "peak_mem_mib": peak_mib,
            "kv_equiv_bytes_per_token": equiv_bpt,
            "merge_hit": None,
            "group_id": None,
            "seed": seed,
            "output_ids": gen_ids,
        }
        if score_fn is not None:
            rec.update(score_fn(gen_ids))
        if extra:
            rec.update(extra)
        with open(self.out_jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self._done.add((self.experiment, sample_id, config_name))
        del cache, out
        torch.cuda.empty_cache()
        return rec


    @torch.inference_mode()
    def run_ppl_chunk(self, sample_id: str, input_ids: torch.Tensor,
                      config_name: str) -> dict:
        """PPL 评估：单 chunk 前向（经压缩 cache 路径），返回 nll 和与 token 数。"""
        self.set_mode(config_name)
        torch.cuda.reset_peak_memory_stats()
        cache = self.factory.create(config_name)
        out = self.model(input_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        labels = input_ids[:, 1:]
        # 分块交叉熵：全词表 logits 的 FP32 物化会爆显存（248K 词表）
        nll = 0.0
        T = labels.shape[1]
        logits_shift = out.logits[:, :-1, :]  # 与 labels（右移一位）对齐
        for s in range(0, T, 512):
            lg = logits_shift[:, s:s + 512, :].float()
            lb = labels[:, s:s + 512]
            nll += torch.nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), reduction="sum").item()
            del lg
        rec = {
            "experiment": self.experiment,
            "config": config_name,
            "sample_id": sample_id,
            "task": "wikitext2_ppl",
            "input_len": int(input_ids.shape[1]),
            "gen_len": 0,
            "score": nll,
            "metric": "nll_sum",
            "n_tokens": int(labels.numel()),
            "ttft_ms": None, "tpot_ms": None,
            "peak_mem_mib": torch.cuda.max_memory_allocated() / 2**20,
            "kv_equiv_bytes_per_token":
                32768.0 if config_name == "full" else cache.kv_equiv_bytes_per_token(),
            "merge_hit": None, "group_id": None, "seed": 42,
        }
        with open(self.out_jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self._done.add((self.experiment, sample_id, config_name))
        del cache, out
        torch.cuda.empty_cache()
        return rec


def unpatch_model(model) -> None:
    """恢复 8 个全注意力层的原生 forward。"""
    import types

    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
    n = 0
    for layer in model.model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn.forward = types.MethodType(Qwen3_5Attention.forward, attn)
            n += 1
    assert n == 8
