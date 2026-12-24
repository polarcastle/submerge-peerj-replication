"""T11 群组调度与并发 harness（增补实验说明书 Sec. 3 T11）。

职责：按同步群组（cohort）语义调度 E7/E8/E10 流水线——
组内成员串行 prefill（batch=1，16GB 约束）→ 组锚（主请求）选择（rev4 Sec 3.3：
组内谱能量最大者，先对 m 个成员预检谱能量后定锚并记录实际选择）→
嵌入粗筛（τ_e）+ 主夹角精判（τ，逐成员 s̄ 落盘）→ 命中则 Algorithm 1 编码入组
（merge_member 返回值记账；成员的 SVDCompressor.num_bytes() 在合并后会稠密过计
零填充残差，**禁用**——成员字节一律用 merge_member 返回值累加，同 scripts/e3_merge.py
口径）→ 未命中回退独立压缩 → 组内成员各自独立解码（批量并行：从合并存储重构
各成员 post-RoPE K/V 堆叠成批 + 逐成员 GDN 状态堆叠，走原生模型 SDPA 路径）→
字节/开销/并发指标采集。

记账（§6.1）：每成员 bytes_breakdown 七分量
  shared_basis_amortized + master_cache + deltaC_factors + residual_delta + residual_index
  + value_latent + private_value_basis
分量划分约定：
  - 主请求（组锚）：shared_basis_amortized = 其 Key 基字节（即共享基 Q_s，全组一份），
    master_cache = 其 num_bytes() 扣除共享 Key 基与逐请求 Value 基后的其余部分；
  - 命中成员：deltaC_factors = δC 二次 SVD 因子字节 + 超出主请求长度的尾部 Z_K 字节
    （tail 是稠密 Key 侧系数，归入此分量并在此注明），residual_delta = 稀疏残差行字节，
    value_latent = 成员各自 Z^V 字节（Value 潜变量不参与合并），residual_index = 选中行
    的跨头共享 int32 行号，private_value_basis = 逐请求 Value 基（全局校准基不重复计）；
  - 回退成员：master_cache = 其独立压缩 cache 的 num_bytes() 全额，其余分量 0
    （它自成单例组，基不共享，故不计入 shared_basis_amortized）。
对账断言：每成员七分量之和 == 其 req_bytes；全组七分量之和 == 组总等效字节
（master num_bytes + Σ merge_member 返回值 + Σ 回退 num_bytes），不等即 RuntimeError。

kv_dump（dump_kv=True，E8 离线扫 η 复用，不落原始 KV）：
  {dump_dir}/{cohort_id}/meta.json           组元数据（成员长度/命中/rc/口径说明）
  qs.pt                                      {layer: Q_s [H, d, rK] BF16}（每群组一份）
  master_C.pt                                {layer: C^(1)=主请求 Z^K [H, T1, rK] BF16}
  member_{idx:02d}_C.pt                      {layer: C^(i)=成员系数共享基坐标
                                             Z^K·(V_i^T Q_s)（rev4 Algorithm 2 的
                                             C^(i)=K^(i)Q_s 口径）[H, T_i, rK] BF16}
  member_{idx:02d}_resid.pt                  {layer: {"dev": [H, T_i] BF16, "idx": list[int]}}
                                             dev = merge_member 在线口径逐 token 残差范数
                                             （本次 η 下 δC 截断后），idx = η 基准档残差行选择
  落盘前断言磁盘余量 >= min_free_gib（默认 120 GiB，增补手册 T11 要点 3）。

断点续跑：逐成员 JSONL append（phase="prefill"）；重启按
(cohort_id, m, member_idx, eta) 四元组跳过；组全部成员已落盘且不需解码/缓存时，
run_group 直接从日志重建 GroupResult（caches=None，不能再 decode）。

负载对象为 duck-typed CohortRequest（手册 §3-T10 schema；本模块不 import
submerge.workloads.cohort，dict 或含同名属性的对象均可）。
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..constants import FULL_ATTN_LAYERS, SEED
from ..compress.accounting import BYTE_COMPONENTS
from ..merge.merger import (CompressedReq, merge_member,
                            pair_principal_angle_score)

STOP_TOKEN_MIN_ID = 248044  # 任一特殊 token id 即停（同基座 harness 口径）

DEFAULT_MERGE_CONFIG_PATH = "results/env/supplement/merge_config.json"
DEFAULT_RANK_TABLE_PATH = "results/env/supplement/rank_table_uniform.json"

# 增补口径默认值（merge_config.json 缺失时的兜底，与增补手册 §2.2 一致）
_DEFAULT_CFG = {"tau": 0.997, "tau_e": 0.8, "eta": 0.15, "eps": 0.9, "eps_c": 0.9}


# ---------------------------------------------------------------- 工具函数 ----

def _req_get(req, name: str, default=None):
    """duck-typed 取 CohortRequest 字段（dict 或属性对象皆可）。"""
    if isinstance(req, dict):
        return req.get(name, default)
    return getattr(req, name, default)


def _isolation_reject(member_request, master_request) -> bool:
    member_tenant = _req_get(member_request, "tenant_id", "tenant_public")
    master_tenant = _req_get(master_request, "tenant_id", "tenant_public")
    member_scope = _req_get(member_request, "system_scope_id", "default")
    master_scope = _req_get(master_request, "system_scope_id", "default")
    return bool(member_tenant != master_tenant or member_scope != master_scope)


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _iter_layers(cache):
    """统一遍历 cache.layers（DynamicCache 为 list，测试假 cache 为 dict）。"""
    layers = cache.layers
    if isinstance(layers, dict):
        return list(layers.items())
    return list(enumerate(layers))


def _layer_compressor(cache, layer_idx: int):
    """取指定全注意力层的 SVDCompressor（list/dict 两种 layers 容器兼容）。"""
    return cache.layers[layer_idx].compressor


def spectral_energy_per_token(cache) -> float:
    """组锚选择用谱能量：Σ_层 Σ_头 Σ σ²(pre-RoPE Key) / T（按 token 归一，免长度偏置）。"""
    total, n_tok = 0.0, 0
    for i, layer in _iter_layers(cache):
        comp = getattr(layer, "compressor", None)
        if comp is None or comp.singular_values is None:
            continue
        total += comp.singular_values.float().pow(2).sum().item()
        n_tok = max(n_tok, comp.n_tokens)
    return total / max(n_tok, 1)


def admit_by_budget(group_bytes: list[int], budget_bytes: float) -> int:
    """并发探针准入（num_bytes 逻辑口径）：按序准入，返回最多组数。

    至少准入 1 组（首组超预算也准入并留给物理校验记录）。
    """
    n, cum = 0, 0
    for gb in group_bytes:
        if n > 0 and cum + gb > budget_bytes:
            break
        cum += gb
        n += 1
    return n


def make_uniform_cache_factory(text_config,
                               rank_table_path: str = DEFAULT_RANK_TABLE_PATH):
    """从增补自备 uniform 秩表构造 cache 工厂（逐请求 Value 基，rev4 推荐操作点）。

    返回 callable() -> SubMergeCache（每次调用新建）。断言 allocation=="uniform"。
    """
    from ..cache.submerge_cache import SubMergeCache

    meta = json.load(open(rank_table_path))
    assert meta["allocation"] == "uniform", "增补实验要求均匀逐层分配（rev4 口径）"
    rt = {int(l): r for l, r in meta["layers"].items()}
    layers = sorted(rt)

    def factory() -> SubMergeCache:
        return SubMergeCache(text_config, layers, mode="svd",
                             rank_table=rt, value_basis=None)

    return factory


def _move_cache(cache, device) -> None:
    """把 cache 内全部状态搬到 device（全注意力层压缩机 + GDN 层 conv/recurrent 态）。"""
    for _, layer in _iter_layers(cache):
        comp = getattr(layer, "compressor", None)
        if comp is not None:
            for name in ("Z_K", "Z_V", "key_basis", "value_basis_used",
                         "residual_k", "residual_v"):
                t = getattr(comp, name, None)
                if isinstance(t, torch.Tensor):
                    setattr(comp, name, t.to(device))
            continue
        for name in ("keys", "values"):
            t = getattr(layer, name, None)
            if isinstance(t, torch.Tensor):
                setattr(layer, name, t.to(device))
        for name in ("conv_states", "recurrent_states"):
            states = getattr(layer, name, None)
            if states:
                for k in states:  # LinearAttentionLayer 的状态容器为 dict[state_idx, Tensor]
                    t = states[k]
                    if isinstance(t, torch.Tensor):
                        states[k] = t.to(device)


def private_value_basis_num_bytes(cache) -> int:
    total = 0
    for _, layer in _iter_layers(cache):
        comp = getattr(layer, "compressor", None)
        if comp is not None and comp.value_basis is None:
            basis = comp.value_basis_used
            if basis is not None:
                total += basis.numel() * basis.element_size()
    return total


def full_cache_num_bytes(cache, include_gdn: bool = False) -> int:
    total = 0
    for _, layer in _iter_layers(cache):
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if isinstance(tensor, torch.Tensor):
                total += tensor.numel() * tensor.element_size()
        if include_gdn:
            for name in ("conv_states", "recurrent_states"):
                states = getattr(layer, name, None)
                if states:
                    for tensor in states.values():
                        if isinstance(tensor, torch.Tensor):
                            total += tensor.numel() * tensor.element_size()
    return int(total)


# ---------------------------------------------------------------- 数据结构 ----

@dataclass
class MemberState:
    """组内一个成员的处理状态（prefill/判定/记账/解码输入）。"""
    request: object
    member_idx: int
    cache: object = None                 # SubMergeCache（或测试假 cache）；日志重建时为 None
    req: CompressedReq | None = None
    group_role: str = "master"           # master | merged | fallback
    merge_hit: bool = False
    policy_reject: bool = False
    s_bar: float | None = None
    s_bar_per_layer: dict | None = None
    coarse_recall_pass: bool | None = None
    spectral_energy: float = 0.0
    input_len: int = 0
    req_bytes: int = 0
    breakdown: dict = field(default_factory=lambda: {k: 0 for k in BYTE_COMPONENTS})
    deltaC_rank_rc: int | None = None
    decision_overhead: dict = field(default_factory=lambda: {
        "embedding_ms": None, "principal_angle_ms": None, "prefill_ms": None})
    next_token: int | None = None        # prefill 末位 logits 的贪婪 next token
    # dump 暂存（CPU）：共享基坐标系数 C^(i)（= Z^K·(V_iᵀQ_s)）与残差范数/行索引
    C_pre_merge: dict | None = None
    resid_dump: dict | None = None
    layer_mask: dict[int, bool] | None = None
    layer_bytes: dict[int, dict] | None = None


@dataclass
class GroupResult:
    cohort_id: str
    m: int
    eta: float
    master_idx: int
    members: list[MemberState]
    group_total_bytes: int
    group_total_tokens: int
    records: list[dict] = field(default_factory=list)

    def kv_equiv_bytes_per_token(self) -> float:
        return self.group_total_bytes / max(self.group_total_tokens, 1)

    def bytes_breakdown_sum(self) -> dict:
        out = {k: 0 for k in BYTE_COMPONENTS}
        for st in self.members:
            for k in BYTE_COMPONENTS:
                out[k] += int(st.breakdown.get(k, 0))
        return out

    def logical_bytes_at_seq_len(self, seq_len: int) -> float:
        """并发探针用：按实测组内等效每 token 字节 × m × seq_len 折算。"""
        return self.kv_equiv_bytes_per_token() * len(self.members) * seq_len

    def has_caches(self) -> bool:
        return all(st.cache is not None for st in self.members)

    def merge_hit_rate(self) -> float:
        n = len(self.members)
        return sum(1 for st in self.members if st.merge_hit) / max(n, 1)


# ---------------------------------------------------------------- Harness ----

class CohortHarness:
    """T11 群组调度与并发 harness（接口签名按增补手册 §3-T11）。

    model/tokenizer 可为 None（单元测试注入 prefill_fn/embed_fn 的 CPU 合成路径；
    此时 decode_group/concurrency_probe 的解码阶段不可用）。
    merger：合并判据配置来源——None 时读 merge_config_path（缺省增补自备
    results/env/supplement/merge_config.json）；dict 或带 tau/tau_e/eta/eps_c
    属性的对象则直接取用。
    include_prefill_token：是否在 output_ids 中包含 prefill 首个 token；默认 False 保持
    E7–E9 冻结口径，rev7 参考标签/单请求对账必须显式设为 True。
    cache_factory：callable() -> 每请求新建压缩 cache；None 且 model 非 None 时
    用 make_uniform_cache_factory（增补 uniform 秩表 + 逐请求 Value 基）。
    layer_mask_fn(member, master)：可选逐层合并掩码，只能在请求级判据接受后缩小合并范围；
    返回 dict 必须覆盖每个全注意力层，E12 用于部分层合并与逐层字节记账。
    tenant_id/system_scope_id 不同的成员在嵌入与掩码前直接回退独立 SVD，policy_reject 落盘。
    """

    def __init__(self, model, tokenizer, merger=None, cache_factory=None,
                 kv_budget_gib: float = 6.5,
                 dump_kv: bool = False, dump_dir: str = "data/cohort/kv_dump",
                 embed_fn=None, prefill_fn=None,
                 out_jsonl: str | None = None, experiment: str = "e7_cohort",
                 merge_config_path: str | None = DEFAULT_MERGE_CONFIG_PATH,
                 min_free_gib: float = 120.0,
                 use_chat_template: bool = True,
                 max_input_tokens: int | None = None,
                 coarse_embed_field: str = "prompt_text", forced: bool = False,
                 include_prefill_token: bool = False, layer_mask_fn=None):
        self.model, self.tok = model, tokenizer
        self.kv_budget_gib = kv_budget_gib
        self.dump_kv = dump_kv
        self.dump_dir = Path(dump_dir)
        self.min_free_gib = min_free_gib
        self.embed_fn = embed_fn
        self.prefill_fn = prefill_fn
        self.use_chat_template = use_chat_template
        self.max_input_tokens = max_input_tokens
        self.forced = bool(forced)
        self.include_prefill_token = bool(include_prefill_token)
        self.layer_mask_fn = layer_mask_fn
        # 粗筛嵌入口径（2026-08-25 口径修正）：request 级完整 prompt 文本。
        # 依据：rev4 Sec 3.3 原文为 "request-level embedding"；增补手册 §5.1
        # 失败排查明确指示"嵌入是否吃满 8K 文档全文"。E3 冻结流水线是
        # question-only 嵌入（scripts/e3_merge.py:293，既有数据不动）；cohort
        # 场景的改写模板（cohort_para_v1）禁止 8 词以上复用，问句嵌入对本场景
        # 失真（m=32 单组实测 18/31 粗筛误拒、精判零拒绝，见 NOTES.md 条目 39）。
        # 已知事实：BGE bge-base-en-v1.5 上限 512 token，长 prompt 被截断到头部
        # ——群组成员共享同一文档，头部嵌入近乎一致，粗筛召回恢复 ≈1；跨文档对
        # 头部内容不同，仍可分。τ_e=0.8 冻结不动。
        # coarse_embed_field="question_text" 仅供 E9 分析对照用，默认不得改。
        assert coarse_embed_field in ("prompt_text", "question_text")
        self.coarse_embed_field = coarse_embed_field
        self.experiment = experiment
        self.out_jsonl = Path(out_jsonl) if out_jsonl else None
        if self.out_jsonl:
            self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._done = self._load_done()
        self._patched = False
        self._bge = None

        # ---- 判据参数解析：显式 merger > merge_config 文件 > 内置默认 ----
        cfg = dict(_DEFAULT_CFG)
        if merge_config_path and Path(merge_config_path).exists():
            cfg.update(json.load(open(merge_config_path)))
        if merger is not None:
            if isinstance(merger, dict):
                cfg.update({k: v for k, v in merger.items() if k in cfg})
            else:
                for k in cfg:
                    if hasattr(merger, k):
                        cfg[k] = getattr(merger, k)
        self.tau, self.tau_e, self.eta = cfg["tau"], cfg["tau_e"], cfg["eta"]
        self.eps, self.eps_c = cfg["eps"], cfg["eps_c"]

        if cache_factory is not None:
            self.cache_factory = cache_factory
        elif model is not None:
            text_cfg = getattr(model.config, "text_config", model.config)
            self.cache_factory = make_uniform_cache_factory(text_cfg)
        else:
            self.cache_factory = None

        if self.dump_kv:
            self._assert_disk_space()

    # ---------------- 断点续跑 ----------------
    def _load_done(self) -> set[tuple]:
        done = set()
        if self.out_jsonl and self.out_jsonl.exists():
            for line in open(self.out_jsonl):
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if r.get("phase", "prefill") != "prefill":
                    continue
                done.add((r.get("cohort_id"), r.get("group_size_m"),
                          r.get("member_idx"), r.get("eta")))
        return done

    def is_member_done(self, cohort_id: str, m: int, member_idx: int, eta: float) -> bool:
        return (cohort_id, m, member_idx, eta) in self._done

    def _group_fully_logged(self, cohort: list, m: int, eta: float) -> bool:
        cohort_id = _req_get(cohort[0], "cohort_id")
        return all(self.is_member_done(cohort_id, m, _req_get(r, "member_idx", i), eta)
                   for i, r in enumerate(cohort[:m]))

    def _append_record(self, rec: dict) -> None:
        if self.out_jsonl is None:
            return
        with open(self.out_jsonl, "a") as f:
            f.write(json.dumps(_json_safe(rec), ensure_ascii=False) + "\n")
        if rec.get("phase", "prefill") == "prefill":
            self._done.add((rec["cohort_id"], rec["group_size_m"],
                            rec["member_idx"], rec["eta"]))

    # ---------------- 模型 patch 管理 ----------------
    def _ensure_patched(self) -> None:
        if self.model is not None and not self._patched:
            from ..cache.submerge_cache import patch_model
            patch_model(self.model, mode="svd")
            self._patched = True

    def _ensure_unpatched(self) -> None:
        if self.model is not None and self._patched:
            from .harness import unpatch_model
            unpatch_model(self.model)
            self._patched = False

    @property
    def _device(self) -> str:
        """模型运行设备（CPU smoke 时自动退化为 cpu）。"""
        if self.model is None:
            return "cpu"
        return "cuda" if next(self.model.parameters()).is_cuda else "cpu"

    def _sync(self) -> None:
        if self._device == "cuda":
            torch.cuda.synchronize()

    def _empty_cache(self) -> None:
        if self._device == "cuda":
            torch.cuda.empty_cache()

    # ---------------- prefill / 嵌入 ----------------
    def _to_ids(self, text: str) -> torch.Tensor:
        if self.use_chat_template:
            enc = self.tok.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True, enable_thinking=False,
                tokenize=True, return_dict=True)
            ids = enc["input_ids"]
            if ids and isinstance(ids[0], int):
                ids = [ids]
            ids = torch.tensor(ids, dtype=torch.long)
        else:
            ids = torch.tensor([self.tok.encode(text)], dtype=torch.long)
        if self.max_input_tokens and ids.shape[1] > self.max_input_tokens:
            half = self.max_input_tokens // 2
            ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
        return ids

    def _prefill_member(self, req) -> tuple[object, float, int | None]:
        """返回 (cache, prefill_ms, next_token)。测试经 prefill_fn 注入合成路径。"""
        if self.prefill_fn is not None:
            return self.prefill_fn(req)
        self._ensure_patched()
        ids = self._to_ids(_req_get(req, "prompt_text")).to(self._device)
        cache = self.cache_factory()
        self._sync()
        t0 = time.perf_counter()
        out = self.model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        self._sync()
        prefill_ms = (time.perf_counter() - t0) * 1000
        next_token = int(out.logits[:, -1, :].argmax(-1).item())
        del out, ids
        self._empty_cache()
        return cache, prefill_ms, next_token

    def _embed(self, req) -> np.ndarray:
        # 粗筛嵌入输入口径见 __init__ 注释：默认完整 prompt_text（request-level）；
        # question_text 仅作 E9 对照与缺字段兜底。
        text = _req_get(req, self.coarse_embed_field) or _req_get(req, "prompt_text")[:512]
        if self.embed_fn is not None:
            return np.asarray(self.embed_fn(text), dtype=np.float64)
        if self._bge is None:
            from sentence_transformers import SentenceTransformer
            self._bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device=self._device)
        return np.asarray(self._bge.encode([text], normalize_embeddings=True,
                                           show_progress_bar=False))[0]

    # ---------------- 组锚选择 ----------------
    @staticmethod
    def _select_master(states: list[MemberState]) -> int:
        """rev4 Sec 3.3：组内谱能量（每 token Σσ²）最大者为组锚；平手取序号小者。"""
        energies = [st.spectral_energy for st in states]
        return max(range(len(states)), key=lambda i: (energies[i], -i))

    # ---------------- 主流水线 ----------------
    @torch.inference_mode()
    def run_group(self, cohort: list, m: int, eta: float | None = None,
                  decode_max_new_tokens: int | None = None,
                  require_caches: bool = False,
                  decode_micro_batch: int = 4,
                  master_request_id: str | None = None) -> GroupResult:
        """取 cohort[:m] 跑完整 prefill→判定→合并→记账流水线（手册 §3-T11）。

        组内成员全部已落盘且不需解码/缓存时，直接从 JSONL 重建（断点续跑）。
        master_request_id 用于重放有方向的冻结计划；None 时保持谱能量选锚旧行为。
        """
        eta = self.eta if eta is None else float(eta)
        members_req = list(cohort[:m])
        assert members_req, "cohort 为空"
        cohort_id = _req_get(members_req[0], "cohort_id")

        if (not require_caches and decode_max_new_tokens is None
                and self._group_fully_logged(cohort, m, eta)):
            group = self._group_result_from_log(cohort_id, m, eta, members_req)
            if master_request_id is not None:
                actual = next(st for st in group.members if st.group_role == "master")
                if str(_req_get(actual.request, "request_id")) != master_request_id:
                    raise ValueError("logged group master differs from master_request_id")
            return group

        dev = self._device

        # ---- 阶段 1：逐成员 prefill（batch=1 串行），预检谱能量 ----
        # 显存纪律（E7 OOM 修复）：每个成员 prefill + 谱能量登记后立即 offload 到
        # CPU——stage-1 只需谱能量定锚，无需任何成员的 GPU 张量；否则 m 个压缩
        # cache（≈143 MiB/成员 @8K，含 GDN 态）全程驻留，m=32 时 ≈4.6 GiB 物理
        # 驻留叠加权重直接顶破 16 GiB 红线。合并/判定时再按需载回（merge_member
        # 与主夹角判分均兼容 CPU 驻留，见 _merge_into_master 的 _move_cache）。
        states: list[MemberState] = []
        for i, req in enumerate(members_req):
            cache, prefill_ms, next_token = self._prefill_member(req)
            st = MemberState(
                request=req,
                member_idx=int(_req_get(req, "member_idx", i)),
                cache=cache,
                input_len=cache.get_seq_length(),
                spectral_energy=spectral_energy_per_token(cache),
                next_token=next_token,
            )
            st.decision_overhead["prefill_ms"] = prefill_ms
            comps = {l: _layer_compressor(cache, l) for l in cache.full_attn_layers
                     if hasattr(cache.layers[l], "compressor")}
            st.req = CompressedReq(str(_req_get(req, "request_id")),
                                   str(_req_get(req, "question_text") or ""), comps)
            states.append(st)
            _move_cache(cache, "cpu")   # prefill 后即释放 GPU 驻留（记账不受影响）
            self._empty_cache()

        # ---- 阶段 2：默认按谱能量定锚；冻结计划可显式指定 master ----
        if master_request_id is None:
            master_pos = self._select_master(states)
        else:
            matches = [i for i, st in enumerate(states)
                       if str(_req_get(st.request, "request_id")) == master_request_id]
            if len(matches) != 1:
                raise ValueError("master_request_id must identify exactly one cohort member")
            master_pos = matches[0]
        master = states[master_pos]
        master.group_role = "master"
        _move_cache(master.cache, dev)

        # ---- 阶段 3：主请求 embedding（粗筛基准） ----
        t0 = time.perf_counter()
        master_emb = self._embed(master.request)
        master.decision_overhead["embedding_ms"] = (time.perf_counter() - t0) * 1000
        self._finalize_master(master)
        shared_layers = set() if self.layer_mask_fn is not None else None

        # ---- 阶段 4：逐成员两级判定 + 合并/回退 + 记账 ----
        for i, st in enumerate(states):
            if i == master_pos:
                continue
            st.policy_reject = _isolation_reject(st.request, master.request)
            if st.policy_reject:
                st.coarse_recall_pass = False
                st.s_bar = None
                st.decision_overhead["principal_angle_ms"] = 0.0
                t0 = time.perf_counter()
                self._fallback_independent(st)
                st._merge_ms = (time.perf_counter() - t0) * 1000
                self._append_member_record(st, cohort_id, m, eta, master)
                _move_cache(st.cache, "cpu")
                self._empty_cache()
                continue
            t0 = time.perf_counter()
            emb = self._embed(st.request)
            st.decision_overhead["embedding_ms"] = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            coarse_pass = bool(float(emb @ master_emb) >= self.tau_e)
            st.coarse_recall_pass = coarse_pass
            if coarse_pass:
                s_bar, per_layer = pair_principal_angle_score(
                    st.req, master.req, list(st.cache.full_attn_layers
                                           if hasattr(st.cache, "full_attn_layers")
                                           else FULL_ATTN_LAYERS))
                st.s_bar, st.s_bar_per_layer = float(s_bar), per_layer
            st.decision_overhead["principal_angle_ms"] = (time.perf_counter() - t0) * 1000

            accepted = coarse_pass and st.s_bar is not None and st.s_bar >= self.tau
            layer_mask = None
            if accepted and self.layer_mask_fn is not None:
                self._sync()
                t0 = time.perf_counter()
                layer_mask = self.layer_mask_fn(st, master)
                layers = list(st.cache.full_attn_layers)
                if not isinstance(layer_mask, dict) or set(layer_mask) != set(layers):
                    raise ValueError("layer_mask must cover every full-attention layer exactly once")
                layer_mask = {layer: bool(layer_mask[layer]) for layer in layers}
                self._sync()
                st.decision_overhead["layer_mask_fn_ms"] = (time.perf_counter() - t0) * 1000
                st.layer_mask = layer_mask
                shared_layers.update(layer for layer, keep in layer_mask.items() if keep)
                accepted = any(layer_mask.values())
            if accepted:
                t0 = time.perf_counter()
                self._merge_into_master(st, master, eta, dev, layer_mask=layer_mask)
                st._merge_ms = (time.perf_counter() - t0) * 1000
            else:
                t0 = time.perf_counter()
                self._fallback_independent(st)
                st._merge_ms = (time.perf_counter() - t0) * 1000
            # 合并/回退记账完成后落盘该成员记录（断点续跑逐成员 append）
            self._append_member_record(st, cohort_id, m, eta, master)
            _move_cache(st.cache, "cpu")
            self._empty_cache()

        # 主请求记录（含 shared_basis_amortized/master_cache 分量）
        if shared_layers is not None:
            self._finalize_master(master, shared_layers=shared_layers)
        self._append_member_record(master, cohort_id, m, eta, master)
        _move_cache(master.cache, "cpu")
        self._empty_cache()

        group = self._build_group_result(cohort_id, m, eta, master_pos, states)
        self._reconcile_bytes(group)          # 七分量对账断言（不等即报警）
        if self.dump_kv:
            self._dump_group(group)
        if decode_max_new_tokens is not None:
            self.decode_group(group, decode_max_new_tokens,
                              micro_batch=decode_micro_batch)
        return group

    # ---------------- 记账 ----------------
    def _finalize_master(self, st: MemberState, shared_layers=None) -> None:
        """主请求：shared_basis_amortized = Key 基（即 Q_s）字节；其余入 master_cache。"""
        total = st.cache.num_bytes()
        layers = set(st.cache.full_attn_layers)
        shared_layers = layers if shared_layers is None else set(shared_layers)
        if not shared_layers <= layers:
            raise ValueError("shared_layers must be a subset of full-attention layers")
        basis_bytes = 0
        for l in sorted(shared_layers):
            kb = _layer_compressor(st.cache, l).key_basis
            if isinstance(kb, torch.Tensor):
                basis_bytes += kb.numel() * kb.element_size()
        st.req_bytes = int(total)
        st.breakdown = {k: 0 for k in BYTE_COMPONENTS}
        private_value_bytes = int(private_value_basis_num_bytes(st.cache))
        st.breakdown["shared_basis_amortized"] = int(basis_bytes)
        st.breakdown["private_value_basis"] = private_value_bytes
        st.breakdown["master_cache"] = int(total) - int(basis_bytes) - private_value_bytes

    def _merge_into_master(self, st: MemberState, master: MemberState,
                           eta: float, dev: str, layer_mask=None) -> None:
        """Algorithm 1 编码入组：逐层 merge_member，返回值记账（禁 num_bytes 稠密过计）。

        分量拆分来自 merge_member(breakdown=...)：deltaC_factors 含尾部 Z_K；
        dump_kv 时 C^(i) 取 breakdown 的 C_shared（共享基坐标系数）。
        basis_transition=True（2026-08-25 修复）：成员系数先经 V_i^T Q_s 过渡到共享基
        坐标再算 δC——rev4 Algorithm 2 的 C^(i)=K^(i)Q_s 口径；无过渡时 E7 cohort
        8K 文档的子空间内旋转使 δC 满载旋转能量（δ/‖Z‖≈1，全秩也不可救），
        实测重构 rel_err 0.63–0.98、merge 臂质量退化（NOTES 条目 41）。
        """
        _move_cache(st.cache, dev)
        layers = list(master.cache.full_attn_layers)
        if layer_mask is not None and set(layer_mask) != set(layers):
            raise ValueError("layer_mask must cover every full-attention layer exactly once")
        if layer_mask is not None:
            st.layer_bytes = {}
        member_bytes = 0
        bd_sum = {"master_cache": 0, "deltaC_factors": 0, "residual_delta": 0,
                  "residual_index": 0, "value_latent": 0, "private_value_basis": 0}
        rc = None
        C_pre, resid = {}, {}
        for l in layers:
            pc = _layer_compressor(master.cache, l)
            mc = _layer_compressor(st.cache, l)
            independent_bytes = int(mc.num_bytes())
            if layer_mask is not None and not layer_mask[l]:
                member_bytes += independent_bytes
                private_value_bytes = (mc.value_basis_used.numel() * mc.value_basis_used.element_size()
                                       if mc.value_basis is None else 0)
                bd_sum["master_cache"] += independent_bytes - private_value_bytes
                bd_sum["private_value_basis"] += private_value_bytes
                st.layer_bytes[l] = {"role": "independent",
                                     "independent_bytes": independent_bytes,
                                     "stored_bytes": independent_bytes,
                                     "master_cache": independent_bytes - private_value_bytes,
                                     "private_value_basis": private_value_bytes}
                continue
            bd: dict = {}
            stored_bytes = int(merge_member(pc, mc, eta, breakdown=bd,
                                            basis_transition=True))
            member_bytes += stored_bytes
            delta_c_bytes = bd["deltaC_factors"] + bd["tail_bytes"]
            bd_sum["deltaC_factors"] += delta_c_bytes
            bd_sum["residual_delta"] += bd["residual_delta"]
            bd_sum["residual_index"] += bd["residual_index"]
            bd_sum["value_latent"] += bd["value_latent"]
            bd_sum["private_value_basis"] += bd["private_value_basis"]
            rc = bd["delta_rank_rc"]
            if st.layer_bytes is not None:
                st.layer_bytes[l] = {"role": "merged",
                                     "independent_bytes": independent_bytes,
                                     "stored_bytes": stored_bytes,
                                     "master_cache": 0,
                                     "deltaC_factors": delta_c_bytes,
                                     "residual_delta": bd["residual_delta"],
                                     "residual_index": bd["residual_index"],
                                     "value_latent": bd["value_latent"],
                                     "private_value_basis": bd["private_value_basis"],
                                     "delta_rank_rc": rc}
            if self.dump_kv:
                C_pre[l] = bd["C_shared"].detach().to("cpu", torch.bfloat16)
                resid[l] = {"dev": bd["dev"].detach().to("cpu", torch.bfloat16),
                            "idx": [int(x) for x in bd["residual_row_idx"]]}
        st.group_role, st.merge_hit = "merged", True
        st.req_bytes = int(member_bytes)
        st.deltaC_rank_rc = rc
        st.breakdown = {k: 0 for k in BYTE_COMPONENTS}
        st.breakdown.update(bd_sum)
        st.C_pre_merge, st.resid_dump = C_pre, resid

    def _fallback_independent(self, st: MemberState) -> None:
        """未命中：回退独立压缩（cache 原样保留；bytes 用 num_bytes，无残差不过计）。"""
        total = int(st.cache.num_bytes())
        st.group_role, st.merge_hit = "fallback", False
        st.req_bytes = total
        st.breakdown = {k: 0 for k in BYTE_COMPONENTS}
        private_value_bytes = int(private_value_basis_num_bytes(st.cache))
        st.breakdown["private_value_basis"] = private_value_bytes
        st.breakdown["master_cache"] = total - private_value_bytes

    def _reconcile_bytes(self, group: GroupResult) -> None:
        """对账断言（§6.1 约束）：每成员七分量之和=req_bytes；全组之和=组总字节。"""
        for st in group.members:
            s = sum(int(st.breakdown.get(k, 0)) for k in BYTE_COMPONENTS)
            assert s == st.req_bytes, \
                f"成员 {st.member_idx} 七分量 {s} != req_bytes {st.req_bytes}"
        total = sum(st.req_bytes for st in group.members)
        assert total == group.group_total_bytes
        five = group.bytes_breakdown_sum()
        s5 = sum(five.values())
        if s5 != group.group_total_bytes:
            raise RuntimeError(
                f"七分量对账失败：Σ分量={s5} != 组总字节={group.group_total_bytes} "
                f"（cohort={group.cohort_id}, m={group.m}, eta={group.eta}）")

    @staticmethod
    def release_group(group: "GroupResult") -> None:
        """显式释放组内全部 cache/中间张量引用（宿主内存纪律：准入判定/解码后调用）。

        成员 cache 含压缩潜变量与合并态稠密 residual_k（≈175 MiB/成员 @8K）；
        st.req（CompressedReq）持有同一批 compressor 引用，须一并断开。
        释放后 bytes 标量字段（req_bytes/input_len/breakdown）保留可读，
        但该 GroupResult 不可再用于解码或 dump。
        """
        for st in group.members:
            st.cache = None
            st.req = None
            st.C_pre_merge = None
            st.resid_dump = None

    def _build_group_result(self, cohort_id: str, m: int, eta: float,
                            master_pos: int, states: list[MemberState]) -> GroupResult:        return GroupResult(
            cohort_id=cohort_id, m=m, eta=eta,
            master_idx=states[master_pos].member_idx,
            members=states,
            group_total_bytes=sum(st.req_bytes for st in states),
            group_total_tokens=sum(st.input_len for st in states),
        )

    # ---------------- 记录（§6.1 schema） ----------------
    def _member_record(self, st: MemberState, cohort_id: str, m: int,
                       eta: float, master: MemberState) -> dict:
        equiv_bpt = st.req_bytes / max(st.input_len, 1)
        compressors = []
        if st.cache is not None:
            for layer in st.cache.full_attn_layers:
                compressor = getattr(st.cache.layers[layer], "compressor", None)
                if compressor is not None:
                    compressors.append(compressor)
        bit_widths = sorted({int(getattr(comp, "bits", getattr(st.cache, "quant_bits", None)))
                             for comp in compressors
                             if getattr(comp, "bits", getattr(st.cache, "quant_bits", None)) is not None})
        rec = {
            "experiment": self.experiment,
            "phase": "prefill",
            "config": "cohort_merge",
            "sample_id": str(_req_get(st.request, "request_id")),
            "task": _req_get(st.request, "task"),
            "cohort_id": cohort_id,
            "group_id": cohort_id,
            "group_size_m": m,
            "member_idx": st.member_idx,
            "role": _req_get(st.request, "role"),
            "group_role": st.group_role,
            "is_master": st is master,
            "merge_hit": st.merge_hit,
            "s_bar": st.s_bar,
            "s_bar_per_layer": st.s_bar_per_layer,
            "coarse_recall_pass": st.coarse_recall_pass,
            "input_len": st.input_len,
            "req_bytes": st.req_bytes,
            "kv_equiv_bytes_per_token": equiv_bpt,
            "bytes_breakdown": {k: int(st.breakdown.get(k, 0)) for k in BYTE_COMPONENTS},
            "deltaC_rank_rc": st.deltaC_rank_rc,
            "eta": eta,
            "decision_overhead": dict(st.decision_overhead),
            "quant_bits": bit_widths[0] if len(bit_widths) == 1 else (bit_widths or None),
            "cache_mode": getattr(st.cache, "mode", None),
            "kivi_group_size": getattr(st.cache, "kivi_group_size", None),
            "kivi_residual_length": getattr(st.cache, "kivi_residual_length", None),
            "false_merge_label": None,
            "forced": self.forced,
            "decode_micro_batch": None,
            "reconstruct_overhead_ms": None,
            "spectral_energy": st.spectral_energy,
            "seed": SEED,
        }
        if st.policy_reject:
            rec["policy_reject"] = True
        if st.layer_mask is not None:
            rec["layer_mask"] = {str(layer): keep for layer, keep in st.layer_mask.items()}
        if st.layer_bytes is not None:
            rec["layer_bytes"] = {str(layer): values for layer, values in st.layer_bytes.items()}
        return rec

    def _append_member_record(self, st: MemberState, cohort_id: str, m: int,
                              eta: float, master: MemberState) -> None:
        rec = self._member_record(st, cohort_id, m, eta, master)
        st._record = rec  # 供 GroupResult.records
        if self.is_member_done(cohort_id, m, st.member_idx, eta):
            return  # 断点续跑：已完成成员不重复 append
        self._append_record(rec)

    def _group_result_from_log(self, cohort_id: str, m: int, eta: float,
                               members_req: list) -> GroupResult:
        """断点续跑快速路径：从 JSONL 记录重建 GroupResult（caches=None）。"""
        recs = {}
        for line in open(self.out_jsonl):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if (r.get("phase", "prefill") == "prefill"
                    and r.get("cohort_id") == cohort_id
                    and r.get("group_size_m") == m and r.get("eta") == eta):
                recs[r["member_idx"]] = r  # 同名后者覆盖（重复 append 兜底）
        states = []
        for i, req in enumerate(members_req):
            midx = int(_req_get(req, "member_idx", i))
            r = recs[midx]
            st = MemberState(
                request=req, member_idx=midx, cache=None,
                group_role=r["group_role"], merge_hit=r["merge_hit"],
                policy_reject=r.get("policy_reject", False),
                s_bar=r["s_bar"], coarse_recall_pass=r["coarse_recall_pass"],
                spectral_energy=r.get("spectral_energy", 0.0),
                input_len=r["input_len"], req_bytes=r["req_bytes"],
                breakdown={k: int(v) for k, v in r["bytes_breakdown"].items()},
                deltaC_rank_rc=r["deltaC_rank_rc"],
                decision_overhead=r["decision_overhead"],
                layer_mask=({int(layer): keep for layer, keep in r["layer_mask"].items()}
                            if r.get("layer_mask") is not None else None),
                layer_bytes=({int(layer): values for layer, values in r["layer_bytes"].items()}
                             if r.get("layer_bytes") is not None else None),
            )
            st._record = r
            states.append(st)
        master_pos = next(i for i, st in enumerate(states) if st.group_role == "master")
        group = self._build_group_result(cohort_id, m, eta, master_pos, states)
        group.records = [st._record for st in states]
        self._reconcile_bytes(group)
        return group

    # ---------------- kv_dump（E8 复用中间产物） ----------------
    def _assert_disk_space(self) -> None:
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage(self.dump_dir).free / 2**30
        if free_gib < self.min_free_gib:
            raise RuntimeError(
                f"kv_dump 磁盘余量 {free_gib:.1f} GiB < 要求 {self.min_free_gib:.0f} GiB"
                f"（增补手册 T11 要点 3：>=120 GiB；不足时按序降级：子抽样落盘/放弃落盘）")

    def _dump_group(self, group: GroupResult) -> None:
        gdir = self.dump_dir / group.cohort_id
        gdir.mkdir(parents=True, exist_ok=True)
        meta_members = []
        # 主请求：Q_s（= 主请求 Key 基，全组一份）与 C^(1)（= 主请求 Z^K）
        master = next(st for st in group.members if st.group_role == "master")
        if master.cache is not None:
            qs, c1 = {}, {}
            for l in master.cache.full_attn_layers:
                comp = _layer_compressor(master.cache, l)
                qs[str(l)] = comp.key_basis.detach().to("cpu", torch.bfloat16)
                z_k = comp.Z_K
                assert isinstance(z_k, torch.Tensor), "kv_dump 要求非量化态"
                c1[str(l)] = z_k.detach().to("cpu", torch.bfloat16)
            torch.save(qs, gdir / "qs.pt")
            torch.save(c1, gdir / "master_C.pt")
        for st in group.members:
            if st.group_role == "merged":
                torch.save({str(l): t for l, t in st.C_pre_merge.items()},
                           gdir / f"member_{st.member_idx:02d}_C.pt")
                torch.save({str(l): v for l, v in st.resid_dump.items()},
                           gdir / f"member_{st.member_idx:02d}_resid.pt")
            meta_members.append({
                "member_idx": st.member_idx, "n_tokens": st.input_len,
                "group_role": st.group_role, "merge_hit": st.merge_hit,
                "deltaC_rank_rc": st.deltaC_rank_rc,
            })
        meta = {
            "format": "submerge_kv_dump_v1",
            "cohort_id": group.cohort_id, "m": group.m, "eta": group.eta,
            "master_idx": group.master_idx,
            "layers": [int(l) for l in (master.cache.full_attn_layers
                                        if master.cache is not None else [])],
            "dev_semantics": ("merge_member 在线口径逐 token 残差范数（本次 η 下 δC "
                              "截断后 ||K_full - K_shared||_2，[H, T] BF16）；"
                              "idx = η 基准档残差行选择索引（sink+窗口+高偏差）"),
            "C_semantics": ("C^(i) = 成员系数的共享基坐标 Z^K·(V_i^T Q_s)（rev4 "
                            "Algorithm 2 的 C^(i)=K^(i)Q_s 口径，basis_transition 修复后；"
                            "[H, T, rK] BF16）"),
            "members": meta_members,
        }
        json.dump(meta, open(gdir / "meta.json", "w"), indent=2, ensure_ascii=False)

    # ---------------- 决策开销 ----------------
    @torch.inference_mode()
    def measure_decision_overhead(self, cohort: list, m: int) -> dict:
        """逐成员 embedding_ms / principal_angle_ms / prefill_ms 与占 prefill 比例。

        复用 run_group 流水线（不重跑 prefill 时走断点续跑日志），
        输出开销占 prefill 比例随组规模前缀 k=2..m 的序列（验证“与组规模无关”论断）。
        """
        t_wall0 = time.perf_counter()
        group = self.run_group(cohort, m)
        wall_ms = (time.perf_counter() - t_wall0) * 1000
        rows = []
        for st in group.members:
            oh = st.decision_overhead
            emb = oh.get("embedding_ms") or 0.0
            pa = oh.get("principal_angle_ms") or 0.0
            pre = oh.get("prefill_ms") or 0.0
            rows.append({
                "member_idx": st.member_idx, "group_role": st.group_role,
                "embedding_ms": emb, "principal_angle_ms": pa, "prefill_ms": pre,
                "merge_ms": getattr(st, "_merge_ms", None),
                "decision_ms": emb + pa,
                "ratio_vs_prefill": (emb + pa) / pre if pre > 0 else None,
            })
        # 随 m 的序列：非主请求成员按 member_idx 排序后逐前缀的均值占比
        non_master = sorted((r for r in rows if r["group_role"] != "master"),
                            key=lambda r: r["member_idx"])
        ratio_vs_m = []
        for k in range(1, len(non_master) + 1):
            sub = non_master[:k]
            pre_sum = sum(r["prefill_ms"] for r in sub)
            dec_sum = sum(r["decision_ms"] for r in sub)
            ratio_vs_m.append({"k": k + 1,
                               "decision_over_prefill": dec_sum / pre_sum if pre_sum > 0 else None})
        return {"cohort_id": group.cohort_id, "m": m, "members": rows,
                "ratio_vs_m": ratio_vs_m, "wall_ms": wall_ms}

    # ---------------- 组内批量解码 ----------------
    @torch.inference_mode()
    def decode_group(self, group: GroupResult, max_new_tokens: int,
                     micro_batch: int = 4, stop_at_eos: bool = True) -> list[dict]:
        """组内成员各自独立解码（成员间不共享输出），支持批量并行。

        批量机制（手册 T11 要点 2 允许的路径）：从合并存储重构各成员 pre-RoPE K/V，
        施加 RoPE 后左 padding 堆叠成批，GDN 层 conv/recurrent 状态逐成员堆叠，
        走原生（未 patch）模型 SDPA 路径；重构开销单列 reconstruct_overhead_ms。
        """
        if self.model is None:
            raise RuntimeError("decode_group 需要真实模型（model=None 的合成路径不支持解码）")
        assert group.has_caches(), "日志重建的 GroupResult 无缓存，无法解码（需重跑 prefill）"
        return self._decode_members(group.members, max_new_tokens,
                                    micro_batch=micro_batch, stop_at_eos=stop_at_eos,
                                    group=group)

    @torch.inference_mode()
    def _decode_members(self, states: list[MemberState], n_steps: int,
                        micro_batch: int = 4, stop_at_eos: bool = True,
                        group: GroupResult | None = None,
                        groups: list[GroupResult] | None = None) -> list[dict]:
        # inference_mode 必须加在本方法上（而非仅依赖 decode_group 外层）：
        # 脚本直接调用本方法时若无装饰器会在 grad 模式解码，autograd 驻留
        # 每步 cache，实测泄漏 ≈2.2 GiB/次（1024 token 规模）且 empty_cache
        # 不回收（NOTES #36）。装饰器幂等，外层已包时不改变行为。
        was_patched = self._patched
        self._ensure_unpatched()
        results: list[dict] = []
        try:
            for s in range(0, len(states), max(1, micro_batch)):
                chunk = states[s:s + micro_batch]
                results.extend(self._decode_microbatch(
                chunk, n_steps, stop_at_eos,
                include_prefill_token=self.include_prefill_token))
        finally:
            if was_patched:
                self._ensure_patched()
        # 解码记录（phase="decode"，与 prefill 记录分列）
        if group is not None and groups is not None:
            raise ValueError("pass either group or groups, not both")
        decode_groups = [group] if group is not None else (groups or [])
        group_by_state = {id(st): g for g in decode_groups for st in g.members}
        if decode_groups and self.out_jsonl is not None:
            for st, res in zip(states, results):
                owner = group_by_state[id(st)]
                rec = self._member_record(st, owner.cohort_id, owner.m, owner.eta,
                                          next(x for x in owner.members
                                               if x.group_role == "master"))
                rec.update({
                    "phase": "decode",
                    "gen_len": res["gen_len"],
                    "tpot_ms": res["tpot_ms"],
                    "ttft_ms": None,
                    "peak_mem_mib": res["peak_mem_mib"],
                    "decode_micro_batch": res["decode_micro_batch"],
                    "reconstruct_overhead_ms": res["reconstruct_overhead_ms"],
                    "output_ids": res["output_ids"],
                })
                with open(self.out_jsonl, "a") as f:
                    f.write(json.dumps(_json_safe(rec), ensure_ascii=False) + "\n")
        return results

    def _decode_microbatch(self, chunk: list[MemberState], n_steps: int,
                           stop_at_eos: bool, include_prefill_token: bool = False) -> list[dict]:
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        model, dev = self.model, self._device
        text_model = model.model
        text_cfg = text_model.config
        rotary = text_model.rotary_emb
        B = len(chunk)

        # ---- 1) 逐成员从合并存储重构 post-RoPE K/V（计时，单列开销） ----
        self._sync()
        t_rec0 = time.perf_counter()
        per_member_rec_ms = []
        Ks, Vs, lens = [], [], []
        gdn_states: dict[int, dict[str, list]] = {}
        for st in chunk:
            _move_cache(st.cache, dev)
            t0 = time.perf_counter()
            K_list, V_list = {}, {}
            for l in st.cache.full_attn_layers:
                if getattr(st.cache, "_submerge_full_kv", False):
                    layer = st.cache.layers[l]
                    K_list[l], V_list[l] = layer.keys[0], layer.values[0]
                    continue
                comp = _layer_compressor(st.cache, l)
                K_pre, V_full = comp.reconstruct()           # [H, T, d] pre-RoPE
                T = K_pre.shape[1]
                pos = torch.arange(T, device=K_pre.device).view(1, 1, -1).expand(3, 1, -1)
                cos, sin = rotary(K_pre.unsqueeze(0), pos)
                K_rope, _ = apply_rotary_pos_emb(K_pre.unsqueeze(0), K_pre.unsqueeze(0),
                                                 cos, sin)
                K_list[l], V_list[l] = K_rope[0], V_full
            per_member_rec_ms.append((time.perf_counter() - t0) * 1000)
            Ks.append(K_list)
            Vs.append(V_list)
            lens.append(st.input_len)
            # GDN 层状态（逐成员收集，稍后堆叠）
            for j, layer in _iter_layers(st.cache):
                if j in set(st.cache.full_attn_layers):
                    continue
                conv = getattr(layer, "conv_states", None)
                rec = getattr(layer, "recurrent_states", None)
                if conv and conv[0] is not None and rec and rec[0] is not None:
                    e = gdn_states.setdefault(j, {"conv": [], "rec": []})
                    e["conv"].append(conv[0])
                    e["rec"].append(rec[0])
        T_max = max(lens)
        l0 = chunk[0].cache.full_attn_layers[0]
        H_kv, d_head = Ks[0][l0].shape[0], Ks[0][l0].shape[2]
        dtype = Ks[0][l0].dtype
        # ---- 2) 组装批量 DynamicCache：full-attn 左 padding 堆叠 + GDN 状态堆叠 ----
        new_cache = DynamicCache(config=text_cfg)
        for l in chunk[0].cache.full_attn_layers:
            Kb = torch.zeros(B, H_kv, T_max, d_head, dtype=dtype, device=dev)
            Vb = torch.zeros(B, H_kv, T_max, d_head, dtype=dtype, device=dev)
            for b in range(B):
                T = lens[b]
                Kb[b, :, T_max - T:] = Ks[b][l]
                Vb[b, :, T_max - T:] = Vs[b][l]
            new_cache.layers[l].update(Kb, Vb)
        for j, e in gdn_states.items():
            conv = torch.cat(e["conv"], dim=0)
            rec = torch.cat(e["rec"], dim=0)
            lay = new_cache.layers[j]
            lay.lazy_initialization(conv_states=conv, recurrent_states=rec)
            lay.conv_states[0].copy_(conv)
            lay.recurrent_states[0].copy_(rec)
            lay.has_previous_state[0] = True
        self._sync()
        rec_wall_ms = (time.perf_counter() - t_rec0) * 1000
        rec_per_member = [rec_wall_ms / B] * B  # 微批总量按成员平摊（含堆叠/建 cache）

        # ---- 3) 批量贪婪解码 ----
        mask = torch.zeros(B, T_max, dtype=torch.long, device=dev)
        for b in range(B):
            mask[b, T_max - lens[b]:] = 1
        cur = torch.tensor([[st.next_token] for st in chunk], dtype=torch.long, device=dev)
        gen: list[list[int]] = [[int(st.next_token)] if include_prefill_token else []
                                for st in chunk]
        finished = [bool(include_prefill_token and stop_at_eos
                         and st.next_token >= STOP_TOKEN_MIN_ID) for st in chunk]
        eos_id = int(self.tok.eos_token_id) if self.tok is not None else STOP_TOKEN_MIN_ID
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self._sync()
        t_dec0 = time.perf_counter()
        steps = 0
        forward_steps = max(n_steps - int(include_prefill_token), 0)
        if stop_at_eos and all(finished):
            forward_steps = 0
        for step in range(forward_steps):
            pos = torch.tensor([[lens[b] + len(gen[b]) - int(include_prefill_token)]
                                for b in range(B)],
                               dtype=torch.long, device=dev)
            mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device=dev)], dim=1)
            out = model(cur, attention_mask=mask, position_ids=pos,
                        past_key_values=new_cache, use_cache=True, logits_to_keep=1)
            new_cache = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
            steps += 1
            for b in range(B):
                if finished[b]:
                    nxt[b] = eos_id  # 已完成行继续喂 eos，输出忽略
                    continue
                tok_b = int(nxt[b].item())
                gen[b].append(tok_b)
                if stop_at_eos and tok_b >= STOP_TOKEN_MIN_ID:
                    finished[b] = True
            cur = nxt
            if stop_at_eos and all(finished):
                break
        self._sync()
        dec_wall_ms = (time.perf_counter() - t_dec0) * 1000
        peak_mib = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None
        tpot_ms = dec_wall_ms / max(steps, 1)   # 批量每 token 步延迟（微批口径）

        results = []
        for b, st in enumerate(chunk):
            results.append({
                "request_id": str(_req_get(st.request, "request_id")),
                "member_idx": st.member_idx,
                "gen_len": len(gen[b]),
                "output_ids": gen[b],
                "tpot_ms": tpot_ms,
                "decode_micro_batch": B,
                "reconstruct_overhead_ms": rec_per_member[b],
                "peak_mem_mib": peak_mib,
            })
        del new_cache, Ks, Vs, gdn_states
        for st in chunk:
            _move_cache(st.cache, "cpu")
        self._empty_cache()
        return results

    # ---------------- 并发探针 ----------------
    @torch.inference_mode()
    def concurrency_probe(self, cohorts: list, m: int, seq_len: int = 8192,
                          decode_tokens: int = 128, kv_budget_gib: float | None = None,
                          micro_batch: int = 4,
                          master_request_ids: dict[str, str] | None = None) -> dict:
        """§5.1(e)：按 num_bytes 逻辑口径准入最多群组，记录最大驻留序列数 +
        批量解码 decode_tokens 的 TPOT + 物理峰值显存（物理仅校验，逻辑为准）。

        解码吞吐测量为固定步数（不早停），与质量臂的 eos 早停口径分列。
        master_request_ids 可按 cohort_id 重放冻结 master；None 保持自动选锚。
        model=None（合成测试路径）时跳过解码，decode_skipped=True。
        """
        budget_gib = float(kv_budget_gib) if kv_budget_gib is not None else self.kv_budget_gib
        budget_bytes = budget_gib * 2**30

        def master_for(cohort):
            if master_request_ids is None:
                return None
            return master_request_ids.get(str(_req_get(cohort[0], "cohort_id")))

        # 第一遍：逻辑口径准入（已落盘的组走断点续跑日志快速路径，不重跑 prefill）。
        # 宿主内存纪律（2026-08-25 修复，NOTES 条目 42）：准入判定只需组字节，
        # 取字节后立即释放该组全部 cache/中间张量引用——此前 groups 列表常驻所有
        # 群组的 CPU cache（合并成员含稠密 residual_k，≈175 MiB/成员 @8K），
        # 逐档累积至 ≈126 GB 被系统 OOM-killer 杀死（dmesg 实证）。
        group_bytes = []
        for cohort in cohorts:
            g = self.run_group(cohort, m, master_request_id=master_for(cohort))
            group_bytes.append(g.logical_bytes_at_seq_len(seq_len))
            self.release_group(g)
            del g
        n_admit = admit_by_budget(group_bytes, budget_bytes)
        resident = sum(min(m, len(c)) for c in cohorts[:n_admit])
        logical_bytes = sum(group_bytes[:n_admit])

        result = {
            "m": m, "seq_len": seq_len, "kv_budget_gib": budget_gib,
            "admitted_groups": n_admit,
            "resident_sequences": resident,
            "logical_bytes": logical_bytes,
            "logical_bytes_per_seq": logical_bytes / max(resident, 1),
            "logical_kib_per_token": (logical_bytes / max(resident, 1)) / seq_len / 1024,
            "decode_tokens": decode_tokens,
            "decode_micro_batch": micro_batch,
            "tpot_ms": None, "tpot_per_seq_ms": None,
            "peak_mem_mib": None, "decode_skipped": True,
        }
        if self.model is None or resident == 0:
            return result
        # 第二遍：仅对准入组重建缓存解码（日志快速路径返回的组 caches=None），
        # 解码完毕立即释放——跨档不保留任何 cache 引用（NOTES 条目 42）
        admitted = [self.run_group(c, m, require_caches=True,
                                   master_request_id=master_for(c)) for c in cohorts[:n_admit]]
        states = [st for g in admitted for st in g.members]
        res = self._decode_members(states, decode_tokens, micro_batch=micro_batch,
                                   stop_at_eos=False, groups=admitted)
        for g in admitted:
            self.release_group(g)
        del admitted, states
        import gc
        gc.collect()
        self._empty_cache()
        peaks = [r["peak_mem_mib"] for r in res if r["peak_mem_mib"] is not None]
        result.update({
            "tpot_ms": sum(r["tpot_ms"] for r in res) / len(res),
            "tpot_per_seq_ms": sum(r["tpot_ms"] for r in res) / len(res) / micro_batch,
            "peak_mem_mib": max(peaks) if peaks else None,
            "decode_micro_batch": res[0]["decode_micro_batch"],
            "reconstruct_overhead_ms":
                sum(r["reconstruct_overhead_ms"] for r in res) / len(res),
            "decode_skipped": False,
        })
        return result


class FullKVCohortHarness(CohortHarness):
    """原生 DynamicCache 对照臂；复用 cohort 批量解码，不做跨请求合并。"""

    def __init__(self, model, tokenizer, **kwargs):
        if kwargs.get("dump_kv"):
            raise ValueError("FullKV cohort does not support compressed kv_dump")
        merger = dict(kwargs.pop("merger", {}) or {})
        merger.update({"tau": float("inf"), "tau_e": float("inf")})
        kwargs["merger"] = merger
        kwargs.setdefault("cache_factory", lambda: None)
        super().__init__(model, tokenizer, **kwargs)

    def _embed(self, req) -> np.ndarray:
        return np.zeros(1, dtype=np.float64)

    @torch.inference_mode()
    def _prefill_member(self, req) -> tuple[object, float, int | None]:
        if self.prefill_fn is not None:
            return self.prefill_fn(req)
        from ..cache.submerge_cache import unpatch_model
        unpatch_model(self.model)
        self._patched = False
        ids = self._to_ids(_req_get(req, "prompt_text")).to(self._device)
        self._sync()
        started = time.perf_counter()
        out = self.model(ids, use_cache=True, logits_to_keep=1)
        self._sync()
        prefill_ms = (time.perf_counter() - started) * 1000
        next_token = int(out.logits[:, -1, :].argmax(-1).item())
        cache = out.past_key_values
        cache.full_attn_layers = [i for i, layer in enumerate(self.model.model.layers)
                                  if getattr(layer, "self_attn", None) is not None]
        cache._submerge_full_kv = True
        del out, ids
        self._empty_cache()
        return cache, prefill_ms, next_token

    def _finalize_master(self, st: MemberState, shared_layers=None) -> None:
        total = full_cache_num_bytes(st.cache)
        st.req_bytes = total
        st.breakdown = {k: 0 for k in BYTE_COMPONENTS}
        private_value_bytes = int(private_value_basis_num_bytes(st.cache))
        st.breakdown["private_value_basis"] = private_value_bytes
        st.breakdown["master_cache"] = total - private_value_bytes

    def _fallback_independent(self, st: MemberState) -> None:
        total = full_cache_num_bytes(st.cache)
        st.group_role, st.merge_hit = "fallback", False
        st.req_bytes = total
        st.breakdown = {k: 0 for k in BYTE_COMPONENTS}
        private_value_bytes = int(private_value_basis_num_bytes(st.cache))
        st.breakdown["private_value_basis"] = private_value_bytes
        st.breakdown["master_cache"] = total - private_value_bytes

    def _member_record(self, st: MemberState, cohort_id: str, m: int,
                       eta: float, master: MemberState) -> dict:
        rec = super()._member_record(st, cohort_id, m, eta, master)
        if st.cache is not None:
            rec["physical_state_bytes"] = full_cache_num_bytes(st.cache, include_gdn=True)
            rec["gdn_state_bytes"] = rec["physical_state_bytes"] - st.req_bytes
        else:
            rec["physical_state_bytes"] = None
            rec["gdn_state_bytes"] = None
        return rec
