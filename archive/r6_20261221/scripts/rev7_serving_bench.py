#!/usr/bin/env python
"""E21 真实 serving 实测骨架：能力探测 + 延迟/goodput 统计 + torch 原型路径。

三层结构，避免"没跑却像跑过"：
  1) probe       只报告环境里有什么（torch / vllm / sglang / 模型目录），不跑推理；
  2) summarize   纯 Python 统计 TTFT/TPOT/p50/p95/p99/goodput，可对已有 jsonl 复算；
  3) run         真实跑推理；engine=vllm|sglang 需对应库且模型可加载，
                 否则必须显式回退 torch_proto，并在结果里标注 prototype。

纪律：
  - 论文里 `production-stack evaluation` 只能来自 engine=vllm|sglang 且 probe 通过；
  - torch_proto 的结果只能写 `prototype serving measurements`；
  - goodput 必须同时满足延迟 SLO 与质量阈值，不能只数成功返回；
  - 未记录的 OOM/失败请求按失败计入，不得从分母剔除。

用法：
  python scripts/rev7_serving_bench.py --probe
  python scripts/rev7_serving_bench.py --self_test
  python scripts/rev7_serving_bench.py --summarize results_rev7/e21_serving/samples.jsonl
  .venv/bin/python scripts/rev7_serving_bench.py --engine torch_proto \
    --workload results_rev7/e20_prefix/requests.jsonl \
    --arms compress,prefix --slo_ms 2000 --quality_min 0.95 \
    --out results_rev7/e21_serving
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_DIR = ROOT / "models_local/qwen35-4b-bf16-text"


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0,1]")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def summarize_latency(records: list[dict]) -> dict:
    """按臂聚合；失败请求单独计数，不进入延迟分位数。"""
    by_arm: dict[str, list[dict]] = {}
    for rec in records:
        by_arm.setdefault(rec["arm"], []).append(rec)
    out = {}
    for arm, items in by_arm.items():
        ok = [r for r in items if r.get("status") == "ok"]
        failed = len(items) - len(ok)
        ttft = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
        tpot = [r["tpot_ms"] for r in ok if r.get("tpot_ms") is not None]
        e2e = [r["e2e_ms"] for r in ok if r.get("e2e_ms") is not None]
        out[arm] = {
            "n": len(items), "n_ok": len(ok), "n_failed": failed,
            "fail_rate": failed / len(items) if items else None,
            "ttft_ms": {"p50": percentile(ttft, 0.50), "p95": percentile(ttft, 0.95),
                        "p99": percentile(ttft, 0.99)} if ttft else None,
            "tpot_ms": {"p50": percentile(tpot, 0.50), "p95": percentile(tpot, 0.95),
                        "p99": percentile(tpot, 0.99)} if tpot else None,
            "e2e_ms": {"p50": percentile(e2e, 0.50), "p95": percentile(e2e, 0.95),
                       "p99": percentile(e2e, 0.99)} if e2e else None,
            "peak_mem_mib_max": max((r.get("peak_mem_mib") or 0.0) for r in ok) if ok else None,
        }
    return out


def goodput(records: list[dict], slo_ms: float, quality_min: float | None,
            wall_ms: float) -> dict:
    """goodput = 同时满足延迟 SLO 与质量阈值的完成请求 / 秒。"""
    if wall_ms <= 0:
        raise ValueError("wall_ms must be positive")
    ok = [r for r in records if r.get("status") == "ok"]
    latency_ok = [r for r in ok if (r.get("e2e_ms") or math.inf) <= slo_ms]
    quality_ok = latency_ok
    if quality_min is not None:
        quality_ok = [r for r in latency_ok
                      if (r.get("quality") is not None and r["quality"] >= quality_min)]
    return {
        "wall_ms": wall_ms,
        "n_requests": len(records),
        "n_ok": len(ok),
        "n_latency_ok": len(latency_ok),
        "n_good": len(quality_ok),
        "goodput_req_per_s": len(quality_ok) / (wall_ms / 1000.0),
        "slo_ms": slo_ms,
        "quality_min": quality_min,
    }


def probe_environment() -> dict:
    """只探测，不加载模型、不跑推理。"""
    report = {"python": sys.version.split()[0], "root": str(ROOT),
              "model_dir_exists": MODEL_DIR.is_dir(), "packages": {}}
    for name in ("torch", "vllm", "sglang", "transformers"):
        spec = importlib.util.find_spec(name)
        entry = {"available": spec is not None}
        if spec is not None:
            try:
                module = importlib.import_module(name)
                entry["version"] = getattr(module, "__version__", "unknown")
            except Exception as exc:  # noqa: BLE001
                entry["import_error"] = f"{type(exc).__name__}: {exc}"
        report["packages"][name] = entry
    torch_ok = report["packages"]["torch"].get("available") and \
        "import_error" not in report["packages"]["torch"]
    engine = None
    if report["packages"]["vllm"].get("available"):
        engine = "vllm"
    elif report["packages"]["sglang"].get("available"):
        engine = "sglang"
    report["recommended_engine"] = engine or ("torch_proto" if torch_ok else None)
    report["engine_and_model_dir_present"] = bool(engine and report["model_dir_exists"])
    report["can_claim_production"] = False
    report["note"] = ("probe 不加载模型，不能据此宣称 production-stack evaluation；"
                      "还需验证模型架构、sm_120、缓存钩子并完成真实请求。")
    return report


def self_test() -> None:
    records = [
        {"arm": "a", "status": "ok", "ttft_ms": 100, "tpot_ms": 10, "e2e_ms": 1000,
         "peak_mem_mib": 9000, "quality": 0.99},
        {"arm": "a", "status": "ok", "ttft_ms": 200, "tpot_ms": 20, "e2e_ms": 1500,
         "peak_mem_mib": 9100, "quality": 0.97},
        {"arm": "a", "status": "ok", "ttft_ms": 300, "tpot_ms": 30, "e2e_ms": 2500,
         "peak_mem_mib": 9200, "quality": 0.90},
        {"arm": "a", "status": "oom", "ttft_ms": None, "tpot_ms": None, "e2e_ms": None,
         "peak_mem_mib": 16000, "quality": None},
    ]
    summary = summarize_latency(records)["a"]
    assert summary["n"] == 4 and summary["n_ok"] == 3 and summary["n_failed"] == 1
    assert summary["ttft_ms"]["p50"] == 200
    assert summary["ttft_ms"]["p99"] == 300
    assert summary["peak_mem_mib_max"] == 9200

    gp = goodput(records, slo_ms=2000, quality_min=0.95, wall_ms=2000)
    assert gp["n_ok"] == 3
    assert gp["n_latency_ok"] == 2          # 2500 > 2000 被排除
    assert gp["n_good"] == 2                # 两条都 >= 0.95
    assert gp["goodput_req_per_s"] == 1.0

    strict = goodput(records, slo_ms=2000, quality_min=0.98, wall_ms=2000)
    assert strict["n_good"] == 1

    try:
        percentile([], 0.5)
    except ValueError:
        raise AssertionError("empty percentile should return None, not raise")
    assert percentile([], 0.5) is None
    print("self_test ok")


def run(args) -> None:
    report = probe_environment()
    if args.engine in {"vllm", "sglang"}:
        entry = report["packages"].get(args.engine, {})
        if not entry.get("available") or "import_error" in entry:
            raise SystemExit(
                f"engine={args.engine} unavailable: {entry}; "
                "use --engine torch_proto and label results as prototype")
    if not report["packages"]["torch"].get("available"):
        raise SystemExit("torch unavailable; cannot run inference in this environment")
    if args.engine != "torch_proto":
        raise SystemExit("仅实现 torch_proto；生产引擎需另行接入")
    _run_torch_proto(args, report)


def _run_torch_proto(args, report) -> None:
    """HuggingFace 参考推理循环：分别测量 TTFT 与 TPOT。

    **原型测量，不是生产 serving**：单请求串行、无连续批处理、无 PagedAttention。
    绝对时延只在同机同设置下可比；结论限于"压缩臂相对 FullKV 的时延方向"。
    """
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from submerge.cache.submerge_cache import SubMergeCache, patch_model, unpatch_model
    from submerge.constants import CONFIGS, FULL_ATTN_LAYERS

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    tc = getattr(model.config, "text_config", model.config)
    layers = ([int(x) for x in args.full_attn_layers.split(",")]
              if args.full_attn_layers else list(FULL_ATTN_LAYERS))
    requests = [json.loads(x) for x in Path(args.workload).open(encoding="utf-8") if x.strip()]
    if args.max_requests:
        requests = requests[: args.max_requests]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for req in requests:
        rid = str(req.get("request_id") or req.get("id"))
        text = req.get("prompt") or req.get("prompt_text")
        # 与 E20/E12 同一编码协议：chat template + 关闭 thinking，
        # 避免生成 <think> 后提前终止而污染 TPOT 样本。
        kwargs = dict(add_generation_prompt=True, tokenize=True, return_dict=True)
        if "enable_thinking" in (getattr(tok, "chat_template", "") or ""):
            kwargs["enable_thinking"] = False
        enc = tok.apply_chat_template([{"role": "user", "content": text}], **kwargs)
        ids = enc["input_ids"] if (hasattr(enc, "keys") and "input_ids" in enc) else enc
        if ids and isinstance(ids[0], int):
            ids = [ids]
        ids = torch.tensor(ids, dtype=torch.long)[:, -args.max_tokens:]
        for arm in arms:
            if arm == "full":
                unpatch_model(model)
                cache = None
            else:
                patch_model(model, mode="svd", expected_layers=len(layers))
                rt = {l: {"rK": args.rk, "rV": args.rv} for l in layers}
                cache = SubMergeCache(tc, layers, mode="svd", rank_table=rt, value_basis=None)
            try:
                with torch.inference_mode():
                    t0 = time.perf_counter()
                    step = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = step.past_key_values
                    nxt = int(step.logits[:, -1, :].argmax(-1).item())
                    ttft = (time.perf_counter() - t0) * 1000.0
                    token_times = []
                    for _ in range(max(0, args.max_new_tokens - 1)):
                        if nxt >= args.stop_token_min_id:
                            break
                        t1 = time.perf_counter()
                        step = model(torch.tensor([[nxt]]), past_key_values=cache,
                                     use_cache=True, logits_to_keep=1)
                        cache = step.past_key_values
                        nxt = int(step.logits[:, -1, :].argmax(-1).item())
                        token_times.append((time.perf_counter() - t1) * 1000.0)
                e2e = ttft + sum(token_times)
                rec = {"request_id": rid, "arm": arm, "status": "ok",
                       "ttft_ms": ttft,
                       "tpot_ms": (sum(token_times) / len(token_times)) if token_times else None,
                       "n_decode_tokens": len(token_times),
                       "e2e_ms": e2e, "input_tokens": int(ids.shape[1])}
            except Exception as exc:  # 失败请求单独计数，不进入分位数
                rec = {"request_id": rid, "arm": arm, "status": "error", "error": str(exc)[:200]}
            records.append(rec)
            print(f"[E21] {rid} arm={arm} ttft={rec.get('ttft_ms')} "
                  f"tpot={rec.get('tpot_ms')}", flush=True)
    with (out / "records.jsonl").open("w", encoding="utf8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    summary = summarize_latency(records)
    summary["note"] = ("torch_proto 原型：单请求串行、无批处理；仅用于比较臂间方向，"
                       "不代表生产 TTFT/TPOT。")
    summary["environment"] = {"model": args.model, "device": "cpu", "engine": "torch_proto"}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--summarize", default=None)
    ap.add_argument("--engine", default=None, choices=["vllm", "sglang", "torch_proto"])
    ap.add_argument("--workload", default=None)
    ap.add_argument("--arms", default="full,compress,prefix")
    ap.add_argument("--slo_ms", type=float, default=2000.0)
    ap.add_argument("--quality_min", type=float, default=None)
    ap.add_argument("--out", default="results_rev7/e21_serving")
    ap.add_argument("--model", default="models_local/qwen35-2b")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--max_requests", type=int, default=None)
    ap.add_argument("--rk", type=int, default=96)
    ap.add_argument("--rv", type=int, default=128)
    ap.add_argument("--full_attn_layers", default=None)
    ap.add_argument("--stop_token_min_id", type=int, default=248044)
    args = ap.parse_args()
    if args.probe:
        print(json.dumps(probe_environment(), ensure_ascii=False, indent=2))
        return
    if args.self_test:
        self_test()
        return
    if args.summarize:
        records = [json.loads(x) for x in Path(args.summarize).open(encoding="utf-8") if x.strip()]
        print(json.dumps(summarize_latency(records), ensure_ascii=False, indent=2))
        return
    if not args.engine:
        raise SystemExit("specify --probe, --self_test, --summarize or --engine")
    run(args)


if __name__ == "__main__":
    main()
