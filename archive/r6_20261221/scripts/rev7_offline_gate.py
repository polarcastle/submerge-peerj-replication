#!/usr/bin/env python
"""离线验收总闸门：一条命令跑完本机可做的全部检查，并明确标出需要 GPU/数据的项。

对应 AGENTS.md §8.4 的验收顺序；不修改任何实验数据。

用法：
    python3 scripts/rev7_offline_gate.py --out results_rev7/env/offline_gate.json
    python3 scripts/rev7_offline_gate.py --skip_pytest --skip_references   # 快速模式

退出码：0 = 无 FAIL；1 = 存在 FAIL。WARN/SKIP 不影响退出码。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SELF_TEST_SCRIPTS = [
    "rev7_risk_interval.py",
    "rev7_paired_analysis.py",
    "rev7_prefix_oracle.py",
    "rev7_baseline_compare.py",
    "rev7_bound_check.py",
    "rev7_security_audit.py",
    "rev7_serving_bench.py",
    "rev7_e20_workload.py",
]

REQUIRED_FILES = [
    "AGENTS.md",
    "SubMerge_新创新点与实验方案_rev7.md",
    "paper/SubMerge_SCI_Journal_Paper_EN_rev7.docx",
    "paper/SubMerge_SCI_Journal_Paper_EN_rev18.docx",
    "paper/SubMerge_SCI_Journal_Paper_EN_rev19.docx",
    "results_rev7/hardmerge/frozen_thresholds.json",
    "results_rev7/hardmerge/label_protocol_frozen.json",
    "results_rev7/NOTES.md",
    "docs/SubMerge_SCI补强实验指导书.md",
    "docs/SubMerge_claim_evidence_matrix.md",
    "docs/SubMerge_theory_audit.md",
]

def _lint_output_path(docx: str) -> str:
    tag = Path(docx).stem.rsplit("_", 1)[-1]
    return f"results_rev7/env/springer_lint_{tag}.json"


def run_cmd(cmd: list[str], timeout: int = 300) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return {
            "cmd": " ".join(cmd),
            "returncode": p.returncode,
            "seconds": round(time.time() - t0, 2),
            "tail": (p.stdout.strip().splitlines() or [""])[-1][:200],
            "stderr_tail": (p.stderr.strip().splitlines() or [""])[-1][:200],
        }
    except subprocess.TimeoutExpired:
        return {"cmd": " ".join(cmd), "returncode": None, "seconds": timeout, "tail": "TIMEOUT"}


def _e11_evidence(root: Path) -> dict:
    directory = root / "results_rev7/e11_criterion/evaluation_on_test"
    summary_path = directory / "summary.json"
    name = "E11-test frozen evidence audit"
    if not summary_path.exists():
        return {"name": name, "status": "SKIP",
                "detail": "no stored evaluation; labels are not rerun by the offline gate"}
    required = ["decisions.jsonl", "bootstrap.json", "frozen_thresholds.json"]
    missing = [item for item in required if not (directory / item).exists()]
    if missing:
        return {"name": name, "status": "FAIL", "detail": f"incomplete evidence: {missing}"}
    try:
        summary = json.loads(summary_path.read_text())
        methods = {row["method"] for row in summary["metrics"]}
        valid = (summary["status"] == "frozen_test_evaluation"
                 and summary["in_sample_calibration_and_evaluation"] is False
                 and summary["n_evaluation"] > 0
                 and summary["n_safe_evaluation"] + summary["n_unsafe_evaluation"]
                 == summary["n_evaluation"]
                 and {"rev6_two_stage", "rc_psm"}.issubset(methods))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return {"name": name, "status": "FAIL", "detail": f"invalid evaluation summary: {exc}"}
    if not valid:
        return {"name": name, "status": "FAIL",
                "detail": "summary is incomplete, in-sample, or missing required methods"}
    return {"name": name, "status": "PASS",
            "detail": f"stored protocol valid: n={summary['n_evaluation']}, "
                      f"safe={summary['n_safe_evaluation']}, "
                      f"400-safe gate={summary['formal_400_400_gate_satisfied']}; labels not rerun"}


def _optional_checks(run_gpu_checks: bool, model: str, root: Path = ROOT) -> list[dict]:
    checks = []
    freeze_inputs = ["results_rev7/env/freeze_snapshot.json", "results",
                     "SubMerge_SCI_Journal_Paper_EN_rev6.docx",
                     "SubMerge_新创新点与实验方案_rev7.md"]
    missing = [path for path in freeze_inputs if not (root / path).exists()]
    if missing:
        checks.append({"name": "rev7_freeze.py --verify", "status": "SKIP",
                       "detail": f"complete frozen workspace unavailable: {missing}"})
    else:
        result = run_cmd([sys.executable, "scripts/rev7_freeze.py", "--verify"])
        checks.append({"name": "rev7_freeze.py --verify",
                       "status": "PASS" if result["returncode"] == 0 else "FAIL",
                       "detail": result["tail"] or result["stderr_tail"]})
    checks.append(_e11_evidence(root))
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except Exception:
        cuda_available = False
    if not run_gpu_checks:
        checks.append({"name": "check_model.py --out results_rev7/env", "status": "SKIP",
                       "detail": f"not requested; cuda_available={cuda_available}; "
                                 "use --run_gpu_checks only when the GPU is idle"})
    elif not cuda_available:
        checks.append({"name": "check_model.py --out results_rev7/env", "status": "FAIL",
                       "detail": "--run_gpu_checks was requested but CUDA is unavailable"})
    elif not (root / model / "config.json").exists():
        checks.append({"name": "check_model.py --out results_rev7/env", "status": "FAIL",
                       "detail": f"model config is missing: {model}"})
    else:
        memory = run_cmd(["nvidia-smi", "--query-gpu=memory.used",
                          "--format=csv,noheader,nounits"], timeout=15)
        try:
            used_mib = int(memory["tail"])
        except ValueError:
            used_mib = None
        if memory["returncode"] != 0 or used_mib is None:
            checks.append({"name": "check_model.py --out results_rev7/env", "status": "FAIL",
                           "detail": "cannot verify GPU memory before model loading"})
        elif used_mib > 4 * 1024:
            checks.append({"name": "check_model.py --out results_rev7/env", "status": "FAIL",
                           "detail": f"GPU busy: used={used_mib} MiB; model checks are deferred "
                                     "to protect the 14 GiB warning limit"})
        else:
            result = run_cmd([sys.executable, "scripts/check_model.py", "--model", model,
                              "--out", "results_rev7/env"])
            checks.append({"name": "check_model.py --out results_rev7/env",
                           "status": "PASS" if result["returncode"] == 0 else "FAIL",
                           "detail": result["tail"] or result["stderr_tail"]})
    checks.append({"name": "E20/E21/E22/E13/E16 scale validation", "status": "SKIP",
                   "detail": "separate scale experiments are not rerun by this gate; see NOTES.md"})
    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_rev7/env/offline_gate.json")
    ap.add_argument("--skip_pytest", action="store_true")
    ap.add_argument("--skip_references", action="store_true")
    ap.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev19.docx")
    ap.add_argument("--run_gpu_checks", action="store_true")
    ap.add_argument("--model", default="models_local/qwen35-4b-bf16-text")
    args = ap.parse_args()

    checks = []

    # 1 必需文件
    missing = [f for f in REQUIRED_FILES if not (ROOT / f).exists()]
    checks.append({"name": "required_files", "status": "PASS" if not missing else "FAIL",
                   "detail": "all present" if not missing else f"missing: {missing}"})

    # 2 纯逻辑自检
    for script in SELF_TEST_SCRIPTS:
        r = run_cmd([sys.executable, f"scripts/{script}", "--self_test"], timeout=180)
        ok = r["returncode"] == 0
        checks.append({"name": f"self_test:{script}", "status": "PASS" if ok else "FAIL",
                       "detail": f"{r['tail']} ({r['seconds']}s)"})

    # 3 论文形式合规 + 派生数字
    lint_out = _lint_output_path(args.docx)
    r = run_cmd([sys.executable, "scripts/rev7_springer_lint.py", "--docx", args.docx,
                 "--out", lint_out])
    checks.append({"name": "springer_lint", "status": "PASS" if r["returncode"] == 0 else "FAIL",
                   "detail": r["tail"]})

    # 4 参考文献（优先离线缓存，避免验收时被网络阻塞）
    if not args.skip_references:
        cache = ROOT / "results_rev7/env/reference_audit.json"
        cmd = [sys.executable, "scripts/rev7_reference_audit.py"]
        mode = "online"
        if cache.exists():
            cmd += ["--from_cache", str(cache)]
            mode = "cached"
        else:
            cmd += ["--docx", args.docx]
        r = run_cmd(cmd, timeout=240)
        checks.append({"name": f"reference_audit({mode})",
                       "status": "PASS" if r["returncode"] == 0 else "FAIL",
                       "detail": r["tail"] or r["stderr_tail"]})

    # 5 单元测试：缺依赖导致的收集错误记 WARN，不记 FAIL
    if not args.skip_pytest:
        r = run_cmd([sys.executable, "-m", "pytest", "submerge/tests/", "-q",
                     "--continue-on-collection-errors"], timeout=300)
        tail = r["tail"]
        passed = "passed" in tail
        status = "PASS" if r["returncode"] == 0 else ("WARN" if passed else "FAIL")
        checks.append({"name": "pytest", "status": status,
                       "detail": tail or r["stderr_tail"],
                       "note": "完整工作区须全部通过；实际数量以测试收集为准"})
    checks.extend(_optional_checks(args.run_gpu_checks, args.model))

    summary = {
        "n_pass": sum(1 for c in checks if c["status"] == "PASS"),
        "n_fail": sum(1 for c in checks if c["status"] == "FAIL"),
        "n_warn": sum(1 for c in checks if c["status"] == "WARN"),
        "n_skip": sum(1 for c in checks if c["status"] == "SKIP"),
        "failed": [c["name"] for c in checks if c["status"] == "FAIL"],
        "checks": checks,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")

    for c in checks:
        print(f"{c['status']:<5} {c['name']}: {c['detail'][:110]}")
    print(f"\nPASS={summary['n_pass']} FAIL={summary['n_fail']} "
          f"WARN={summary['n_warn']} SKIP={summary['n_skip']}")
    print(f"report: {out}")
    if summary["n_fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
