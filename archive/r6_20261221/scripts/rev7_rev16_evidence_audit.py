#!/usr/bin/env python
"""Audit rev16 fixed-budget dense-cache evidence against the independent sweep audit."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docx import Document
from scripts.rev7_rev15_evidence_audit import audit_paper as audit_base


def _require(text: str, *phrases: str) -> None:
    for phrase in phrases:
        if phrase not in text:
            raise ValueError(f"missing rev16 capacity evidence: {phrase}")


def _six(value) -> str:
    return f"{float(value):.6f}"


def audit_paper(docx_path: Path, root: Path) -> dict:
    base = audit_base(docx_path, root, expected_table_count=13)
    directory = root / "e16_dense_qwen25_instruct/kv_capacity_sweep_v6"
    sources = {"sweep_audit": directory / "capacity_sweep_audit.json",
               "sweep_summary": directory / "summary.json",
               "sweep_protocol": directory / "protocol.json"}
    data = {name: json.loads(path.read_text()) for name, path in sources.items()}
    audit, summary = data["sweep_audit"], data["sweep_summary"]
    if audit["status"] != "dense_kv_capacity_sweep_audit_pass" \
            or summary["status"] != "dense_kv_capacity_sweep_complete":
        raise ValueError("the multi-budget sweep is incomplete")
    if summary["protocol"] != audit["protocol"] \
            or summary["protocol_sha256"] != hashlib.sha256(sources["sweep_protocol"].read_bytes()).hexdigest():
        raise ValueError("capacity protocol or hash differs")
    document = Document(docx_path)
    text = "\n".join([paragraph.text for paragraph in document.paragraphs]
                     + [cell.text for table in document.tables for row in table.rows for cell in row.cells])
    _require(text, "null block", "schedulable", "direct backing",
             "not stable production capacity", "not task-quality evidence")
    rows = []
    for budget in audit["budgets"]:
        arms = budget["phases"]["capacity"]["arms"]
        full, pool = arms["full"], arms["pool"]
        row = {"budget_mib": budget["budget_mib"], "full_status": full["status"],
               "pool_status": pool["status"]}
        _require(text, f"{budget['budget_mib']} MiB")
        for name, arm in (("full", full), ("pool", pool)):
            backing = arm["capacity_audit"]
            if backing is None:
                row[f"{name}_backing_bytes"] = None
                continue
            _require(text, f"{backing['capacity_blocks']}/{backing['schedulable_blocks']}",
                     f"{backing['unique_untyped_storage_bytes']:,}")
            row[f"{name}_raw_blocks"] = backing["capacity_blocks"]
            row[f"{name}_schedulable_blocks"] = backing["schedulable_blocks"]
            row[f"{name}_backing_bytes"] = backing["unique_untyped_storage_bytes"]
        ratios = budget["capacity_ratios"]
        if ratios is not None:
            _require(text, _six(ratios["pool_over_full_direct_backing_bytes"]))
            row.update(ratios)
        rows.append(row)
    pool_only = [row["budget_mib"] for row in rows if row["full_status"] == "fixed_budget_capacity_infeasible"
                 and row["pool_status"] == "submerge_latent_pool_smoke_pass"]
    if pool_only != summary["pool_only_budgets_mib"]:
        raise ValueError("paper audit pool-only budgets differ from source")
    matched_only = [row["budget_mib"] for row in audit["budgets"]
                    if row["phases"]["matched"]["arms"]["full"]["status"] == "fixed_budget_capacity_infeasible"
                    and row["phases"]["matched"]["arms"]["pool"]["status"] == "submerge_latent_pool_smoke_pass"]
    if matched_only != summary["matched_pool_only_budgets_mib"]:
        raise ValueError("matched pool-only budgets differ from source")
    _require(text, f"Capacity-only pool-feasible budgets (MiB): {', '.join(str(value) for value in pool_only)}",
             f"matched pool-only budget (MiB): {', '.join(str(value) for value in matched_only)}")
    if any((row.get("pool_over_full_direct_backing_bytes") or 0) > 1 for row in rows):
        _require(text, "backing increases")
    reference = audit["reference_reproduction"]
    if reference is None or not reference["all_status_and_backing_checks_pass"]:
        raise ValueError("128 MiB status/backing reference was not reproduced")
    if not reference["all_output_checks_pass"]:
        _require(text, "without per-arm barrier traces")
    result = dict(base)
    result.update({
        "status": "pass", "docx": str(docx_path),
        "docx_sha256": hashlib.sha256(docx_path.read_bytes()).hexdigest(),
        "rev15_evidence_preserved": True,
        "dense_kv_capacity_budgets": rows,
        "pool_only_budgets_mib": pool_only,
        "matched_pool_only_budgets_mib": matched_only,
        "reference_exact_output_reproduction": reference["all_output_checks_pass"],
        "stable_capacity_improvement_claimed": False,
        "physical_memory_saving_claimed": False,
        "task_quality_evaluated_for_capacity": False,
        "publication_readiness_evaluated": False,
        "rev15_source_sha256": base["source_sha256"],
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in sources.items()},
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev16.docx")
    parser.add_argument("--root", default="results_rev7")
    parser.add_argument("--out", default="results_rev7/env/rev16_evidence_audit.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite evidence audit: {out}")
    result = audit_paper(Path(args.docx), Path(args.root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "abstract_words", "n_tables", "n_figures", "n_math_objects",
        "pool_only_budgets_mib", "matched_pool_only_budgets_mib",
        "reference_exact_output_reproduction")}, indent=2))


if __name__ == "__main__":
    main()
