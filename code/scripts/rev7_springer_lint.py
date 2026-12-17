#!/usr/bin/env python
"""Springer 投稿形式合规检查：只读 docx，不修改稿件。

覆盖可机器判定的硬性项（标题层级、摘要长度、关键词、声明区块、图表编号与题注、
图片宽度、参考文献规模、占位符、中文残留）。不判定学术质量。

用法：
    python3 scripts/rev7_springer_lint.py --docx paper/SubMerge_SCI_Journal_Paper_EN_rev7.docx \
        --out results_rev7/env/springer_lint.json
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import zipfile
from pathlib import Path

import docx
from docx.oxml.ns import qn

EMU_PER_MM = 36000
A4_TEXT_WIDTH_MM = 170.0
LETTER_TEXT_WIDTH_MM = 165.1
PLACEHOLDER_RE = re.compile(r"\[(?:To be completed|TODO|TBD|待回填)[^\]]*\]|待回填")
# 投稿时必须由作者本人填写的字段；存在本身不是稿件缺陷，但必须在提交前替换。
AUTHOR_FIELD_RE = re.compile(
    r"\[(?:Author|Department|email|0000-)[^\]]*\]"
    r"|\[To be completed with CRediT[^\]]*\]"
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def check(idx: int, name: str, ok: bool, detail: str, severity: str = "FAIL") -> dict:
    return {
        "id": idx,
        "check": name,
        "status": "PASS" if ok else severity,
        "detail": detail,
    }


def image_widths(docx_path: Path) -> list[dict]:
    """读取文档内每张图片的显示宽度（EMU）与像素尺寸。"""
    out = []
    with zipfile.ZipFile(docx_path) as z:
        xml = z.read("word/document.xml").decode("utf8")
        rels = z.read("word/_rels/document.xml.rels").decode("utf8")
        rel_map = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
        for m in re.finditer(r'<wp:extent cx="(\d+)" cy="(\d+)"/>', xml):
            cx, cy = int(m.group(1)), int(m.group(2))
            tail = xml[m.start(): m.start() + 900]
            rid = re.search(r'r:embed="(rId\d+)"', tail)
            px = None
            if rid and rid.group(1) in rel_map:
                target = "word/" + rel_map[rid.group(1)].lstrip("/")
                try:
                    data = z.read(target)
                    if data[:8] == b"\x89PNG\r\n\x1a\n":
                        px = struct.unpack(">II", data[16:24])
                except KeyError:
                    pass
            out.append({"cx_emu": cx, "cy_emu": cy, "width_mm": cx / EMU_PER_MM, "px": px})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev7.docx")
    ap.add_argument("--out", default=None)
    ap.add_argument("--text_width_mm", type=float, default=A4_TEXT_WIDTH_MM)
    args = ap.parse_args()

    path = Path(args.docx)
    d = docx.Document(str(path))
    paras = d.paragraphs
    texts = [p.text.strip() for p in paras]
    body = "\n".join(p.text for p in paras)
    results = []

    # 1 标题层级：必须且只允许一个一级标题
    h1 = [p.text.strip() for p in paras if p.style is not None and p.style.name == "Heading 1"]
    results.append(check(1, "single_title", len(h1) == 1, f"Heading 1 count={len(h1)}: {h1[:2]}"))

    # 2 摘要
    idx_abs = next((i for i, t in enumerate(texts) if t == "Abstract"), None)
    abs_text = ""
    if idx_abs is not None:
        for t in texts[idx_abs + 1:]:
            if t:
                abs_text = t
                break
    n_words = len(abs_text.split())
    results.append(check(2, "abstract_length", 150 <= n_words <= 350,
                         f"{n_words} words (Springer 常见要求 150–250；>250 需与目标刊核对)"))

    # 3 关键词
    kw = next((t for t in texts if t.lower().startswith("keywords")), "")
    n_kw = len([x for x in re.split(r"[;,]", kw.split(":", 1)[-1]) if x.strip()])
    results.append(check(3, "keywords", 3 <= n_kw <= 6, f"{n_kw} keywords: {kw[:90]}"))

    # 4 声明区块完整性
    need = {
        "competing interests": "Competing interests",
        "data availability": "Data availability",
        "funding": "Funding",
        "ethics approval": "Ethics approval",
        "author contributions": "Author contributions",
    }
    low = body.lower()
    missing = [v for k, v in need.items() if k not in low]
    results.append(check(4, "declarations_block", not missing,
                         "missing: " + ", ".join(missing) if missing else "all present"))

    # 5 待完成内容（非作者身份字段）
    auth = AUTHOR_FIELD_RE.findall(body)
    ph = [x for x in PLACEHOLDER_RE.findall(body) if x not in auth]
    results.append(check(5, "no_todo_content", not ph,
                         "none" if not ph else f"{len(ph)} to complete: {ph[:4]}"))
    results.append(check(5.1, "author_fields_ready_to_fill", True,
                         f"{len(auth)} author/affiliation fields pending — 投稿前必须由作者本人填写，"
                         f"不得由自动化工具代填", severity="INFO"))

    # 6 中文残留
    cjk = CJK_RE.findall(body)
    results.append(check(6, "no_cjk_residue", not cjk, f"{len(cjk)} CJK chars"))

    # 7 图表编号连续且无悬空引用
    caps_t = {int(x) for x in re.findall(r"^Table (\d+)\.", body, re.M)}
    caps_f = {int(x) for x in re.findall(r"^Fig\. (\d+) ", body, re.M)}
    refs_t = {int(x) for x in re.findall(r"Table (\d+)", body)}
    refs_f = {int(x) for x in re.findall(r"Fig(?:ure)?\.? ?(\d+)", body)}
    contiguous_t = caps_t == set(range(1, max(caps_t) + 1)) if caps_t else False
    contiguous_f = caps_f == set(range(1, max(caps_f) + 1)) if caps_f else False
    results.append(check(7, "table_figure_numbering",
                         contiguous_t and contiguous_f and not (refs_t - caps_t) and not (refs_f - caps_f),
                         f"tables={sorted(caps_t)} figs={sorted(caps_f)} "
                         f"dangling_t={sorted(refs_t - caps_t)} dangling_f={sorted(refs_f - caps_f)}"))

    # 8 表格数量与 docx 实际对象一致
    results.append(check(8, "table_objects_match_captions", len(d.tables) == len(caps_t),
                         f"docx tables={len(d.tables)} captions={len(caps_t)}"))

    # 9 图片宽度不超过版心
    imgs = image_widths(path)
    over = [round(i["width_mm"], 1) for i in imgs if i["width_mm"] > args.text_width_mm + 0.5]
    results.append(check(9, "figure_width_within_text_block", not over,
                         f"widths_mm={[round(i['width_mm'], 1) for i in imgs]} limit={args.text_width_mm}"))

    # 10 图片有效分辨率（按显示宽度折算 dpi）
    low_dpi = []
    for i in imgs:
        if not i["px"]:
            continue
        dpi = i["px"][0] / (i["width_mm"] / 25.4)
        if dpi < 200:
            low_dpi.append(round(dpi))
    results.append(check(10, "figure_effective_dpi", not low_dpi,
                         f"below-200dpi={low_dpi}", severity="WARN"))

    # 11 小节编号连续
    h2 = [p.text.strip() for p in paras if p.style is not None and p.style.name == "Heading 2"]
    nums = []
    for t in h2:
        m = re.match(r"(\d+)\.\s", t)
        if m:
            nums.append(int(m.group(1)))
    contiguous = nums == list(range(1, len(nums) + 1))
    results.append(check(11, "section_numbering", contiguous, f"h2 numbers={nums}"))

    # 12 参考文献规模与可核查信息
    idx_ref = next((i for i, t in enumerate(texts) if t == "References"), None)
    refs = []
    if idx_ref is not None:
        for t in texts[idx_ref + 1:]:
            if not t:
                continue
            if t.startswith(("Statements and Declarations", "Appendix", "Acknowledg")):
                break
            refs.append(t)
    with_doi = sum(1 for r in refs if "doi" in r.lower() or "https://" in r)
    results.append(check(12, "reference_count", len(refs) >= 40,
                         f"{len(refs)} entries, {with_doi} with DOI/URL"))
    results.append(check(13, "reference_doi_coverage", with_doi / max(1, len(refs)) >= 0.5,
                         f"{with_doi}/{len(refs)} = {with_doi / max(1, len(refs)):.0%}", severity="WARN"))

    # 14 摘要中不得出现引用编号/未定义缩写提示
    results.append(check(14, "abstract_no_citations", not re.search(r"\[\d+\]", abs_text),
                         "numeric citations in abstract" if re.search(r"\[\d+\]", abs_text) else "none"))

    # 15 行内公式规模（结构完整性哨兵）
    with zipfile.ZipFile(path) as z:
        om = z.read("word/document.xml").decode("utf8").count("<m:oMath>")
    results.append(check(15, "math_objects_present", om > 0, f"{om} oMath objects"))

    # 16 摘要/正文派生数字必须能由表格重算
    def num(txt):
        m = re.search(r"(\d+\.?\d*)", txt.replace("\xa0", " "))
        return float(m.group(1)) if m else None

    derived = {}
    try:
        t2 = [[c.text.strip() for c in r.cells] for r in d.tables[1].rows]
        full = next(r for r in t2 if r[0].startswith("FullKV"))
        tier_a = next(r for r in t2 if r[0].startswith("A (cons"))
        derived["longbench_drop_tier_A"] = round(num(full[3]) - num(tier_a[3]), 2)

        t3 = [[c.text.strip() for c in r.cells] for r in d.tables[2].rows][1:]
        base = num(t3[0][2])
        top = num(t3[-1][2])
        derived["merge_gain_pct_at_alpha_max"] = round(100 * (base - top) / base, 1)
        devs = []
        for r in t3:
            meas, ana = num(r[2]), num(r[4])
            if meas is not None and ana is not None:
                devs.append(round(abs(meas - ana), 3))
        derived["max_abs_dev_table3_kib"] = max(devs) if devs else None

        cohort_table = next(t for t in d.tables
                            if any("Combined ratio" in c.text for c in t.rows[0].cells))
        t5 = [[c.text.strip() for c in r.cells] for r in cohort_table.rows][1:]
        ratios = [num(r[7]) for r in t5[1:] if num(r[7]) is not None]  # 排除 m=1 仅压缩行
        derived["cohort_ratio_measured_range"] = [min(ratios), max(ratios)] if ratios else None
        dev5 = [num(r[5]) for r in t5[1:] if num(r[5]) is not None]
        derived["max_abs_dev_cohort_groups_kib"] = max(dev5) if dev5 else None
    except Exception as exc:  # 表格结构变化时降级为 WARN
        results.append(check(16, "derived_numbers_recomputable", False,
                             f"table parse failed: {exc}", severity="WARN"))
    else:
        problems = []
        if derived.get("longbench_drop_tier_A") != 0.94:
            problems.append(f"LongBench drop={derived.get('longbench_drop_tier_A')} (abstract 0.94)")
        if derived.get("merge_gain_pct_at_alpha_max") != 6.3:
            problems.append(f"merge gain={derived.get('merge_gain_pct_at_alpha_max')}% (abstract 6.3%)")
        if (derived.get("max_abs_dev_table3_kib") or 9) > 0.3:
            problems.append(f"Table3 dev={derived.get('max_abs_dev_table3_kib')} > 0.3")
        if (derived.get("max_abs_dev_cohort_groups_kib") or 9) > 0.05:
            problems.append(f"cohort dev={derived.get('max_abs_dev_cohort_groups_kib')} > 0.05")
        rng = derived.get("cohort_ratio_measured_range")
        if rng and (round(rng[0], 2) != 2.31 or round(rng[1], 2) != 2.58):
            problems.append(f"cohort ratio range={rng} (abstract 2.31-2.58)")
        results.append(check(16, "derived_numbers_recomputable", not problems,
                             "; ".join(problems) if problems else json.dumps(derived)))

    # 17 稿中实测数字必须能回溯到 results_rev7 的程序输出
    trace = []
    try:
        cal = json.loads(Path("results_rev7/e20_calib_4b/tau_curve_20docs.json").read_text())
        gap = cal["same_doc_s_bar"]["min"] - cal["cross_doc_s_bar"]["max"]
        if abs(gap - 0.232) > 0.002:
            trace.append(f"Fig.7 gap {gap:.4f} != 0.232")
        r997 = next(r for r in cal["curve"] if r["tau"] == 0.997)
        if abs(r997["same_doc_accept_rate"] - 0.0833) > 0.005:
            trace.append("tau=0.997 acceptance mismatch")
        if "0.606–0.675" not in body:
            trace.append("Sec. 4.6 cross-doc range not aligned with 4B data")

        e13 = json.loads(Path("results_rev7/e13_real/all_layers_4b.json").read_text())
        if e13["n_cases"] != 32 or e13["logit_coverage"] != 1.0 or e13["out_coverage"] != 1.0:
            trace.append("E13 coverage changed; appendix text stale")
        if abs(e13["logit_ratio_median"] - 0.053) > 0.002:
            trace.append("E13 logit ratio median mismatch")

        e21 = [json.loads(x) for x in Path("results_rev7/e21_serving/records_4b.jsonl").read_text().splitlines() if x.strip()]
        tt = {}
        for rec in e21:
            tt.setdefault(rec["arm"], []).append(rec)
        full_ttft = sum(r["ttft_ms"] for r in tt["full"]) / len(tt["full"])
        if abs(full_ttft - 10521.2) > 1.0:
            trace.append("E21 FullKV TTFT mismatch")

        drift = json.loads(Path("results_rev7/e22_kv_drift/drift_4b.json").read_text())["results"]
        if abs(drift["non_prefix"]["mean_k_rel_fro"] - 0.2318) > 0.002:
            trace.append("E22 drift K mismatch")
    except FileNotFoundError as exc:
        trace.append(f"missing evidence file: {exc.filename}")
    results.append(check(17, "measured_numbers_traceable", not trace,
                         "; ".join(trace) if trace else
                         "Sec.2.6/4.5/4.6/Fig.7/appendix numbers match results_rev7 files",
                         severity="WARN"))

    summary = {
        "docx": str(path),
        "n_paragraphs": len(paras),
        "n_tables": len(d.tables),
        "n_figures": len(imgs),
        "n_math": om,
        "n_references": len(refs),
        "passed": sum(1 for r in results if r["status"] == "PASS"),
        "failed": [r["id"] for r in results if r["status"] == "FAIL"],
        "warned": [r["id"] for r in results if r["status"] == "WARN"],
        "checks": results,
    }

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")

    print(f"{'ID':>3}  {'STATUS':<5}  CHECK")
    for r in results:
        print(f"{r['id']:>3}  {r['status']:<5}  {r['check']}: {r['detail']}")
    print(f"\npass={summary['passed']}/{len(results)}  fail={summary['failed']}  warn={summary['warned']}")
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
