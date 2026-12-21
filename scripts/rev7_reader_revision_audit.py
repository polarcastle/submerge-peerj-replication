#!/usr/bin/env python
"""Audit the r6 reader-focused revision and its publication-length constraints."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rev7_peerj_reference_format_audit import citation_tokens as peerj_citation_tokens

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS = {"w": W, "m": M}
WORD_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]+(?:[-’'][A-Za-z]+)*|[0-9]+(?:[.,][0-9]+)*%?)(?![A-Za-z0-9_])"
)


def words(text: str) -> int:
    return len(WORD_RE.findall(text))


def node_text(node: ET.Element) -> str:
    return " ".join(text for text in (item.text or "" for item in node.findall(".//w:t", NS)) if text)


def paragraph_style(paragraph: ET.Element) -> str:
    style = paragraph.find("w:pPr/w:pStyle", NS)
    return style.get(f"{{{W}}}val", "") if style is not None else ""


def reference_token(reference: str) -> str:
    match = re.search(r"\((\d{4})([a-z]?)\)", reference)
    if not match:
        return peerj_citation_tokens([reference])[0]
    year = "".join(match.groups())
    author = reference.split()[0]
    authors = reference.split(" (", 1)[0]
    if reference.startswith("DeepSeek-AI "):
        return f"DeepSeek-AI {year}"
    if reference.startswith("Qwen Team "):
        return f"Qwen Team {year}"
    if reference.startswith("Björck "):
        return f"Björck and Golub {year}"
    if reference.startswith("Davis "):
        return f"Davis and Kahan {year}"
    if reference.startswith("Golub "):
        return f"Golub and Van Loan {year}"
    if " et al" in authors or len(authors.split(",")) >= 3:
        return f"{author} et al. {year}"
    return f"{author} {year}"


def uncited_references(references: list[str], main_text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", main_text)
    if references and all(re.match(r"^.+?\. \d{4}\. ", reference) for reference in references):
        tokens = peerj_citation_tokens(references)
    else:
        tokens = [reference_token(reference) for reference in references]
    return [token for token in tokens if token not in normalized]


def typography_metrics(root: ET.Element, styles_root: ET.Element) -> tuple[dict, dict]:
    def style(style_id: str):
        return styles_root.find(f".//w:style[@w:styleId='{style_id}']", NS)

    def font_size(style_id: str) -> tuple[str, int]:
        node = style(style_id)
        fonts = node.find("w:rPr/w:rFonts", NS)
        size = node.find("w:rPr/w:sz", NS)
        return (fonts.get(f"{{{W}}}ascii", "") if fonts is not None else "",
                int(size.get(f"{{{W}}}val")) if size is not None else 0)

    paragraphs = root.findall(".//w:body/w:p", NS)
    sources = [paragraph for paragraph in paragraphs if paragraph_style(paragraph) == "SourceCode"]

    def source_lines(paragraph: ET.Element) -> list[str]:
        lines = [""]
        for run in paragraph.findall("w:r", NS):
            for item in run:
                if item.tag == f"{{{W}}}t":
                    lines[-1] += item.text or ""
                elif item.tag == f"{{{W}}}br":
                    lines.append("")
        return lines

    lines = [source_lines(paragraph) for paragraph in sources]
    source_text = ["\n".join(block) for block in lines]
    subscript_values = [[
        node.text or "" for run in paragraph.findall("w:r", NS)
        if (align := run.find("w:rPr/w:vertAlign", NS)) is not None
        and align.get(f"{{{W}}}val") == "subscript"
        for node in run.findall("w:t", NS)
    ] for paragraph in sources]
    superscript_values = [[
        node.text or "" for run in paragraph.findall("w:r", NS)
        if (align := run.find("w:rPr/w:vertAlign", NS)) is not None
        and align.get(f"{{{W}}}val") == "superscript"
        for node in run.findall("w:t", NS)
    ] for paragraph in sources]
    algorithm_titles = []
    for paragraph in paragraphs:
        text = node_text(paragraph)
        if text.startswith(("Algorithm 1 (", "Algorithm 2 (")):
            first = paragraph.find(".//w:t", NS)
            algorithm_titles.append(first.text or "" if paragraph_style(paragraph) == "SourceCode" else text)
    math_runs = root.findall(".//m:oMath//m:r", NS)
    math_fonts = []
    for run in math_runs:
        fonts = run.find("w:rPr/w:rFonts", NS)
        math_fonts.append(fonts.get(f"{{{W}}}ascii", "inherit") if fonts is not None else "inherit")
    fig3 = next((paragraph for paragraph in paragraphs
                 if "Principal-angle geometry and merged storage" in node_text(paragraph)), None)
    stray_fig3 = 0
    if fig3 is not None:
        for math in fig3.findall("m:oMath", NS):
            if "".join(item.text or "" for item in math.findall(".//m:t", NS)).strip() == "×":
                stray_fig3 += 1
    expected_titles = [
        "Algorithm 1 (member-side encoding of corrections and residuals).",
        "Algorithm 2 (SubMerge online serving pipeline).",
    ]
    all_text = "\n".join(node_text(paragraph) for paragraph in paragraphs)
    normalized_all_text = re.sub(r"\s+", " ", all_text)
    checks = {
        "algorithm_order_and_titles": algorithm_titles == expected_titles,
        "algorithm_reference_mapping": "Encoding of member corrections and residuals (Algorithm 1)" in all_text
            and "and residuals (Algorithm 1)" in all_text
            and "Algorithm 2 gives the SubMerge branch" in all_text
            and "using Algorithm 1" in all_text,
        "two_algorithm_blocks": len(sources) == 2,
        "algorithm_explicit_20_lines": [len(block) for block in lines] == [20, 20],
        "algorithm_text_supported": all(
            line.replace("\u0302", "").isascii() for block in lines for line in block),
        "algorithm1_native_subscripts": len(subscript_values[0]) >= 30
            and {"i", "1", "s", "align", "C", "delta", "c", "ind", "C,rec", "h", "h,t", "2"}
            <= set(subscript_values[0]),
        "algorithm1_native_superscripts": len(superscript_values[0]) >= 15
            and {"i", "1", "K", "T", "V"} <= set(superscript_values[0]),
        "algorithm1_no_literal_subscript_markup": all(
            "_" not in line and "^" not in line for line in lines[0]),
        "algorithm_lines_max_88_chars": all(len(line) <= 88 for block in lines for line in block),
        "algorithm_verbatim_style": all(
            run.find("w:rPr/w:rStyle", NS) is not None
            and run.find("w:rPr/w:rStyle", NS).get(f"{{{W}}}val") == "VerbatimChar"
            for paragraph in sources for run in paragraph.findall("w:r", NS)
        ),
        "algorithm_consolas_9_5_pt": font_size("SourceCode") == ("Consolas", 19)
            and font_size("VerbatimChar") == ("Consolas", 19),
        "algorithm_blocks_keep_together": all(
            paragraph.find("w:pPr/w:keepLines", NS) is not None for paragraph in sources)
            and any(paragraph.find("w:pPr/w:keepNext", NS) is not None
                    for paragraph in paragraphs
                    if node_text(paragraph) == "Algorithm 2 (SubMerge online serving pipeline)."),
        "body_times_11_pt": all(font_size(name) == ("Times New Roman", 22)
            for name in ("Normal", "TextBody", "FirstParagraph")),
        "headings_calibri_16_13_pt": font_size("Heading1") == ("Calibri", 32)
            and font_size("Heading2") == ("Calibri", 26),
        "algorithm_base_defined": "base = protected sink and recent row set" in source_text[0]
            and "target = max(round(eta Ti), |base|, 1)" in source_text[0],
        "algorithm_native_prefix_branch": "if an exact native prefix is resident then use native KV; continue" in source_text[1],
        "math_objects_314": len(root.findall(".//m:oMath", NS)) == 314,
        "math_objects_nonempty": all(
            "".join(item.text or "" for item in math.findall(".//m:t", NS)).strip()
            for math in root.findall(".//m:oMath", NS)
        ),
        "math_explicit_font_cambria": all(font == "Cambria Math" for font in math_fonts if font != "inherit"),
        "fig3_stray_times_removed": fig3 is not None and stray_fig3 == 0,
        "display_equations_numbered_1_to_11": [
            node_text(paragraph)
            for paragraph in paragraphs
            if paragraph.find(".//m:oMathPara", NS) is not None
        ] and all(
            node_text(paragraph).endswith(f"({index})")
            for index, paragraph in enumerate(
                (paragraph for paragraph in paragraphs
                 if paragraph.find(".//m:oMathPara", NS) is not None),
                start=1,
            )
        ),
        "main_table_sequence_through_7": all(
            marker in normalized_all_text for marker in ("Table 5.", "Table 6. Direct FullKV", "Table 7. Partial runtime")
        ) and "Table 8." not in normalized_all_text,
    }
    return {
        "algorithm_titles": algorithm_titles,
        "algorithm_line_counts": [len(block) for block in lines],
        "algorithm_max_line_lengths": [max(map(len, block), default=0) for block in lines],
        "algorithm_subscript_counts": [len(values) for values in subscript_values],
        "algorithm_superscript_counts": [len(values) for values in superscript_values],
        "algorithm_font": "Consolas 9.5 pt",
        "body_font": "Times New Roman 11 pt",
        "heading_fonts": "Calibri 16/13 pt",
        "math_explicit_fonts": dict(Counter(math_fonts)),
        "math_objects": len(root.findall(".//m:oMath", NS)),
    }, checks


def document_metrics(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
        styles_xml = archive.read("word/styles.xml")
    root = ET.fromstring(xml)
    styles_root = ET.fromstring(styles_xml)
    body = root.find("w:body", NS)
    if body is None:
        raise ValueError("document body is missing")
    abstract_parts = []
    body_parts = []
    body_table_parts = []
    highlights_parts = []
    references = []
    section = "front"
    headings = []
    for child in body:
        if child.tag == f"{{{W}}}p":
            text = node_text(child)
            style = paragraph_style(child)
            if style == "Heading1":
                headings.append(text)
                if text == "Abstract":
                    section = "abstract"
                elif text == "Highlights":
                    section = "highlights"
                elif text == "1. Introduction":
                    section = "body"
                elif text == "Acknowledgements":
                    section = "acknowledgements"
                elif text == "References":
                    section = "references"
                elif text == "Additional information and declarations":
                    section = "declarations"
                continue
            if section == "abstract" and not text.startswith("Keywords:"):
                abstract_parts.append(text)
            elif section == "highlights":
                highlights_parts.append(text)
            elif section == "body":
                body_parts.append(text)
            elif section == "references" and text:
                references.append(text)
        elif child.tag == f"{{{W}}}tbl" and section == "body":
            body_table_parts.append(node_text(child))
    main_text = "\n".join(abstract_parts + highlights_parts + body_parts + body_table_parts)
    abstract_words = words("\n".join(abstract_parts))
    body_words = words("\n".join(body_parts))
    body_with_tables_words = body_words + words("\n".join(body_table_parts))
    reference_count = len(references)
    uncited = uncited_references(references, main_text)
    checks = {
        "abstract_250_350_words": 250 <= abstract_words <= 350,
        "main_body_8000_10000_words": 8000 <= body_words <= 10000,
        "references_50_90": 50 <= reference_count <= 90,
        "all_references_cited": not uncited,
        "reader_roadmap": "The routing logic can be summarized before the notation" in main_text,
        "logical_representation_definition": "logical representation bytes denote the serialized components" in main_text,
        "policy_screen_not_quality_certificate": "RC-PSM is an empirical policy screen, not a quality certificate" in main_text,
        "algorithm_details_retained": "Algorithm 2 (SubMerge online serving pipeline)" in main_text
            and "Algorithm 1 (member-side encoding of corrections and residuals)" in main_text,
        "comparison_and_ablation_retained": all(
            marker in headings or marker in re.sub(r"\s+", " ", main_text)
            for marker in ("4.4. Ablation and Sensitivity Results", "Table 6. Direct FullKV comparison")
        ),
        "historical_diagnostics_demoted": "Earlier D1–D3 records are development and integration diagnostics" in main_text
            and "Supplementary Information S9" in main_text,
    }
    typography, typography_checks = typography_metrics(root, styles_root)
    checks.update(typography_checks)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "abstract_words": abstract_words,
        "highlights_words": words("\n".join(highlights_parts)),
        "main_body_words": body_words,
        "main_body_with_tables_words": body_with_tables_words,
        "word_count_convention": "Abstract excludes keywords; main body covers Sections 1–6 narrative, captions and algorithms, excluding table cells, acknowledgements, references and declarations.",
        "reference_count": reference_count,
        "uncited_references": uncited,
        "headings": headings,
        "tables_in_main_body": sum(1 for child in body if child.tag == f"{{{W}}}tbl"),
        "figures": len(root.findall(".//w:drawing", NS)),
        "math_objects": len(root.findall(".//m:oMath", NS)),
        "typography": typography,
        "checks": checks,
    }


def review_root(root: Path = ROOT) -> Path:
    for candidate in (root.parent, root):
        main = candidate / "SubMerge_PeerJ_Computer_Science.docx"
        pdf = main.with_suffix(".pdf")
        if main.is_file() and pdf.is_file():
            return candidate
    raise FileNotFoundError("cannot locate the r6 main DOCX/PDF beside or above the package")


def pdf_pages(path: Path) -> int:
    return len(PdfReader(str(path)).pages)


def figure_revision_metrics(main_path: Path, pdf_path: Path) -> tuple[dict, dict]:
    visual = json.loads((ROOT / "evidence/review4_cpu_offload/figure_visual_audit.json").read_text())
    layout = json.loads((ROOT / "evidence/e22/fig2_layout_audit.json").read_text())
    with zipfile.ZipFile(main_path) as archive:
        fig2_hash = hashlib.sha256(archive.read("word/media/image2.png")).hexdigest()
        fig5_hash = hashlib.sha256(archive.read("word/media/image5.png")).hexdigest()
    fig2_source = ROOT / "evidence/e22/fig2_e22.png"
    fig5_source = ROOT / "evidence/course_qa_optimization/fig_shared_material_r3.png"
    checks = {
        "seven_figures_visually_reviewed": visual["status"] == "figure_visual_review_pass"
            and len(visual["figures"]) == 7,
        "visual_audit_matches_current_documents": visual["main_docx_sha256"] == hashlib.sha256(main_path.read_bytes()).hexdigest()
            and visual["main_pdf_sha256"] == hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "fig2_layout_pass": layout["status"] == "e22_figure_layout_pass"
            and layout["layout"]["layout_pass"] is True,
        "fig2_no_measured_intersection": all(
            layout["layout"][key] == 0.0 for key in (
                "left_legend_bar_max_intersection_px2", "left_title_bar_max_intersection_px2",
                "left_title_legend_intersection_px2", "right_title_legend_intersection_px2")
        ),
        "fig2_embedded_source_match": fig2_hash == visual["figures"][1]["source_sha256"]
            == hashlib.sha256(fig2_source.read_bytes()).hexdigest(),
        "fig5_embedded_source_match": fig5_hash == visual["figures"][4]["source_sha256"]
            == hashlib.sha256(fig5_source.read_bytes()).hexdigest(),
        "figure_values_and_runtime_unchanged": visual["experimental_values_changed"] is False
            and visual["runtime_protocol_status_changed"] is False,
    }
    return {
        "visual_audit_sha256": hashlib.sha256(
            (ROOT / "evidence/review4_cpu_offload/figure_visual_audit.json").read_bytes()).hexdigest(),
        "fig2_layout_audit_sha256": hashlib.sha256(
            (ROOT / "evidence/e22/fig2_layout_audit.json").read_bytes()).hexdigest(),
        "fig2_embedded_sha256": fig2_hash,
        "fig5_embedded_sha256": fig5_hash,
    }, checks


def audit(main_path: Path, pdf_path: Path) -> dict:
    metrics = document_metrics(main_path)
    pages = pdf_pages(pdf_path)
    metrics["pdf_sha256"] = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    metrics["pdf_pages"] = pages
    metrics["checks"]["pdf_20_28_pages"] = 20 <= pages <= 28
    figure_metrics, figure_checks = figure_revision_metrics(main_path, pdf_path)
    metrics["figure_revision"] = figure_metrics
    metrics["checks"].update(figure_checks)
    metrics["status"] = "reader_revision_format_pass" if all(metrics["checks"].values()) else "reader_revision_format_fail"
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", default=str(review_root() / "SubMerge_PeerJ_Computer_Science.docx"))
    parser.add_argument("--pdf", default=str(review_root() / "SubMerge_PeerJ_Computer_Science.pdf"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = audit(Path(args.main), Path(args.pdf))
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(encoded)
    print(encoded, end="")
    if result["status"] != "reader_revision_format_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
