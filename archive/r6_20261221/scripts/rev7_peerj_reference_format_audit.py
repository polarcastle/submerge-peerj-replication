#!/usr/bin/env python
"""Audit the current manuscript against the verified PeerJ reference list."""
import argparse
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS = {"w": W, "m": M}
DOCX_NAME = "SubMerge_PeerJ_Computer_Science.docx"
PDF_NAME = Path(DOCX_NAME).with_suffix(".pdf").name
EXPECTED = ROOT / "evidence/peerj_reference_format/expected_references.json"
ACCESS_DATE = "20 December 2026"
REFERENCE_RE = re.compile(r"^(.*?)\. (\d{4})\. (.+)$", re.DOTALL)
INITIALS_RE = re.compile(r" [A-ZÀ-Þ]+(?:-[A-ZÀ-Þ]+)*$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review_root(root: Path = ROOT) -> Path:
    for candidate in (root.parent, root):
        if (candidate / DOCX_NAME).is_file() and (candidate / PDF_NAME).is_file():
            return candidate
    raise FileNotFoundError("cannot locate the PeerJ reference-normalized DOCX/PDF")


def expected_references() -> list[str]:
    return json.loads(EXPECTED.read_text())["references"]


def document_parts(path: Path) -> tuple[ET.Element, list[ET.Element], list[str], int, int]:
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    paragraphs = root.findall(".//w:body/w:p", NS)
    texts = ["".join(item.text or "" for item in p.findall(".//w:t", NS)).strip()
             for p in paragraphs]
    start = texts.index("References")
    end = texts.index("Additional information and declarations")
    return root, paragraphs, texts, start, end


def split_reference(reference: str) -> tuple[str, int, str]:
    match = REFERENCE_RE.fullmatch(reference)
    if not match:
        raise ValueError(f"invalid PeerJ author-year reference: {reference}")
    authors, year, remainder = match.groups()
    return authors, int(year), remainder


def author_family(author: str) -> str:
    return INITIALS_RE.sub("", author).strip()


def citation_tokens(references: list[str]) -> list[str]:
    parsed = [split_reference(reference) for reference in references]
    first_authors = [authors.split(", ")[0] for authors, _, _ in parsed]
    duplicate_names = {
        (author_family(first), year)
        for first, (_, year, _) in zip(first_authors, parsed)
        if sum(author_family(other) == author_family(first) and other_year == year
               for other, (_, other_year, _) in zip(first_authors, parsed)) > 1
    }
    tokens = []
    for (authors, year, _), first in zip(parsed, first_authors):
        if authors in {"DeepSeek-AI", "Qwen Team"}:
            tokens.append(f"{authors} {year}")
            continue
        entries = authors.split(", ")
        families = [author_family(entry) for entry in entries]
        if len(families) == 1:
            citation = families[0]
        elif len(families) == 2:
            citation = f"{families[0]} and {families[1]}"
        elif len(families) == 3:
            citation = f"{families[0]}, {families[1]} & {families[2]}"
        else:
            citation = families[0]
            if (families[0], year) in duplicate_names:
                citation += " " + first.rsplit(" ", 1)[1]
            citation += " et al."
        tokens.append(f"{citation} {year}")
    return tokens


def reference_list_checks(references: list[str]) -> dict[str, bool]:
    expected = expected_references()
    parsed_valid = all(REFERENCE_RE.fullmatch(reference) for reference in references)
    dois = [re.search(r"DOI: ([^\s]+)", reference) for reference in references]
    doi_values = [match.group(1).rstrip(".") for match in dois if match]
    available = [reference for reference in references if "Available at " in reference]
    sorted_correctly = False
    if parsed_valid:
        sorted_correctly = references == sorted(
            references, key=lambda reference: tuple(
                value.casefold() if isinstance(value, str) else value
                for value in split_reference(reference)))
    return {
        "50_unique_references": len(references) == 50 and len(set(references)) == 50,
        "verified_reference_text_exact": references == expected,
        "full_author_lists": all("et al" not in reference for reference in references),
        "peerj_author_year_punctuation": parsed_valid,
        "no_unjustified_year_suffixes": all(
            not re.search(r"\. \d{4}[a-z]\. ", reference) for reference in references),
        "sorted_by_author_year_title": sorted_correctly,
        "doi_syntax_and_consistency": all("https://doi.org/" not in reference for reference in references)
            and all(re.fullmatch(r"10\.\d{4,9}/\S+", doi) for doi in doi_values)
            and len(doi_values) == len(set(value.lower() for value in doi_values)),
        "23_verified_dois": len(doi_values) == 23,
        "27_official_urls_with_access_dates": len(available) == 27 and all(
            f"(accessed {ACCESS_DATE})." in reference for reference in available),
    }


def citation_checks(references: list[str], body: str) -> tuple[dict[str, bool], list[str]]:
    normalized = re.sub(r"\s+", " ", body)
    tokens = citation_tokens(references)
    missing = [token for token in tokens if token not in normalized]
    chronological = True
    unmapped = []
    year_pattern = r"(?<![\d.])(?:19|20)\d{2}(?![\d])"
    for match in re.finditer(r"\([^()\n]*" + year_pattern + r"[^()\n]*\)", body):
        group = match.group(0)
        if not re.search(r"[A-Za-z]", group):
            continue
        parts = group[1:-1].split(";")
        years = [re.search(year_pattern, part) for part in parts]
        if len(parts) > 1 and all(years):
            chronological &= [int(year.group(0)) for year in years] == sorted(
                int(year.group(0)) for year in years)
        for part in parts:
            part = re.sub(r"\s+", " ", part.strip())
            if re.fullmatch(year_pattern, part):
                continue
            if not any(token in part for token in tokens):
                unmapped.append(group)
    legacy = ("Johnson et al. 2019", "Regmi et al.", "Zhao et al.", "Lesens et al.",
              "2024a", "2024b", "2024c", "2025a", "2025b")
    return {
        "all_references_cited": not missing,
        "all_text_citations_mapped": not unmapped,
        "author_count_and_disambiguation": all(token in normalized for token in tokens),
        "multiple_citations_chronological": chronological,
        "legacy_citation_forms_absent": all(item not in normalized for item in legacy),
    }, missing


def audit(main_path: Path, pdf_path: Path) -> dict:
    root, paragraphs, texts, start, end = document_parts(main_path)
    reference_paragraphs = [paragraph for paragraph, text in zip(paragraphs[start + 1:end], texts[start + 1:end]) if text]
    references = [text for text in texts[start + 1:end] if text]
    checks = reference_list_checks(references)
    citation_results, missing = citation_checks(references, "\n".join(texts[:start]))
    checks.update(citation_results)
    checks["reference_spacing_1pt"] = all(
        (spacing := paragraph.find("w:pPr/w:spacing", NS)) is not None
        and spacing.get(f"{{{W}}}after") == "20" and spacing.get(f"{{{W}}}before") == "0"
        for paragraph in reference_paragraphs)
    checks["math_objects_314"] = len(root.findall(".//m:oMath", NS)) == 314
    checks["seven_figures"] = len(root.findall(".//w:drawing", NS)) == 7
    pdf = PdfReader(str(pdf_path))
    pages = len(pdf.pages)
    last_page = pdf.pages[-1].extract_text() or ""
    checks["pdf_20_28_pages"] = 20 <= pages <= 28
    checks["pdf_contains_final_declarations"] = "Author contributions:" in last_page
    return {
        "status": "peerj_reference_format_pass" if all(checks.values()) else "peerj_reference_format_fail",
        "main_docx": main_path.name,
        "main_docx_sha256": sha256(main_path),
        "main_pdf": pdf_path.name,
        "main_pdf_sha256": sha256(pdf_path),
        "pdf_pages": pages,
        "n_references": len(references),
        "n_dois": sum("DOI:" in reference for reference in references),
        "n_official_urls": sum("Available at " in reference for reference in references),
        "citation_tokens": citation_tokens(references),
        "uncited_references": missing,
        "checks": checks,
        "style_source": "https://peerj.com/about/author-instructions/#manuscript-text-style",
        "access_date": ACCESS_DATE,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", default=None)
    parser.add_argument("--pdf", default=None)
    parser.add_argument("--out", default=str(ROOT / "evidence/peerj_reference_format/audit.json"))
    args = parser.parse_args()
    dist = review_root()
    result = audit(Path(args.main) if args.main else dist / DOCX_NAME,
                   Path(args.pdf) if args.pdf else dist / PDF_NAME)
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    Path(args.out).write_text(encoded)
    print(encoded, end="")
    if result["status"] != "peerj_reference_format_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
