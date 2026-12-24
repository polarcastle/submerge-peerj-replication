#!/usr/bin/env python
"""参考文献真实性核验：用 arXiv 官方 API 比对稿中条目的作者、标题与年份。

只读 docx，不修改稿件。无第三方依赖（标准库 + python-docx）。

用法：
    python3 scripts/rev7_reference_audit.py \
        --docx paper/SubMerge_SCI_Journal_Paper_EN_rev7.docx \
        --out results_rev7/env/reference_audit.json

离线模式（已缓存时不访问网络）：
    python3 scripts/rev7_reference_audit.py --from_cache results_rev7/env/reference_audit.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

import docx

ATOM = "{http://www.w3.org/2005/Atom}"
API = "https://export.arxiv.org/api/query?id_list={ids}&max_results={n}"


def extract_refs(path: Path) -> list[dict]:
    d = docx.Document(str(path))
    texts = [p.text.strip() for p in d.paragraphs]
    try:
        start = texts.index("References")
    except ValueError:
        raise SystemExit("no References section")
    out = []
    for t in texts[start + 1:]:
        if not t:
            continue
        if t.startswith(("Statements and Declarations", "Appendix", "Acknowledg")):
            break
        m = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", t)
        first = re.match(r"([A-ZÀ-Þ\u0100-\u017f][A-Za-zÀ-ÿ\u0100-\u017f'’\-]+)", t)
        year = re.search(r"\((\d{4})[a-z]?\)", t)
        title = ""
        if year:
            rest = t[year.end():].strip()
            title = re.split(r"[.?]\s+(?:In:|arXiv preprint|Proceedings)", rest)[0].strip().rstrip(".")
        out.append({
            "raw": t,
            "arxiv": m.group(1) if m else None,
            "cited_first_author": first.group(1) if first else "",
            "cited_year": year.group(1) if year else "",
            "cited_title": title,
        })
    return out


def query_arxiv(ids: list[str]) -> dict[str, dict]:
    found = {}
    for i in range(0, len(ids), 20):
        batch = ids[i:i + 20]
        url = API.format(ids=",".join(batch), n=len(batch))
        try:
            raw = urllib.request.urlopen(url, timeout=45).read()
        except Exception as exc:
            for b in batch:
                found[b] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        root = ET.fromstring(raw)
        for entry in root.findall(f"{ATOM}entry"):
            eid = entry.findtext(f"{ATOM}id") or ""
            m = re.search(r"abs/(\d{4}\.\d{4,5})", eid)
            if not m:
                continue
            authors = [a.findtext(f"{ATOM}name") or "" for a in entry.findall(f"{ATOM}author")]
            title = re.sub(r"\s+", " ", entry.findtext(f"{ATOM}title") or "").strip()
            published = (entry.findtext(f"{ATOM}published") or "")[:4]
            journal = entry.findtext("{http://arxiv.org/schemas/atom}journal_ref") or ""
            comment = entry.findtext("{http://arxiv.org/schemas/atom}comment") or ""
            found[m.group(1)] = {
                "title": title,
                "authors": authors,
                "published_year": published,
                "journal_ref": journal,
                "comment": comment,
            }
        time.sleep(3)
    return found


def surname(name: str) -> str:
    parts = name.strip().split()
    return parts[-1] if parts else ""


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def audit(refs: list[dict], remote: dict[str, dict]) -> dict:
    rows = []
    for r in refs:
        aid = r["arxiv"]
        if not aid:
            rows.append({**r, "status": "no_arxiv_id"})
            continue
        info = remote.get(aid)
        if not info:
            rows.append({**r, "status": "not_found_on_arxiv"})
            continue
        if "error" in info:
            rows.append({**r, "status": "query_error", "detail": info["error"]})
            continue
        problems = []
        actual_first = surname(info["authors"][0]) if info["authors"] else ""
        if actual_first and norm(actual_first) != norm(r["cited_first_author"]):
            problems.append(f"first author: cited '{r['cited_first_author']}' vs actual '{actual_first}'")
        sim = SequenceMatcher(None, norm(r["cited_title"]), norm(info["title"])).ratio()
        if sim < 0.90:
            problems.append(f"title mismatch ({sim:.0%}): cited '{r['cited_title']}' vs actual '{info['title']}'")
        if r["cited_year"] and info["published_year"] and abs(int(r["cited_year"]) - int(info["published_year"])) > 1:
            problems.append(f"year: cited {r['cited_year']} vs submitted {info['published_year']}")
        venue = info["journal_ref"] or info["comment"]
        rows.append({
            **r,
            "status": "mismatch" if problems else "verified",
            "problems": problems,
            "actual_first_author": actual_first,
            "actual_authors": info["authors"],
            "actual_title": info["title"],
            "title_similarity": round(sim, 3),
            "venue_note": venue,
        })
    return {
        "n_references": len(refs),
        "n_with_arxiv": sum(1 for r in refs if r["arxiv"]),
        "n_verified": sum(1 for x in rows if x["status"] == "verified"),
        "n_mismatch": sum(1 for x in rows if x["status"] == "mismatch"),
        "n_not_found": sum(1 for x in rows if x["status"] == "not_found_on_arxiv"),
        "records": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default="paper/SubMerge_SCI_Journal_Paper_EN_rev7.docx")
    ap.add_argument("--out", default="results_rev7/env/reference_audit.json")
    ap.add_argument("--from_cache", default=None, help="离线复核已有报告")
    args = ap.parse_args()

    if args.from_cache:
        report = json.loads(Path(args.from_cache).read_text(encoding="utf8"))
    else:
        refs = extract_refs(Path(args.docx))
        ids = [r["arxiv"] for r in refs if r["arxiv"]]
        remote = query_arxiv(ids)
        report = audit(refs, remote)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")

    print(f"references={report['n_references']} arxiv={report['n_with_arxiv']} "
          f"verified={report['n_verified']} mismatch={report['n_mismatch']} "
          f"not_found={report['n_not_found']}")
    for r in report["records"]:
        if r["status"] in ("mismatch", "not_found_on_arxiv", "query_error"):
            print(f"\n[{r['status']}] {r.get('arxiv')} {r['raw'][:95]}")
            for p in r.get("problems", []):
                print("   -", p)
            if r.get("detail"):
                print("   -", r["detail"])
    if report["n_mismatch"] or report["n_not_found"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
