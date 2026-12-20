#!/usr/bin/env python
"""Merge append-only NOTES.md sections from local and remote without silent data loss."""
import argparse
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

HEADER = re.compile(r"^## (\d+)\. (.+)$", re.MULTILINE)


def _sections(text: str) -> tuple[str, dict[tuple[int, str], str]]:
    matches = list(HEADER.finditer(text))
    if not matches:
        raise ValueError("NOTES.md has no numbered sections")
    preamble = text[:matches[0].start()].strip()
    sections = {}
    for index, match in enumerate(matches):
        key = (int(match.group(1)), match.group(2))
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        content = text[match.start():end].strip()
        if key in sections and sections[key] != content:
            raise ValueError(f"conflicting section {key} within one NOTES.md")
        sections[key] = content
    return preamble, sections


def _merge_text(local: str, remote: str) -> str:
    local_preamble, local_sections = _sections(local)
    remote_preamble, remote_sections = _sections(remote)
    if local_preamble != remote_preamble:
        raise ValueError("NOTES.md preambles differ; manual resolution required")
    conflicts = [number for number in local_sections.keys() & remote_sections.keys()
                 if local_sections[number] != remote_sections[number]]
    if conflicts:
        raise ValueError(f"conflicting NOTES.md sections require manual resolution: {conflicts}")
    merged = local_sections | remote_sections
    return "\n\n".join([local_preamble] + [merged[key] for key in sorted(merged)]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--remote", default=os.environ.get("SUBMERGE_REMOTE", "msi@192.168.1.32"))
    parser.add_argument("--remote_root", default=os.environ.get("SUBMERGE_REMOTE_ROOT", "/home/msi/llm_svd"))
    args = parser.parse_args()
    local = Path(args.local_root) / "results_rev7/NOTES.md"
    ssh = os.environ.get("RSYNC_RSH", "ssh -o BatchMode=yes -o ConnectTimeout=10")
    with tempfile.TemporaryDirectory(prefix="submerge_notes_") as directory:
        remote_copy = Path(directory) / "NOTES.md"
        subprocess.run(["rsync", "-rt", "--checksum", "-e", ssh,
                        f"{args.remote}:{args.remote_root}/results_rev7/NOTES.md", str(remote_copy)],
                       check=True)
        merged = _merge_text(local.read_text(), remote_copy.read_text())
    temporary = local.with_suffix(".merge.tmp")
    temporary.write_text(merged)
    os.replace(temporary, local)
    subprocess.run(["rsync", "-rt", "--checksum", "-e", ssh, str(local),
                    f"{args.remote}:{args.remote_root}/results_rev7/NOTES.md"], check=True)
    print(f"NOTES merge complete: sections={len(_sections(merged)[1])}, "
          f"sha256={hashlib.sha256(merged.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
