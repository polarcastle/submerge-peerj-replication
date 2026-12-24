#!/usr/bin/env python
"""Rebuild package and dist SHA-256 manifests after intentional PD changes."""
from pathlib import Path
import hashlib


def excluded(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return any(part in {".git", "__pycache__", ".pytest_cache"} for part in relative.parts) \
        or path.name.endswith((".pyc", ".tmp", ".log.tmp")) or path.name.startswith("~$")


def write_manifest(root: Path, output: Path, excluded_names=()) -> int:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or excluded(path, root) or path == output:
            continue
        relative = path.relative_to(root)
        if str(relative) in excluded_names:
            continue
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}")
    output.write_text("\n".join(rows) + "\n")
    return len(rows)


def main() -> None:
    package = Path(__file__).resolve().parents[1]
    dist = package.parent
    package_count = write_manifest(package, package / "manifest.sha256")
    dist_count = write_manifest(dist, dist / "SubMerge_revision_manifest.sha256")
    print({"package_entries": package_count, "dist_entries": dist_count})


if __name__ == "__main__":
    main()
