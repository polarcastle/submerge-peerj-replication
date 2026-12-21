#!/usr/bin/env python
"""Regenerate package and dist manifests after intentional delivery changes."""
import hashlib
from pathlib import Path


def write_manifest(root: Path, name: str) -> tuple[Path, int]:
    root = root.resolve()
    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if (relative.as_posix() == name
                or any(part in {".git", "__pycache__", ".pytest_cache", "build"}
                       or part.startswith(".venv") or part.endswith(".egg-info")
                       for part in relative.parts)
                or relative.name.startswith("~$")
                or relative.name.endswith(":Zone.Identifier")):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{digest}  {relative.as_posix()}")
    destination = root / name
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("\n".join(entries) + "\n")
    temporary.replace(destination)
    return destination, len(entries)


def main() -> None:
    package = Path(__file__).resolve().parents[1]
    dist = package.parent
    for root, name in ((package, "manifest.sha256"), (dist, "SubMerge_revision_manifest.sha256")):
        path, count = write_manifest(root, name)
        print(f"{path}: {count} files")


if __name__ == "__main__":
    main()
