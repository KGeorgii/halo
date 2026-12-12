"""Rows on the Volume. Every writer appends to a file of its own (<stem>.<token>.jsonl), so two containers never
write the same file, even when a restarted job overlaps the one it replaces; readers merge all of a stem's files."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    """The rows of a JSONL file; a line cut short by a killed writer is skipped."""
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def files(directory: Path, stem: str = "*") -> list[Path]:
    """<stem>.jsonl and every <stem>.<token>.jsonl in the directory, oldest first."""
    found = set(directory.glob(f"{stem}.jsonl")) | set(directory.glob(f"{stem}.*.jsonl"))
    return sorted(found, key=lambda path: (path.stat().st_mtime, path.name))


def read_all(directory: Path, stem: str = "*") -> list[dict]:
    rows = []
    for path in files(directory, stem):
        rows += read_jsonl(path)
    return rows


def stem_of(path: Path) -> str:
    """The stem a writer's file belongs to: small4.20261209-0301-ab12cd.jsonl -> small4."""
    return path.name.split(".", 1)[0]


def new_file(directory: Path, stem: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{stem}.{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:6]}.jsonl"
