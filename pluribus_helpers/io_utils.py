"""Atomic result files and resumable run directories."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path


@contextmanager
def atomic_output(path: Path):
    """Yield a temporary sibling of ``path`` that replaces it when the block succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=path.suffix,
                                     delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_atomic(path: str | Path, payload: object) -> None:
    with atomic_output(Path(path)) as temporary:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def read_json_checkpoint(path: Path) -> dict:
    """The JSON object in ``path``, or an empty dict if it is missing or unreadable."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = sorted({field for row in rows for field in row})
    with atomic_output(Path(path)) as temporary, temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def sweep_run_directory(output_root: Path) -> Path:
    """A new timestamped run directory, or the newest one if PLURIBUS_RESUME_SWEEP=1."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if os.getenv("PLURIBUS_RESUME_SWEEP") == "1":
        previous = sorted(path for path in output_root.glob("????????T??????Z-*") if path.is_dir())
        if previous:
            return previous[-1]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(tempfile.mkdtemp(prefix=f"{timestamp}-", dir=output_root))
