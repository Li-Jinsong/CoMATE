"""Where the bundled ARC-AGI-3 games live.

``ENVIRONMENTS_DIR`` is written relative to the repository root, but the
harness subprocess runs with ``harness/`` as its working directory. Resolving
the path in one place keeps every entry point pointed at the same bundled
games without asking the reader to configure an absolute path.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENVIRONMENTS_DIR = REPO_ROOT / "arc_agi_3" / "environment_files"


def environments_dir(value: str | None = None) -> str:
    """Return the absolute directory holding the bundled game files."""

    raw = (value if value is not None else os.getenv("ENVIRONMENTS_DIR", "")) or ""
    raw = raw.strip()
    path = Path(raw).expanduser() if raw else DEFAULT_ENVIRONMENTS_DIR
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve())
