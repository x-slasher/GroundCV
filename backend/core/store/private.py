"""Owner-only folders and files for stored CV data (hard rule 6)."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def _restrict(path: Path, mode: int) -> None:
    if path.stat().st_mode & 0o077:
        try:
            path.chmod(mode)
        except OSError as exc:  # for example a folder owned by someone else
            log.warning("could not make stored data private kind=%s", type(exc).__name__)


def private_dir(path: Path) -> Path:
    """Create `path` if needed and let only its owner open it. Nothing inside can then be
    read by another user, whatever the modes of the files are."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _restrict(path, 0o700)
    return path


def private_file(path: Path) -> Path:
    """Let only the owner read and write `path`, created first if needed."""
    path.touch(mode=0o600, exist_ok=True)
    _restrict(path, 0o600)
    return path
