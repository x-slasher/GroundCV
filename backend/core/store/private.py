"""Owner-only folders and files for stored CV data (hard rule 6).

Linux and Mac: file modes. Windows ignores modes, so there the folder gets an access list with
the user and the system account only; everything inside inherits it."""

from __future__ import annotations

import csv
import functools
import logging
import subprocess
from pathlib import Path

from core import programs

log = logging.getLogger(__name__)

WINDOWS_SYSTEM_ACCOUNT = "*S-1-5-18"  # backups and disk checks run as this account
_secured: set[Path] = set()  # Windows: done once per process, it starts a program


@functools.lru_cache(maxsize=1)
def _windows_user() -> str:
    """The user's security identifier; it does not depend on the language of Windows."""
    out = subprocess.run(
        [programs.windows_tool("whoami"), "/user", "/fo", "csv", "/nh"],
        capture_output=True, text=True, timeout=30, check=True,
        creationflags=programs.NO_WINDOW,
    ).stdout  # fmt: skip
    return "*" + next(csv.reader([out.strip()]))[-1]


def _restrict_windows(path: Path) -> None:
    path = path.resolve()
    if path in _secured or any(parent in _secured for parent in path.parents):
        return
    rights = "(OI)(CI)F" if path.is_dir() else "F"
    try:
        accounts = (_windows_user(), WINDOWS_SYSTEM_ACCOUNT)
        grants = [f"{account}:{rights}" for account in accounts]
        # `/reset` first: `/grant:r` alone keeps rights that were given to other accounts.
        for change in (["/reset"], ["/inheritance:r", "/grant:r", *grants]):
            subprocess.run(
                [programs.windows_tool("icacls"), str(path), *change, "/q"],
                capture_output=True, timeout=60, check=True, creationflags=programs.NO_WINDOW,
            )  # fmt: skip
    except (OSError, subprocess.SubprocessError, StopIteration, IndexError) as exc:
        log.warning("could not make stored data private kind=%s", type(exc).__name__)
        return
    _secured.add(path)


def _restrict(path: Path, mode: int) -> None:
    if programs.is_windows():
        _restrict_windows(path)
    elif path.stat().st_mode & 0o077:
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
