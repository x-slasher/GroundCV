"""Owner-only folders and files for stored CV data (hard rule 6)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

NOT_PRIVATE = (
    "Your data folder can't be made private, so other people who use this computer may be able to "
    "read your CV and chats. Move it to a folder that only your account can open."
)


def is_private(path: Path) -> bool:
    """Only this account can open `path`: it is the owner, and no one else has any right. A
    folder that is not there yet counts as private, as the app then makes it itself."""
    if not hasattr(os, "getuid"):  # not POSIX: the modes say nothing there
        return True
    try:
        info = path.stat()
    except FileNotFoundError:
        return True
    return info.st_uid == os.getuid() and not info.st_mode & 0o077


def _restrict(path: Path, mode: int) -> None:
    if path.stat().st_mode & 0o077:
        kind = "ignored"  # some file systems accept the change and do nothing
        try:
            path.chmod(mode)
        except OSError as exc:  # for example a folder owned by someone else
            kind = type(exc).__name__
        if path.stat().st_mode & 0o077:
            log.warning("could not make stored data private kind=%s", kind)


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
