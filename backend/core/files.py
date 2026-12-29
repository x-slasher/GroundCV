"""Locks, and replacing or deleting stored files."""

from __future__ import annotations

import contextlib
import fcntl
import logging
import shutil
from pathlib import Path
from typing import IO

log = logging.getLogger(__name__)


def try_lock(path: Path) -> IO[bytes] | None:
    """Lock the file `path` (created if needed) for this process; None when it is taken."""
    handle = path.open("ab")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except OSError:
        handle.close()
        raise
    return handle


def unlock(handle: IO[bytes]) -> None:
    try:
        fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        handle.close()


def same_file(a: Path, b: Path) -> bool:
    """Whether both paths lead to one existing file, also through a link or, on a disk that does
    not tell them apart, in other upper and lower case."""
    try:
        return a.samefile(b)
    except OSError:  # one of them does not exist
        return False


def delete(path: Path) -> bool:
    """Delete a file or a folder with everything in it. False (and a warning without the name)
    when something is left."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
    if not path.exists():
        return True
    log.warning("stored data could not be deleted completely")
    return False
