"""File operations that Windows does differently (Stage 16): locks, and deleting or replacing a
file that another program holds open for a moment. On Linux and a Mac they are the plain calls."""

from __future__ import annotations

import contextlib
import logging
import shutil
import time
from pathlib import Path
from typing import IO

from core import programs

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

# Windows refuses to delete or replace an open file. A virus scanner or a download that is just
# ending holds one only briefly, so it is tried again for about a second.
_WAITS = (0.05, 0.1, 0.2, 0.3, 0.4)


def try_lock(path: Path) -> IO[bytes] | None:
    """Lock the file `path` (created if needed) for this process; None when it is taken."""
    handle = path.open("ab")
    try:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
    except OSError as exc:
        handle.close()
        if fcntl is not None and not isinstance(exc, BlockingIOError):
            raise
        return None
    return handle


def unlock(handle: IO[bytes]) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_UN)
        else:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
    finally:
        handle.close()


def same_file(a: Path, b: Path) -> bool:
    """Whether both paths lead to one existing file, also through a link or, on a disk that does
    not tell them apart, in other upper and lower case."""
    try:
        return a.samefile(b)
    except OSError:  # one of them does not exist
        return False


def _waits() -> tuple[float, ...]:
    return (*_WAITS, 0.0) if programs.is_windows() else (0.0,)


def replace(source: Path, target: Path) -> None:
    """Move `source` over `target` in one step."""
    waits = _waits()
    for attempt, wait in enumerate(waits, 1):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == len(waits):
                raise
        time.sleep(wait)


def delete(path: Path) -> bool:
    """Delete a file or a folder with everything in it. False (and a warning without the name)
    when something is left."""
    for wait in _waits():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        if not path.exists():
            return True
        time.sleep(wait)
    log.warning("stored data could not be deleted completely")
    return False
