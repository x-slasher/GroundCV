"""Locks, and replacing or deleting stored files."""

from __future__ import annotations

import contextlib
import fcntl
import itertools
import logging
import os
import shutil
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import IO

log = logging.getLogger(__name__)

MAX_NAME_BYTES = 200  # most disks allow 255; the rest is for endings added later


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


def copy_limited(source: Path, target: Path, limit: int) -> bool:
    """Copy an ordinary file of at most `limit` bytes. False, with nothing left behind, for a
    larger file or for anything else, such as a device behind a link."""
    if not stat.S_ISREG(os.stat(source).st_mode):  # before opening: a pipe would wait forever
        return False
    if same_file(source, target):
        return source.stat().st_size <= limit
    copied = 0
    with source.open("rb") as read, target.open("wb") as write:
        if os.fstat(read.fileno()).st_size <= limit:
            while copied <= limit and (block := read.read(1024 * 1024)):
                copied += len(block)
                write.write(block)
        else:
            copied = limit + 1
    if copied > limit:
        delete(target)
        return False
    return True


def keep_copy(source: Path, folder: Path, name: str, avoid: Sequence[Path] = ()) -> Path:
    """Copy `source` into `folder` as `name`, or as "name-2", "name-3" ... when that name is taken
    by another file. A file with the same content is used as it is. Never writes over anything."""
    folder.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    stem, suffix = Path(name).stem, Path(name).suffix
    while len(f"{stem}{suffix}".encode()) > MAX_NAME_BYTES:
        stem = stem[:-1]
    taken = {os.path.abspath(p).casefold() for p in avoid}
    for number in itertools.count(1):
        target = folder / (f"{stem}{suffix}" if number == 1 else f"{stem}-{number}{suffix}")
        if os.path.abspath(target).casefold() in taken:
            continue
        try:
            with target.open("xb") as write:
                write.write(data)
            return target
        except FileExistsError:
            if target.is_file() and not target.is_symlink() and target.read_bytes() == data:
                return target
    raise AssertionError  # pragma: no cover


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
