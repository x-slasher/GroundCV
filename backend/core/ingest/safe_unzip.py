"""Validate and read a DOCX zip safely (PLAN 6.5 step 1).

Rejects path traversal, absolute paths, symlinks, encrypted or duplicate entries, files
over `max_upload_mb`, more than `max_unzipped_mb` uncompressed (declared or actual),
compression ratio over 100, a compression method Word does not use, missing required parts,
macro-enabled documents, old .doc files and anything that is not a zip. Every rejection raises
`UnsafeDocument` with a reason a user can read.
"""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path, PurePosixPath

from lxml import etree

from core.config import Settings, get_settings
from core.ingest.safe_xml import parse_bytes

MAX_RATIO = 100
PER_ENTRY_RATIO_MIN_BYTES = 1 << 20  # per-entry ratio checked for entries over 1 MiB
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
REQUIRED = ("[Content_Types].xml", "word/document.xml")
# The other methods of `zipfile` unpack a whole chunk at once, whatever size was asked for.
METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
MACRO_MARKERS = ("macroEnabled", "vbaProject")


class UnsafeDocument(Exception):
    """The file was refused. `reason` is safe to show to the user."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _bad_name(name: str) -> bool:
    if not name or name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":"):
        return True
    parts = PurePosixPath(name.replace("\\", "/")).parts
    return any(part == ".." for part in parts)


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(info.external_attr >> 16)


def check_file(path: Path, settings: Settings | None = None) -> None:
    """Checks that need only the file itself (size and type)."""
    settings = settings or get_settings()
    if path.suffix.lower() == ".docm":
        raise UnsafeDocument(
            "Macro-enabled documents (.docm) are not accepted. Please send a .docx."
        )
    size = path.stat().st_size
    if size > settings.max_upload_mb * 1024 * 1024:
        raise UnsafeDocument(f"The file is larger than {settings.max_upload_mb} MB.")
    with path.open("rb") as handle:
        head = handle.read(8)
    if head == OLE_MAGIC:
        raise UnsafeDocument(
            "This looks like an old Word .doc file. Please save it as .docx and send that."
        )
    if not zipfile.is_zipfile(path):
        raise UnsafeDocument("This file is not a valid Word document (.docx).")


def read_parts(
    path: Path, settings: Settings | None = None
) -> tuple[list[zipfile.ZipInfo], dict[str, bytes], bytes]:
    """Validate the zip and return (entries in order, part bytes by name, archive comment)."""
    settings = settings or get_settings()
    path = Path(path)
    check_file(path, settings)
    limit = settings.max_unzipped_mb * 1024 * 1024
    zip_size = max(path.stat().st_size, 1)
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            names: set[str] = set()
            declared = 0
            for info in infos:
                if _bad_name(info.filename):
                    raise UnsafeDocument("The file contains an entry with an unsafe path.")
                if _is_symlink(info):
                    raise UnsafeDocument("The file contains a symbolic link, which is not allowed.")
                if info.flag_bits & 0x1:
                    raise UnsafeDocument("The file is encrypted or password-protected.")
                if info.compress_type not in METHODS:
                    raise UnsafeDocument("The file uses a zip feature that is not supported.")
                if info.filename in names:
                    raise UnsafeDocument("The file contains duplicate entries.")
                names.add(info.filename)
                declared += info.file_size
                if (
                    info.file_size > PER_ENTRY_RATIO_MIN_BYTES
                    and info.file_size / max(info.compress_size, 1) > MAX_RATIO
                ):
                    raise UnsafeDocument("The file is compressed suspiciously well (zip bomb).")
            if declared > limit:
                raise UnsafeDocument(
                    f"The file unpacks to more than {settings.max_unzipped_mb} MB."
                )
            if declared / zip_size > MAX_RATIO:
                raise UnsafeDocument("The file is compressed suspiciously well (zip bomb).")
            for required in REQUIRED:
                if required not in names:
                    raise UnsafeDocument(
                        "This file is not a valid Word document (a required part is missing)."
                    )
            parts: dict[str, bytes] = {}
            actual = 0
            for info in infos:
                if info.is_dir():
                    parts[info.filename] = b""
                    continue
                with archive.open(info) as handle:
                    data = handle.read(info.file_size + 1)
                if len(data) > info.file_size:
                    raise UnsafeDocument("The file is damaged (an entry is larger than declared).")
                actual += len(data)
                if actual > limit:
                    raise UnsafeDocument(
                        f"The file unpacks to more than {settings.max_unzipped_mb} MB."
                    )
                parts[info.filename] = data
            comment = archive.comment
    except zipfile.BadZipFile as exc:
        raise UnsafeDocument("The file is damaged and cannot be opened.") from exc
    except (zipfile.LargeZipFile, NotImplementedError, RuntimeError) as exc:
        raise UnsafeDocument("The file uses a zip feature that is not supported.") from exc

    _check_macros(parts)
    return infos, parts, comment


def _check_macros(parts: dict[str, bytes]) -> None:
    if any(name.lower().endswith("vbaproject.bin") for name in parts):
        raise UnsafeDocument(
            "Macro-enabled documents (.docm) are not accepted. Please send a .docx."
        )
    try:
        types = parse_bytes(parts["[Content_Types].xml"]).getroot()
    except etree.XMLSyntaxError as exc:
        raise UnsafeDocument("The file is damaged (its content list cannot be read).") from exc
    for el in types.iter():
        content_type = el.get("ContentType", "") if isinstance(el.tag, str) else ""
        if any(marker in content_type for marker in MACRO_MARKERS):
            raise UnsafeDocument(
                "Macro-enabled documents (.docm) are not accepted. Please send a .docx."
            )
