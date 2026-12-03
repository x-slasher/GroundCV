"""Output file names (DECISIONS 33): `<original stem>_<company>` or `<stem>_<YYYY-MM-DD>`."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from pathlib import Path

MAX_COMPANY = 40
_UNSAFE = re.compile(r"[^\w\-]+")


def safe_part(text: str, limit: int = MAX_COMPANY) -> str:
    """File-system safe: ASCII letters, digits, hyphen and underscore; spaces become _."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    cleaned = _UNSAFE.sub("_", plain.strip()).strip("_-")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:limit].rstrip("_-")


def output_stem(original: Path | str, company: str | None, today: date | None = None) -> str:
    stem = safe_part(Path(original).stem, 80) or "cv"
    suffix = safe_part(company or "")
    if not suffix:
        suffix = (today or date.today()).isoformat()
    return f"{stem}_{suffix}"


def output_paths(
    original: Path | str, company: str | None, folder: Path, today: date | None = None
) -> tuple[Path, Path]:
    stem = output_stem(original, company, today)
    return folder / f"{stem}.docx", folder / f"{stem}.pdf"
