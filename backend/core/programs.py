"""Finding LibreOffice, the separate program that makes the PDF."""

from __future__ import annotations

import shutil


def libreoffice() -> str | None:
    """The full path of LibreOffice's `soffice`, or None when it is not installed."""
    return shutil.which("soffice") or shutil.which("libreoffice")
