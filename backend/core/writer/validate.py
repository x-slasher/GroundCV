"""Validate a written DOCX (PLAN 6.5 step 9): the zip opens, every XML part parses, and
python-docx opens it."""

from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree

from core.ingest.safe_xml import parse_bytes


class InvalidOutput(Exception):
    pass


def validate_docx(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise InvalidOutput(f"Damaged entry in the output: {bad}")
            for name in archive.namelist():
                if name.endswith((".xml", ".rels")):
                    parse_bytes(archive.read(name))
    except (zipfile.BadZipFile, etree.XMLSyntaxError) as exc:
        raise InvalidOutput(f"The output is not a valid DOCX ({type(exc).__name__}).") from exc
    import docx

    try:
        docx.Document(str(path))
    except Exception as exc:  # python-docx raises several types
        raise InvalidOutput(
            f"Word processors may not open the output ({type(exc).__name__})."
        ) from exc
