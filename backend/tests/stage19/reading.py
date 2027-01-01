"""Read the Word copy of a PDF back, the way the app does."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from core.ingest.pdf import PdfCopy, pdf_to_docx
from core.ingest.pipeline import ingest

BODY = "word/document.xml"
_CELL = re.compile(r"^(.*?)/tc\[\d+\]")


@dataclass
class Line:
    """One paragraph of the copy, or one row of a table with its cells joined by a tab."""

    text: str
    section: str
    is_heading: bool
    is_bullet: bool
    in_table: bool


def squeeze(text: str) -> str:
    """Single spaces; a tab stays a tab."""
    return "\t".join(" ".join(cell.split()) for cell in text.strip().split("\t"))


def read_back(docx: Path, work: Path) -> list[Line]:
    """The body of the copy in order. Word headers and footers are left out."""
    work.mkdir(parents=True, exist_ok=True)
    lines: list[Line] = []
    last_row = None
    for region in ingest(docx, work).region_map.non_empty():
        if region.part != BODY:
            continue
        cell = _CELL.match(region.address)
        row = cell.group(1) if cell else None
        if row is not None and row == last_row:
            lines[-1].text += "\t" + squeeze(region.text)
            continue
        last_row = row
        lines.append(
            Line(
                squeeze(region.text),
                region.section,
                region.is_heading,
                region.is_bullet,
                region.table is not None,
            )
        )
    return lines


def convert(pdf: Path, folder: Path) -> tuple[PdfCopy, list[Line]]:
    copy = pdf_to_docx(pdf, folder / f"{pdf.stem}.docx")
    return copy, read_back(copy.docx, folder / f"{pdf.stem}-work")
