"""A PDF CV as a clean Word copy (Stage 19, DECISIONS 66).

`pdf_read.py` reads the file in its own process with limits on time, memory and pages. Here the
result is written as a one-column Word document and compared word by word with what was read. A
file that cannot be read for certain is refused with a reason; nothing is guessed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config import Settings, get_settings
from core.ingest.safe_unzip import UnsafeDocument

log = logging.getLogger(__name__)

MAX_JOINED = 60  # letters in a word put together again
ROOT = Path(__file__).resolve().parents[2]
NOT_SURE = (
    "I could not read this PDF reliably, and I don't want to guess what your CV says. "
    "Please upload it as a Word file (.docx)."
)
REASONS = {
    "password": (
        "This PDF is password-protected. Please upload a version without a password, or the .docx."
    ),
    "damaged": "This PDF is damaged and cannot be opened.",
    "scan": (
        "This PDF is a scan or a picture, so it holds no text I can read. "
        "Please upload your CV as a Word file (.docx)."
    ),
    "page_size": "The pages of this PDF are too large for a CV.",
    "too_long": "This PDF holds too much text for a CV.",
    "limits": "This PDF takes too long to read. Please upload your CV as a Word file (.docx).",
    "unreadable": (
        "The fonts in this PDF hide which letters they show, so I can't read it. "
        "Please upload your CV as a Word file (.docx)."
    ),
}
_FONTS = {
    "arial": "Arial",
    "helvetica": "Arial",
    "liberationsans": "Arial",
    "carlito": "Calibri",
    "calibri": "Calibri",
    "caladea": "Cambria",
    "cambria": "Cambria",
    "times": "Times New Roman",
    "liberationserif": "Times New Roman",
    "georgia": "Georgia",
    "garamond": "Garamond",
    "verdana": "Verdana",
    "tahoma": "Tahoma",
    "trebuchet": "Trebuchet MS",
}


@dataclass
class PdfCopy:
    docx: Path
    pages: int  # of the PDF
    hidden_chars: int  # characters nobody can see, left out


def is_pdf(path: Path) -> bool:
    return Path(path).suffix.lower() == ".pdf"


def pdf_to_docx(pdf: Path, out: Path, settings: Settings | None = None) -> PdfCopy:
    """Read `pdf` and write its Word copy to `out`. Raises `UnsafeDocument` with a reason the
    user can read. Blocking: call it through `core.aio.in_thread`."""
    settings = settings or get_settings()
    found = read_pdf(Path(pdf), settings)
    document = write_document(found)
    check_words(found, document_texts(document))
    document.save(str(out))
    log.info("pdf copy pages=%d paragraphs=%d", found["pages"], len(found["paras"]))
    return PdfCopy(Path(out), found["pages"], found["hidden"])


def read_pdf(pdf: Path, settings: Settings) -> dict[str, Any]:
    """What the separate reading process found."""
    limit = settings.max_upload_mb
    if pdf.stat().st_size > limit * 1024 * 1024:
        raise UnsafeDocument(f"The file is larger than {limit} MB.")
    with pdf.open("rb") as file:
        if b"%PDF-" not in file.read(1024):
            raise UnsafeDocument("This file is not a valid PDF.")
    numbers = (settings.pdf_max_pages, settings.pdf_memory_mb, settings.pdf_timeout_s)
    command = [sys.executable, "-m", "core.ingest.pdf_read", str(pdf.resolve())]
    command += [str(n) for n in numbers]
    # One thread for the number library: each more reserves memory that counts for the limit.
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"}
    env |= {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=settings.pdf_timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        log.info("pdf reading stopped at the time limit")
        raise UnsafeDocument(REASONS["limits"]) from None
    try:
        found = json.loads(done.stdout)
    except ValueError:
        log.info("pdf reader ended code=%s", done.returncode)
        raise UnsafeDocument(REASONS["limits"]) from None
    if code := found.get("error"):
        log.info("pdf refused reason=%s kind=%s", code, found.get("kind", ""))
        if code == "pages":
            raise UnsafeDocument(
                f"This PDF has more than {settings.pdf_max_pages} pages, too many for a CV."
            )
        raise UnsafeDocument(REASONS.get(code, NOT_SURE))
    return found


# ---------------------------------------------------------------------------
# The check


def _bag(texts: Sequence[str]) -> Counter[str]:
    words = (re.sub(r"[\W_]+", "", w).casefold() for t in texts for w in t.split())
    return Counter(w for w in words if w)


def check_words(found: dict[str, Any], texts: Sequence[str]) -> None:
    """Every visible word is in the copy exactly once. The only change allowed is a word joined
    again that the page had cut or spaced out. A second reader must see the same letters."""
    seen, copy = _bag(found["seen"]), _bag([*texts, *found["dropped"]])
    missing, added = seen - copy, copy - seen
    for word in sorted(added.elements(), key=len, reverse=True):
        if len(word) > MAX_JOINED or not _rejoined(word, missing):
            log.warning("pdf check failed: words differ")
            raise UnsafeDocument(NOT_SURE)
    if missing.total():
        log.warning("pdf check failed: words lost count=%d", missing.total())
        raise UnsafeDocument(NOT_SURE)
    ours = Counter(c for w in seen.elements() for c in w if c.isalnum())
    second = Counter(found["second"])
    allowed = 3 + ours.total() // 100
    unknown = (_plain(ours) - second).total()
    lost = (second - _plain(ours) - Counter(found["hidden_letters"])).total()
    if unknown > allowed or lost > allowed:
        log.warning("pdf check failed: readers differ unknown=%d lost=%d", unknown, lost)
        raise UnsafeDocument(NOT_SURE)


def _plain(letters: Counter[str]) -> Counter[str]:
    import unicodedata

    out: Counter[str] = Counter()
    for c, n in letters.items():
        for d in unicodedata.normalize("NFKC", c).lower():
            if d.isalnum():
                out[d] += n
    return out


def _rejoined(word: str, missing: Counter[str]) -> bool:
    """Take parts that make up `word` out of `missing`, the longest first. What is left at the
    end shows if they were the wrong ones."""
    if not word:
        return True
    for end in range(len(word), 0, -1):
        part = word[:end]
        if missing[part] > 0:
            missing[part] -= 1
            if _rejoined(word[end:], missing):
                return True
            missing[part] += 1
    return False


# ---------------------------------------------------------------------------
# The Word copy


def document_texts(document: Any) -> list[str]:
    """Every paragraph text of the copy, as the next steps will read it."""
    from docx.oxml.ns import qn

    section = document.sections[0]
    out = []
    for root in (document.element.body, section.header._element, section.footer._element):
        for p in root.iter(qn("w:p")):
            parts = [
                "\t" if el.tag == qn("w:tab") else el.text or ""
                for el in p.iter(qn("w:t"), qn("w:tab"))
            ]
            out.append("".join(parts))
    return out


def _font(name: str) -> str:
    plain = re.sub(r"[^a-z]", "", name.split("+")[-1].lower())
    return next((font for key, font in _FONTS.items() if plain.startswith(key)), "Calibri")


def write_document(found: dict[str, Any]) -> Any:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Pt(found["width"]), Pt(found["height"])
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Pt(54))
    wide = Pt(found["width"]) - 2 * Pt(54)
    font, body = _font(found["font"]), min(12.0, max(8.0, found["body"]))
    for name in ("Normal", "Title", "Heading 1", "List Bullet"):
        style = document.styles[name]
        style.font.name = font
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in [a for a in fonts.attrib if a.endswith("Theme")]:
            del fonts.attrib[attr]
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(attr), font)
        style.paragraph_format.space_after = Pt(3)
        style.paragraph_format.space_before = Pt(0)
    normal = document.styles["Normal"]
    normal.font.size = Pt(body)
    normal.paragraph_format.line_spacing = 1.05
    _look(document.styles["Title"], found, "title", body * 1.8, (body * 1.2, 28))
    _look(document.styles["Heading 1"], found, "heading", body * 1.2, (body, 18))
    document.styles["Heading 1"].paragraph_format.space_before = Pt(body * 0.8)
    border = document.styles["Title"].element.find(f"{qn('w:pPr')}/{qn('w:pBdr')}")
    if border is not None:
        border.getparent().remove(border)

    styles = {"title": "Title", "heading": "Heading 1", "bullet": "List Bullet"}
    for para in found["paras"]:
        if para["kind"] == "table":
            _table(document, para["rows"])
            continue
        p = document.add_paragraph(style=styles.get(para["kind"], "Normal"))
        for run in para["runs"]:
            _run(p, run, plain=para["kind"] in ("title", "heading"))
        if para["center"]:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        text = "".join(r["t"] for r in para["runs"])
        if text.count("\t") == 1 and len(text.split("\t")[1]) <= 40:
            p.paragraph_format.tab_stops.add_tab_stop(wide, WD_TAB_ALIGNMENT.RIGHT)
        elif para["kind"] == "text" and len(para["runs"]) == 1 and abs(para["size"] - body) > 0.7:
            p.runs[0].font.size = Pt(min(20.0, max(7.0, para["size"])))
    for place, texts in ((section.header, found["header"]), (section.footer, found["footer"])):
        for i, text in enumerate(texts):
            p = place.paragraphs[0] if i == 0 else place.add_paragraph()
            p.add_run(text).font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    return document


def _look(style: Any, found: dict, kind: str, usual: float, limits: tuple[float, float]) -> None:
    from docx.shared import Pt, RGBColor

    first = next((p for p in found["paras"] if p["kind"] == kind), None)
    size = first["size"] if first else usual
    style.font.size = Pt(min(limits[1], max(limits[0], size)))
    style.font.bold = True
    color = tuple(first["color"]) if first and first["color"] else (0, 0, 0)
    # White on a dark panel cannot stay white on a white page.
    light = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2] > 130
    style.font.color.rgb = RGBColor(*((0, 0, 0) if light else color))


def _run(p: Any, piece: dict[str, Any], plain: bool) -> None:
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    run = p.add_run(piece["t"])
    if not plain:
        run.bold = piece["b"] or None
    run.italic = piece["i"] or None
    if piece["l"]:
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), p.part.relate_to(piece["l"], RELATIONSHIP_TYPE.HYPERLINK, True))
        p._p.append(link)
        link.append(run._r)


def _table(document: Any, rows: list[list[str]]) -> None:
    columns = max(len(r) for r in rows)
    table = document.add_table(rows=len(rows), cols=columns, style="Table Grid")
    for row, cells in zip(table.rows, rows, strict=True):
        for cell, text in zip(row.cells, cells, strict=False):
            cell.text = text
    document.add_paragraph()
