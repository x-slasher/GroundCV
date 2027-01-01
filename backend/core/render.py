"""Render checks (PLAN 6.6, R16, R59): LibreOffice PDF conversion, page count, page images,
and the layout check.

Each conversion uses its own temporary LibreOffice profile and a timeout; a hung conversion
is killed. The layout check has three parts:
(a) every unedited paragraph renders with the same font, size and x position (y may move),
    from pdfplumber word positions;
(b) header and footer bands and page-anchored text boxes are pixel-identical within tolerance;
(c) everything before the first edit is pixel-identical; later content may reflow.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import tempfile
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from core import programs, tracing
from core.config import Settings, get_settings
from core.ingest.offline import offline_copy
from core.writer.shapes import Shape, Shapes

log = logging.getLogger(__name__)

PIXEL_TOLERANCE = 0.002  # share of differing pixels allowed in a compared area
X_TOLERANCE = 1.5  # points
HEADER_BAND = 0.07  # top and bottom share of the page treated as header and footer
DPI = 50
# Second layer for hard rule 5: web requests of LibreOffice go to a local port nobody listens on.
_NO_WEB = {
    "ooInetProxyType": "2",  # manual
    "ooInetHTTPProxyName": "127.0.0.1",
    "ooInetHTTPProxyPort": "9",
    "ooInetHTTPSProxyName": "127.0.0.1",
    "ooInetHTTPSProxyPort": "9",
    "ooInetNoProxy": "",
}
LO_SETTINGS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
    '<item oor:path="/org.openoffice.Inet/Settings">'
    + "".join(
        f'<prop oor:name="{name}" oor:op="fuse"><value>{value}</value></prop>'
        for name, value in _NO_WEB.items()
    )
    + "</item></oor:items>\n"
)
_PDFIUM_LOCK = threading.Lock()  # PDFium is not thread-safe


class RenderError(Exception):
    """LibreOffice could not convert the document (missing, failed or timed out)."""


def soffice_path() -> str:
    path = programs.libreoffice()
    if not path:
        raise RenderError("LibreOffice is not installed, so I can't make a PDF.")
    return path


async def _kill(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    await process.wait()


@tracing.traced("render")
async def to_pdf(docx: Path, out_dir: Path, settings: Settings | None = None) -> Path:
    """Convert with a fresh profile; kill and raise RenderError on timeout. LibreOffice gets a
    copy without links to other hosts or files, if the document has any (hard rule 5)."""
    settings = settings or get_settings()
    out_dir.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240
    with tempfile.TemporaryDirectory(prefix="groundcv-lo-") as tmp:
        profile = Path(tmp) / uuid.uuid4().hex
        (profile / "user").mkdir(parents=True)
        (profile / "user" / "registrymodifications.xcu").write_text(LO_SETTINGS, encoding="utf-8")
        source = await asyncio.to_thread(offline_copy, docx, Path(tmp) / "source")
        args = [
            soffice_path(),
            f"-env:UserInstallation={profile.as_uri()}",
            "--headless",
            "--norestore",
            "--convert-to",
            "pdf",
            "--outdir",
            str(out_dir),
            str(source),
        ]
        process = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(process.wait(), timeout=settings.soffice_timeout_s)
        except TimeoutError:
            await _kill(process)
            raise RenderError(
                f"Making the PDF took longer than {settings.soffice_timeout_s} seconds."
            ) from None
        except asyncio.CancelledError:
            await _kill(process)
            raise
    pdf = out_dir / (docx.stem + ".pdf")
    if process.returncode != 0 or not pdf.is_file():  # noqa: ASYNC240
        raise RenderError("LibreOffice could not convert the document.")
    return pdf


def page_count(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(str(pdf)).pages)


def _draw_pages(pdf: Path, out_dir: Path, dpi: int) -> list[Path]:
    import pypdfium2

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with _PDFIUM_LOCK:
        try:
            with pypdfium2.PdfDocument(pdf) as doc:
                digits = len(str(len(doc)))
                for number in range(len(doc)):
                    path = out_dir / f"page-{number + 1:0{digits}d}.png"
                    with (
                        contextlib.closing(doc[number]) as page,
                        contextlib.closing(page.render(scale=dpi / 72)) as bitmap,
                    ):
                        bitmap.to_pil().save(path)
                    paths.append(path)
        except (pypdfium2.PdfiumError, OSError) as exc:
            raise RenderError("The pages of the PDF could not be drawn.") from exc
    return paths


async def page_images(pdf: Path, out_dir: Path, dpi: int = DPI) -> list[Path]:
    """One PNG per page, in page order (PDFium, in a worker thread; DECISIONS 52)."""
    return await asyncio.to_thread(_draw_pages, pdf, out_dir, dpi)


@dataclass
class Word:
    page: int
    text: str
    x0: float
    top: float
    font: str
    size: float
    x1: float = 0.0


def pdf_words(pdf: Path) -> list[Word]:
    import pdfplumber

    out: list[Word] = []
    with pdfplumber.open(str(pdf)) as doc:
        for number, page in enumerate(doc.pages):
            for w in page.extract_words(extra_attrs=["fontname", "size"], keep_blank_chars=False):
                size = round(w["size"], 1)
                out.append(Word(number, w["text"], w["x0"], w["top"], w["fontname"], size, w["x1"]))
    return out


# ---------------------------------------------------------------------------
# Layout check


@dataclass
class Box:
    """A page-anchored area in points from the page's top left corner."""

    page: int
    x: float
    y: float
    width: float
    height: float


@dataclass
class LayoutReport:
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _line_starts(words: list[Word]) -> list[bool]:
    """True for a word that begins its printed line (no word left of it on the same line)."""
    starts = []
    for i, w in enumerate(words):
        j = i - 1
        while j >= 0 and _is_marker(words[j].text) and words[j].page == w.page:
            j -= 1  # bullet glyphs and list numbers do not count as words before it
        prev = words[j] if j >= 0 else None
        same_line = prev is not None and prev.page == w.page and abs(prev.top - w.top) < 2
        starts.append(not (same_line and prev.x0 < w.x0))
    return starts


def _is_marker(text: str) -> bool:
    return not any(c.isalnum() for c in text) or bool(re.fullmatch(r"\(?\d{1,2}[.)]", text))


def _locate(
    words: list[Word], tokens: Sequence[str], start: int, *, ends_line: bool = False
) -> int | None:
    """First position at or after `start` where `tokens` begin a printed line, so a paragraph
    is never matched against the same words in the middle of another paragraph. With
    `ends_line`, the tokens must also fill the line (the next word starts a new one): a short
    paragraph such as a heading then never matches a wrapped line of an edited paragraph that
    happens to begin with the same word."""
    n = len(tokens)
    starts = _line_starts(words)
    for i in range(start, len(words) - n + 1):
        if not (starts[i] and all(words[i + k].text == tokens[k] for k in range(n))):
            continue
        if ends_line and i + n < len(words) and not starts[i + n]:
            continue
        return i
    return None


def check_paragraphs(base: list[Word], edited: list[Word], unedited: Sequence[str]) -> list[str]:
    """(a) Each unedited paragraph's first words keep font, size and x position."""
    problems = []
    pb = pe = 0
    for index, text in enumerate(unedited):
        tokens = text.split()[:4]
        if not tokens:
            continue
        # A short paragraph that fills its line in the baseline (a heading, a one-line skill)
        # must fill its line in the output too. A short table cell that shares its line keeps
        # the plain rule.
        ib = _locate(base, tokens, pb, ends_line=True) if len(text.split()) <= 4 else None
        whole = ib is not None
        if ib is None:
            ib = _locate(base, tokens, pb)
        ie = _locate(edited, tokens, pe, ends_line=whole)
        if ib is None:
            continue  # not rendered in the baseline either (hidden or in a shape)
        if ie is None:
            problems.append(f"an unedited paragraph is missing from the output ({len(text)} chars)")
            continue
        pb, pe = ib + len(tokens), ie + len(tokens)
        for k in range(len(tokens)):
            a, b = base[ib + k], edited[ie + k]
            if a.font != b.font or abs(a.size - b.size) > 0.05 or abs(a.x0 - b.x0) > X_TOLERANCE:
                # Positions and font names only, never text (hard rule 6).
                log.warning(
                    "layout paragraph changed index=%d tokens=%d word=%d words=%d->%d "
                    "base=(%s %.1f x%.1f y%.1f) edited=(%s %.1f x%.1f y%.1f)",
                    index, len(tokens), k, ib, ie,
                    a.font, a.size, a.x0, a.top, b.font, b.size, b.x0, b.top,
                )  # fmt: skip
                problems.append(
                    f"an unedited paragraph changed font, size or position (page {b.page + 1})"
                )
                break
    return problems


def _diff_share(a: object, b: object, box: tuple[int, int, int, int]) -> float:
    from PIL import ImageChops

    ca, cb = a.crop(box), b.crop(box)  # type: ignore[attr-defined]
    if ca.size != cb.size or ca.size[0] == 0 or ca.size[1] == 0:
        return 1.0 if ca.size != cb.size else 0.0
    diff = ImageChops.difference(ca.convert("L"), cb.convert("L"))
    diff = diff.point(lambda v: 255 if v > 40 else 0)
    hist = diff.histogram()
    return hist[255] / (ca.size[0] * ca.size[1])


def check_pixels(
    base_pages: Sequence[Path],
    edited_pages: Sequence[Path],
    page_size_pt: tuple[float, float],
    boxes: Sequence[Box] = (),
    first_edit: tuple[int, float] | None = None,
    footer: bool = True,
) -> list[str]:
    """(b) header and footer bands and page-anchored boxes; (c) content before the first edit
    (page index and y in points from the top of that page)."""
    from PIL import Image

    problems = []
    for index, (pa, pb) in enumerate(zip(base_pages, edited_pages, strict=False)):
        a, b = Image.open(pa), Image.open(pb)
        width, height = a.size
        sx, sy = width / page_size_pt[0], height / page_size_pt[1]
        band = int(height * HEADER_BAND)
        areas = {"header": (0, 0, width, band)}
        if footer:
            areas["footer"] = (0, height - band, width, height)
        for box in boxes:
            if box.page == index:
                areas["text box"] = (
                    int(box.x * sx), int(box.y * sy),
                    int((box.x + box.width) * sx), int((box.y + box.height) * sy),
                )  # fmt: skip
        if first_edit is not None:
            page, y = first_edit
            if index < page:
                areas["content before the first edit"] = (0, 0, width, height)
            elif index == page and y * sy > band:
                areas["content before the first edit"] = (0, 0, width, max(band, int(y * sy) - 2))
        for name, area in areas.items():
            if _diff_share(a, b, area) > PIXEL_TOLERANCE:
                problems.append(f"{name} on page {index + 1} looks different")
    return problems


def page_size(pdf: Path) -> tuple[float, float]:
    from pypdf import PdfReader

    box = PdfReader(str(pdf)).pages[0].mediabox
    return float(box.width), float(box.height)


def first_edit_position(words: list[Word], edited_texts: Sequence[str]) -> tuple[int, float] | None:
    """Page and top of the earliest edited paragraph found in the baseline rendering."""
    best: tuple[int, float] | None = None
    for text in edited_texts:
        tokens = text.split()[:4]
        if not tokens:
            continue
        i = _locate(words, tokens, 0)
        if i is not None:
            spot = (words[i].page, words[i].top)
            best = spot if best is None or spot < best else best
    return best


async def layout_check(
    base_pdf: Path,
    edited_pdf: Path,
    *,
    unedited: Sequence[str],
    edited_texts: Sequence[str],
    boxes: Sequence[Box] = (),
    work_dir: Path,
) -> LayoutReport:
    # Reading and comparing pages takes up to a second, so it stays off the event loop (R43).
    base_words = await asyncio.to_thread(pdf_words, base_pdf)
    edited_words = await asyncio.to_thread(pdf_words, edited_pdf)
    report = LayoutReport(
        await asyncio.to_thread(check_paragraphs, base_words, edited_words, unedited)
    )
    base_pages = await page_images(base_pdf, work_dir / "base")
    edited_pages = await page_images(edited_pdf, work_dir / "edited")
    report.problems += await asyncio.to_thread(
        check_pixels,
        base_pages,
        edited_pages,
        page_size(base_pdf),
        boxes,
        first_edit_position(base_words, edited_texts),
    )
    return report


# ---------------------------------------------------------------------------
# CVs made of shapes (Stage 18)


def _in_shape(word: Word, rect: tuple[float, float, float, float], slack: float) -> bool:
    x, y, w, h = rect
    return x - 2 <= word.x0 and word.x1 <= x + w + 2 and y - 2 <= word.top <= y + h + slack


def _squeeze(text: str) -> str:
    return "".join(text.split())


def check_shapes(base: list[Word], edited: list[Word], shapes: Shapes) -> list[str]:
    """Every word that was not edited has the same font, size and place, moved down by exactly
    the distance of its shape. Every other word belongs to a line that was changed or added and
    stays inside its shape. Problems hold no text (hard rule 6)."""
    problems: list[str] = []
    every = [s for s in [*shapes.items, *shapes.removed] if s.before and s.text]
    gone = {id(s) for s in shapes.removed}
    left = list(edited)
    for word in base:
        owners = [
            s for s in every
            if s.page == word.page and word.text in s.old_text.split()
            and _in_shape(word, s.before, s.h)  # type: ignore[arg-type]
        ]  # fmt: skip
        if any(s.edited or id(s) in gone for s in owners):
            continue  # checked as a changed line below, or taken out
        found = next(
            (
                other for shift in ({s.shift for s in owners} or {0.0}) for other in left
                if other.page == word.page and other.text == word.text
                and other.font == word.font and abs(other.size - word.size) <= 0.05
                and abs(other.x0 - word.x0) <= X_TOLERANCE
                and abs(other.top - word.top - shift) <= X_TOLERANCE
            ),
            None,
        )  # fmt: skip
        if found is None:
            problems.append(f"a line that should stay the same changed (page {word.page + 1})")
        else:
            left.remove(found)
    changed: list[Shape] = [s for s in shapes.items if s.edited and s.text]
    for shape in changed:
        rect = (shape.x, shape.y, shape.w, shape.h)
        inside = [w for w in left if w.page == shape.page and _in_shape(w, rect, -w.size / 2)]
        if _squeeze(shape.text) not in _squeeze("".join(w.text for w in inside)):
            problems.append(f"a changed line does not fit its place (page {shape.page + 1})")
        left = [w for w in left if not any(w is i for i in inside)]
    if left:
        problems.append(f"something unexpected is on page {left[0].page + 1}")
    return list(dict.fromkeys(problems))


async def shape_check(
    base_pdf: Path, edited_pdf: Path, shapes: Shapes, work_dir: Path
) -> LayoutReport:
    if page_count(base_pdf) != page_count(edited_pdf):
        return LayoutReport(["the number of pages changed"])
    base_words = await asyncio.to_thread(pdf_words, base_pdf)
    edited_words = await asyncio.to_thread(pdf_words, edited_pdf)
    report = LayoutReport(await asyncio.to_thread(check_shapes, base_words, edited_words, shapes))
    touched = [s for s in [*shapes.items, *shapes.removed] if s.edited or s.shift or s not in
               shapes.items]  # fmt: skip
    first = min(((s.page, min(s.y, s.before[1] if s.before else s.y)) for s in touched),
                default=None)  # fmt: skip
    base_pages = await page_images(base_pdf, work_dir / "base")
    edited_pages = await page_images(edited_pdf, work_dir / "edited")
    report.problems += await asyncio.to_thread(
        check_pixels, base_pages, edited_pages, page_size(base_pdf), (), first,
        footer=not shapes.changed,
    )  # fmt: skip
    return report
