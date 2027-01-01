"""Stage 19: reading a PDF CV into a Word copy (S19-T01 to S19-T08)."""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Callable
from pathlib import Path

import docx
import pytest

from core.aio import in_thread
from core.config import Settings
from core.ingest import pdf as pdf_module
from core.ingest.pdf import PdfCopy, pdf_to_docx
from core.ingest.safe_unzip import UnsafeDocument
from tests.stage19 import pdfs
from tests.stage19.reading import Line, convert

SECTIONS = {
    "summary": "summary",
    "profile": "summary",
    "experience": "experience",
    "employment": "experience",
    "work experience": "experience",
    "education": "education",
    "skills": "skills",
    "projects": "projects",
    "certifications": "certifications",
    "contact": "contact",
}

Read = tuple[pdfs.Cv, PdfCopy, list[Line]]


@pytest.fixture(scope="module")
def reader(tmp_path_factory: pytest.TempPathFactory) -> Callable[[Callable], Read]:
    """Makes a PDF and its Word copy once, and reads the copy back."""
    done: dict[str, Read] = {}

    def read(make: Callable[[Path], pdfs.Cv]) -> Read:
        name = make.__name__
        if name not in done:
            folder = tmp_path_factory.mktemp(name)
            cv = make(folder / f"{name}.pdf")
            done[name] = (cv, *convert(cv.path, folder))
        return done[name]

    return read


def check_kinds(paras: list[pdfs.Para], lines: list[Line]) -> None:
    """Headings, bullets and nothing else are marked as such."""
    by_text = {line.text: line for line in lines}
    for kind, text in paras:
        line = by_text[text]
        if kind != "title":
            assert line.is_heading == (kind == "heading"), text
        assert line.is_bullet == (kind == "bullet"), text


def check_sections(paras: list[pdfs.Para], lines: list[Line]) -> None:
    """Every text below a heading that the app knows lies in that section."""
    by_text = {line.text: line for line in lines}
    section = None
    for kind, text in paras:
        if kind == "heading":
            section = SECTIONS.get(text.lower())
        elif section:
            assert by_text[text].section == section, text


ONE_COLUMN = [
    pdfs.one_column,
    pdfs.one_column_serif,
    pdfs.centred,
    pdfs.drawn_bullets,
    pdfs.hyphens,
    pdfs.links,
    pdfs.encrypted_open,
]
COLUMNS = [pdfs.sidebar_left, pdfs.sidebar_right, pdfs.sidebar_two_pages, pdfs.two_columns]


@pytest.mark.parametrize("make", ONE_COLUMN, ids=lambda m: m.__name__)
def test_s19_t01_one_column(reader, make) -> None:
    """S19-T01: the same paragraphs in the same order, wrapped lines joined, the dates on the
    line of their role, headings and bullets marked."""
    cv, copy, lines = reader(make)
    assert [line.text for line in lines] == cv.texts
    check_kinds(cv.paras, lines)
    check_sections(cv.paras, lines)
    assert copy.pages == 1
    assert copy.hidden_chars == 0


def test_s19_t01_bullets_are_word_lists(reader) -> None:
    """S19-T01: a bullet is a real list paragraph, its sign is not part of the text."""
    cv, copy, _ = reader(pdfs.one_column)
    bullets = {text for kind, text in cv.paras if kind == "bullet"}
    found = {p.text.strip() for p in docx.Document(str(copy.docx)).paragraphs}
    assert bullets <= found


@pytest.mark.parametrize("make", COLUMNS, ids=lambda m: m.__name__)
def test_s19_t02_columns(reader, make) -> None:
    """S19-T02: no line mixes two columns, each column keeps its order (also over the page
    break), the name comes first and each text lies in its own section."""
    cv, copy, lines = reader(make)
    texts = [line.text for line in lines]
    assert sorted(texts) == sorted(cv.texts)
    assert texts[0] == cv.texts[0]
    for column in cv.columns:
        own = {text for _, text in column}
        assert [text for text in texts if text in own] == [text for _, text in column]
        check_sections(column, lines)
    check_kinds(cv.paras, lines)
    assert copy.pages == cv.pages
    assert copy.hidden_chars == 0


def test_s19_t03_ruled_table(reader) -> None:
    """S19-T03: a table with lines becomes a Word table with the same cells."""
    cv, copy, lines = reader(pdfs.table)
    tables = docx.Document(str(copy.docx)).tables
    assert len(tables) == 1
    cells = [tuple(cell.text.strip() for cell in row.cells) for row in tables[0].rows]
    assert cells == pdfs.TABLE
    assert [line.text for line in lines] == cv.texts
    rows = {"\t".join(row) for row in pdfs.TABLE}
    assert all(line.in_table == (line.text in rows) for line in lines)
    check_sections(cv.paras, lines)


def test_s19_t03_rows_without_lines(reader) -> None:
    """S19-T03: the same rows without lines stay one line each, with the cells apart."""
    cv, _, lines = reader(pdfs.rows)
    assert [line.text for line in lines] == cv.texts
    check_sections(cv.paras, lines)


def test_s19_t04_two_pages(reader) -> None:
    """S19-T04: the bullet cut by the page break is one bullet, and the repeated header, the
    footer and the page numbers are not in the text."""
    cv, copy, lines = reader(pdfs.two_pages)
    texts = [line.text for line in lines]
    assert texts == cv.texts
    for repeated in cv.header + cv.footer:
        assert not any(repeated in text for text in texts), repeated
    check_kinds(cv.paras, lines)
    check_sections(cv.paras, lines)
    assert copy.pages == 2


def test_s19_t05_hidden_text(reader) -> None:
    """S19-T05: text nobody can see is nowhere in the copy and is counted; white text on a dark
    bar stays."""
    cv, copy, lines = reader(pdfs.hidden)
    assert [line.text for line in lines] == cv.texts
    whole = " ".join(line.text for line in lines)
    for word in ("Kubernetes", "Quantum", "Astronaut", "Submarine", "helicopter"):
        assert word not in whole
    letters = sum(len(text.replace(" ", "")) for text in cv.hidden)
    assert letters <= copy.hidden_chars <= sum(len(text) for text in cv.hidden)


def test_s19_t05_white_on_dark_panel(reader) -> None:
    """S19-T05: a dark side panel with white text is not hidden text."""
    cv, copy, lines = reader(pdfs.sidebar_left)
    assert {text for _, text in cv.columns[1]} <= {line.text for line in lines}
    assert copy.hidden_chars == 0


def refused(pdf: Path, settings: Settings | None = None) -> str:
    out = pdf.with_suffix(".docx")
    before = pdf.read_bytes()
    with pytest.raises(UnsafeDocument) as error:
        pdf_to_docx(pdf, out, settings)
    assert not out.exists()
    assert pdf.read_bytes() == before
    reason = error.value.reason
    assert reason and len(reason) < 300
    for internal in ("Traceback", "Error", "Exception", "JSON", "pdfminer", str(pdf.parent)):
        assert internal not in reason
    return reason.lower()


@pytest.mark.parametrize(
    ("make", "words"),
    [
        (pdfs.scan, ("scan", "picture", "image")),
        (pdfs.empty, ("scan", "picture", "image", "no text")),
        (pdfs.password, ("password",)),
        (pdfs.truncated, ("damaged", "could not be read", "cannot be read", "not a valid")),
        (pdfs.damaged, ("damaged", "could not be read", "cannot be read", "not a valid")),
        (pdfs.many_pages, ("pages",)),
        (pdfs.unreadable_cid, ("font", "letters", "characters")),
        (pdfs.unreadable_private, ("font", "letters", "characters")),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_s19_t06_refused(tmp_path: Path, make, words) -> None:
    """S19-T06: each file the app cannot read is refused, and the reason says why."""
    reason = refused(make(tmp_path / "cv.pdf").path)
    assert any(word in reason for word in words), reason


def test_s19_t06_not_a_pdf(tmp_path: Path) -> None:
    """S19-T06: another kind of file with the name of a PDF."""
    for data in (b"Just a text file.\n" * 50, b"", b"PK\x03\x04" + b"\0" * 400):
        path = tmp_path / "cv.pdf"
        path.write_bytes(data)
        assert "pdf" in refused(path)


def test_s19_t06_too_large(tmp_path: Path) -> None:
    """S19-T06: the upload limit holds for a PDF too."""
    path = pdfs.one_column(tmp_path / "cv.pdf").path
    with path.open("ab") as out:
        out.write(b"\n%" + b"x" * (1 << 20))
    assert "1 mb" in refused(path, Settings(max_upload_mb=1))


def _children() -> set[str]:
    tasks = Path("/proc/self/task").glob("*/children")
    return {pid for task in tasks for pid in task.read_text().split()}


@pytest.mark.parametrize(
    ("make", "limits", "within"),
    [
        (pdfs.slow, {"pdf_timeout_s": 5}, 10),
        (pdfs.greedy, {"pdf_timeout_s": 5}, 10),
        # Ends by the memory limit, long before the time is over
        (pdfs.inflating, {"pdf_timeout_s": 60, "pdf_memory_mb": 400}, 15),
    ],
    ids=["time", "time-and-words", "memory"],
)
async def test_s19_t07_limits(tmp_path: Path, make, limits, within) -> None:
    """S19-T07: a small file that would take hours or all memory ends with a reason within the
    limit, other work goes on meanwhile, and no process is left behind."""
    path = make(tmp_path / "cv.pdf").path
    assert path.stat().st_size < 10_000
    linux = sys.platform == "linux"
    before = _children() if linux else set()
    settings = Settings(**limits)

    ticks = 0

    async def ticking() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    other = asyncio.create_task(ticking())
    start = time.monotonic()
    with pytest.raises(UnsafeDocument) as error:
        await in_thread(pdf_to_docx, path, tmp_path / "cv.docx", settings)
    took = time.monotonic() - start
    other.cancel()
    assert error.value.reason
    assert took < within
    assert ticks >= took / 0.05 / 4  # the loop was not blocked
    assert not (tmp_path / "cv.docx").exists()
    if linux:
        assert _children() <= before


def _lose(runs: list) -> None:
    runs[0].text = " ".join(runs[0].text.split(" ")[1:])


def _add(runs: list) -> None:
    runs[0].text = "Certified " + runs[0].text


def _change(runs: list) -> None:
    runs[0].text = runs[0].text.replace("Designed", "Directed")


def _twice(runs: list) -> None:
    runs[0].text = "Designed " + runs[0].text


@pytest.mark.parametrize("spoil", [None, _lose, _add, _change, _twice])
def test_s19_t08_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spoil) -> None:
    """S19-T08: one lost, added, changed or doubled word in the copy refuses the file."""
    path = pdfs.one_column(tmp_path / "cv.pdf").path
    write = pdf_module.write_document
    spoiled = []

    def write_spoiled(*args, **kwargs):
        document = write(*args, **kwargs)
        for paragraph in document.paragraphs:
            if spoil and paragraph.text.startswith("Designed a settlement service"):
                spoil(paragraph.runs)
                spoiled.append(paragraph.text)
        return document

    monkeypatch.setattr(pdf_module, "write_document", write_spoiled)
    if spoil is None:  # the same way round without a change is accepted
        assert pdf_to_docx(path, tmp_path / "cv.docx").docx.exists()
        return
    assert "word" in refused(path)
    assert len(spoiled) == 1
