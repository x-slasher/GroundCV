"""S15-T04 to T07: page images made with PDFium (DECISIONS 52)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from lxml import etree
from PIL import Image

from core import render
from core.build import _anchored_boxes, build_cv
from core.config import Settings
from core.docx_package import MAIN_PART, DocxPackage
from core.ingest.ooxml import qn
from core.ingest.region_map import build_region_map
from core.render import RenderError, layout_check, page_images, to_pdf
from tests.stage4.helpers import TODAY, build_llm, job_for

PAGE_PX = (595, 842)  # A4 at 72 dpi


def _shaded_pdf(path: Path, shades: list[int]) -> Path:
    """A PDF with one flat grey page per shade, so a page can be recognised by its colour."""
    pages = [Image.new("L", PAGE_PX, shade) for shade in shades]
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=72)
    return path


def _shades(paths: list[Path]) -> list[int]:
    return [Image.open(p).convert("L").getpixel((50, 50)) for p in paths]


def _close(got: list[int], wanted: list[int]) -> bool:
    return len(got) == len(wanted) and all(
        abs(g - w) <= 3 for g, w in zip(got, wanted, strict=True)
    )


async def test_s15_t04_one_image_per_page_in_order(tmp_path, monkeypatch) -> None:
    """S15-T04: twelve pages in order, at the asked DPI, with no pdftoppm to be found."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    shades = [20 * n for n in range(12)]
    pdf = _shaded_pdf(tmp_path / "a.pdf", shades)
    pages = await page_images(pdf, tmp_path / "out", dpi=50)
    assert [p.name for p in pages] == [f"page-{n:02d}.png" for n in range(1, 13)]
    assert _close(_shades(pages), shades)
    for dpi, images in ((50, pages), (100, await page_images(pdf, tmp_path / "big", dpi=100))):
        width, height = Image.open(images[0]).size
        assert abs(width - PAGE_PX[0] * dpi / 72) <= 1 and abs(height - PAGE_PX[1] * dpi / 72) <= 1


async def test_s15_t04_only_this_pdfs_pages(tmp_path) -> None:
    """S15-T04: pages left in the folder by a longer PDF are not returned."""
    await page_images(_shaded_pdf(tmp_path / "long.pdf", [0, 50, 100]), tmp_path / "out")
    pages = await page_images(_shaded_pdf(tmp_path / "short.pdf", [200]), tmp_path / "out")
    assert _close(_shades(pages), [200])


async def test_s15_t04_unreadable_pdf(tmp_path) -> None:
    """S15-T04: a file that is not a PDF gives the render step's own error."""
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(RenderError):
        await page_images(bad, tmp_path / "out")
    with pytest.raises(RenderError):
        await page_images(tmp_path / "missing.pdf", tmp_path / "out")


async def _pdftoppm_images(pdf: Path, out_dir: Path, dpi: int = render.DPI) -> list[Path]:
    """The page images as they were made before Stage 15."""

    def run() -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        args = ["pdftoppm", "-png", "-r", str(dpi), str(pdf), str(out_dir / "page")]
        subprocess.run(args, check=True, timeout=60)
        return sorted(out_dir.glob("page*.png"))

    return await asyncio.to_thread(run)


@pytest.mark.needs_lo
@pytest.mark.parametrize(
    "name", ["cv_single_column", "cv_layout_table", "cv_textbox_sidebar", "cv_long"]
)
async def test_s15_t05_same_verdicts(cv_fixtures, tmp_path, monkeypatch, name) -> None:
    """S15-T05: a real tailoring passes the layout check with the limits unchanged and, where
    Poppler is installed, with the same verdict its images gave. The other existing layout
    tests (stage 4) run on the new images as they are."""
    assert (render.PIXEL_TOLERANCE, render.X_TOLERANCE, render.DPI) == (0.002, 1.5, 50)
    seen: list[tuple[tuple, dict, list[str]]] = []

    async def recorded(*args, **kwargs):
        report = await layout_check(*args, **kwargs)
        seen.append((args, kwargs, report.problems))
        return report

    monkeypatch.setattr("core.build.layout_check", recorded)
    job = await job_for(cv_fixtures, tmp_path, name)
    got = await build_cv(
        job, build_llm(), Settings(), tmp_path / "w", tmp_path / "out", today=TODAY
    )
    assert got.status == "ok" and seen and seen[-1][2] == []
    if shutil.which("pdftoppm"):
        monkeypatch.setattr(render, "page_images", _pdftoppm_images)
        for args, kwargs, problems in seen:
            old = await layout_check(*args, **{**kwargs, "work_dir": tmp_path / "old"})
            assert old.problems == problems


async def _compare(cv_fixtures, tmp_path, name, mutate) -> render.LayoutReport:
    """The layout check (page images only) of a fixture against a changed copy of it."""
    base = cv_fixtures.path(name)
    pkg = DocxPackage.open(base, tmp_path / "edit")
    boxes = _anchored_boxes(build_region_map(pkg))
    mutate(pkg)
    changed = pkg.save(tmp_path / "changed.docx")
    pdfs = await asyncio.gather(
        to_pdf(base, tmp_path / "pdf_base"), to_pdf(changed, tmp_path / "pdf_changed")
    )
    return await layout_check(
        *pdfs, unedited=[], edited_texts=[], boxes=boxes, work_dir=tmp_path / "l"
    )


@pytest.mark.needs_lo
async def test_s15_t06_header_shift_is_caught(cv_fixtures, tmp_path) -> None:
    """S15-T06: a header moved by one pixel column (1.44 points at 50 DPI) is caught."""

    def shift(pkg: DocxPackage) -> None:
        part = next(
            p
            for p in pkg.story_parts()
            if "header" in p and "".join(pkg.xml(p).getroot().itertext()).strip()
        )
        paragraph = next(pkg.xml(part).getroot().iter(qn("w:p")))
        ppr = paragraph.find(qn("w:pPr"))
        if ppr is None:
            ppr = etree.Element(qn("w:pPr"))
            paragraph.insert(0, ppr)
        etree.SubElement(ppr, qn("w:ind")).set(qn("w:left"), "29")  # twentieths of a point
        pkg.mark_modified(part)

    report = await _compare(cv_fixtures, tmp_path, "cv_single_column", shift)
    assert any("header" in p for p in report.problems), report.problems


@pytest.mark.needs_lo
async def test_s15_t06_changed_text_box_is_caught(cv_fixtures, tmp_path) -> None:
    """S15-T06: other words in a page-anchored text box are caught."""

    def reword(pkg: DocxPackage) -> None:
        for box in pkg.xml(MAIN_PART).getroot().iter(qn("w:txbxContent")):
            for text in box.iter(qn("w:t")):
                text.text = (text.text or "")[::-1]
        pkg.mark_modified(MAIN_PART)

    report = await _compare(cv_fixtures, tmp_path, "cv_textbox_sidebar", reword)
    assert any("text box" in p for p in report.problems), report.problems


async def test_s15_t07_parallel_and_not_blocking(tmp_path, monkeypatch) -> None:
    """S15-T07: two builds at once get their own correct pages, PDFium is never entered twice at
    the same time, and the event loop keeps running meanwhile."""
    import pypdfium2

    inside = 0
    most = 0
    real = pypdfium2.PdfPage.render

    def slow(self, *args, **kwargs):
        nonlocal inside, most
        inside += 1
        most = max(most, inside)
        time.sleep(0.03)
        try:
            return real(self, *args, **kwargs)
        finally:
            inside -= 1

    monkeypatch.setattr(pypdfium2.PdfPage, "render", slow)
    dark, light = [0, 20, 40, 60, 80], [250, 230, 210, 190, 170]
    a, b = _shaded_pdf(tmp_path / "a.pdf", dark), _shaded_pdf(tmp_path / "b.pdf", light)
    work = asyncio.gather(page_images(a, tmp_path / "a"), page_images(b, tmp_path / "b"))
    ticks = 0
    while not work.done():
        await asyncio.sleep(0.005)
        ticks += 1
    first, second = await work
    assert _close(_shades(first), dark) and _close(_shades(second), light)
    assert most == 1
    assert ticks >= 10  # at least 0.3 s of drawing; a blocked loop would tick once or twice


async def test_s15_t07_layout_check_does_not_block(tmp_path, monkeypatch) -> None:
    """S15-T07: reading and comparing the pages leaves the event loop free as well."""

    def slow(result):
        def run(*args, **kwargs):
            time.sleep(0.1)
            return result

        return run

    monkeypatch.setattr(render, "pdf_words", slow([]))
    monkeypatch.setattr(render, "check_paragraphs", slow([]))
    monkeypatch.setattr(render, "check_pixels", slow(["a problem"]))
    pdf = _shaded_pdf(tmp_path / "a.pdf", [100])
    work = asyncio.ensure_future(
        layout_check(pdf, pdf, unedited=[], edited_texts=[], work_dir=tmp_path / "l")
    )
    longest, last = 0.0, time.monotonic()
    while not work.done():
        await asyncio.sleep(0.005)
        now = time.monotonic()
        longest, last = max(longest, now - last), now
    assert (await work).problems == ["a problem"]
    assert longest < 0.09  # each of the four steps takes 0.1 s


async def test_failed_preview_does_not_fail_the_build(tmp_path) -> None:
    """The CV is finished before its preview picture is drawn (not an acceptance test ID)."""
    from core.tools import _preview

    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    assert await _preview(bad, tmp_path / "p") is None
    good = await _preview(_shaded_pdf(tmp_path / "a.pdf", [100]), tmp_path / "p")
    assert good is not None and Path(good).is_file()
