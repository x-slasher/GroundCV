"""Whole-system audit after Stage 10: fixes found by the requirements check (AUDIT10-n)."""

from __future__ import annotations

import threading

import pytest

from core import build
from core.build import build_cv
from core.config import Settings
from tests.stage4.helpers import build_llm, job_for


class _Stop(Exception):
    pass


async def test_audit10_1_font_check_runs_off_the_event_loop(
    cv_fixtures, tmp_path, monkeypatch
) -> None:
    """AUDIT10-1 (R43): the font check (blocking fc-match calls) runs in a worker thread, not
    on the event loop thread, so a build never blocks the loop."""
    job = await job_for(cv_fixtures, tmp_path, "cv_single_column")
    seen: dict[str, bool] = {}

    def font_note(baseline, work_dir) -> str:
        seen["on_loop_thread"] = threading.current_thread() is threading.main_thread()
        raise _Stop

    monkeypatch.setattr(build, "_font_note", font_note)
    with pytest.raises(_Stop):
        await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "out")
    assert seen == {"on_loop_thread": False}


def test_audit10_2_insert_never_copies_a_section_break() -> None:
    """AUDIT10-2 (hard rule 3, PLAN 6.4): an insert clones its sibling's paragraph properties
    (bullet numbering) but never its section break (w:sectPr). In Word files the break often
    sits on the last line of text before it; a copied break would start an extra section
    after the new line (a new page by default). The anchor keeps its own break untouched."""
    from lxml import etree

    from core.ingest.ooxml import qn
    from core.writer.apply_edits import clone_for_insert

    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    anchor = etree.fromstring(
        f'<w:p xmlns:w="{w}"><w:pPr><w:pStyle w:val="ListBullet"/>'
        '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
        '<w:sectPr><w:type w:val="continuous"/><w:cols w:num="2"/></w:sectPr></w:pPr>'
        "<w:r><w:t>Excel</w:t></w:r></w:p>"
    )
    before = etree.tostring(anchor)
    new = clone_for_insert(anchor, "Power BI")
    ppr = new.find(qn("w:pPr"))
    assert ppr.find(qn("w:numPr")) is not None and ppr.find(qn("w:pStyle")) is not None
    assert new.find(f".//{qn('w:sectPr')}") is None
    assert "".join(new.itertext()) == "Power BI"
    assert etree.tostring(anchor) == before
