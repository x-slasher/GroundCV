"""S4-T14, T15, T16 (needs_lo): real LibreOffice rendering, page budget and layout checks."""

from __future__ import annotations

import asyncio
import stat
import sys
from pathlib import Path

import pytest
from lxml import etree

from core.build import build_cv
from core.config import Settings
from core.docx_package import MAIN_PART, DocxPackage
from core.ingest.ooxml import qn
from core.ingest.region_map import build_region_map
from core.render import RenderError, layout_check, page_count, to_pdf
from tests.stage4.helpers import TODAY, build_llm, job_for

pytestmark = pytest.mark.needs_lo

EDITABLE = [
    "cv_single_column",
    "cv_layout_table",
    "cv_data_tables",
    "cv_textbox_sidebar",
    "cv_word_template_sdt",
    "cv_tracked_changes",
    "cv_comments",
    "cv_merged_cells",
    "cv_hidden_text",
    "cv_long",
    "cv_reference",
]


@pytest.mark.parametrize("name", EDITABLE)
async def test_s4_t14_t15_tailor_within_budget_and_layout(cv_fixtures, tmp_path, name) -> None:
    """S4-T14: page count not higher than the cleaned baseline, PDF produced. S4-T15: the
    layout check passes after a real tailoring with inserts and reorders."""
    job = await job_for(cv_fixtures, tmp_path, name)
    got = await build_cv(
        job, build_llm(), Settings(), tmp_path / "w", tmp_path / "out", today=TODAY
    )
    assert got.status == "ok", got.notes
    assert got.pdf is not None and got.pdf.is_file() and got.docx.is_file()
    assert got.pages <= got.base_pages
    assert page_count(got.pdf) == got.pages
    if job.approved:
        assert any(op.op == "insert" for op in got.applied)


async def _break(cv_fixtures, tmp_path, name, mutate) -> tuple[Path, Path, list[str]]:
    from core.ingest.pipeline import ingest

    result = ingest(cv_fixtures.path(name), tmp_path / "in")
    pkg = DocxPackage.open(result.baseline, tmp_path / "edit")
    rmap = build_region_map(pkg)
    mutate(pkg, rmap)
    pkg.mark_modified(MAIN_PART)
    broken = pkg.save(tmp_path / "broken.docx")
    texts = [r.text for r in rmap.regions if r.text.strip()]
    return result.baseline, broken, texts


async def test_s4_t15_layout_check_catches_broken_edits(cv_fixtures, tmp_path) -> None:
    """S4-T15: a changed font in an unedited paragraph and a moved page-anchored text box are
    caught."""
    settings = Settings()

    def change_font(pkg, rmap):
        p = rmap.resolve(
            next(r.address for r in rmap.regions if r.text.startswith("Cut the nightly"))
        )
        for run in p.iter(qn("w:r")):
            rpr = run.find(qn("w:rPr"))
            if rpr is None:
                rpr = etree.SubElement(run, qn("w:rPr"))
                run.insert(0, rpr)
            fonts = etree.SubElement(rpr, qn("w:rFonts"))
            fonts.set(qn("w:ascii"), "Courier New")
            fonts.set(qn("w:hAnsi"), "Courier New")
            etree.SubElement(rpr, qn("w:sz")).set(qn("w:val"), "30")

    base, broken, texts = await _break(cv_fixtures, tmp_path / "a", "cv_single_column", change_font)
    base_pdf = await to_pdf(base, tmp_path / "a" / "pdf_base", settings)
    broken_pdf = await to_pdf(broken, tmp_path / "a" / "pdf_broken", settings)
    report = await layout_check(
        base_pdf, broken_pdf, unedited=texts, edited_texts=[], work_dir=tmp_path / "a" / "l"
    )
    assert not report.ok and any("font" in p for p in report.problems)

    def move_box(pkg, rmap):
        for offset in pkg.xml(MAIN_PART).getroot().iter(qn("wp:posOffset")):
            offset.text = str(int(offset.text) + 914400)  # one inch
            break

    base, broken, texts = await _break(cv_fixtures, tmp_path / "b", "cv_textbox_sidebar", move_box)
    base_pdf = await to_pdf(base, tmp_path / "b" / "pdf_base", settings)
    broken_pdf = await to_pdf(broken, tmp_path / "b" / "pdf_broken", settings)
    from core.build import _anchored_boxes

    boxes = _anchored_boxes(build_region_map(DocxPackage.open(base, tmp_path / "b" / "r")))
    assert boxes
    report = await layout_check(
        base_pdf,
        broken_pdf,
        unedited=[],
        edited_texts=[],
        boxes=boxes,
        work_dir=tmp_path / "b" / "l",
    )
    assert not report.ok and any("text box" in p for p in report.problems)

    same = await layout_check(
        base_pdf,
        base_pdf,
        unedited=texts,
        edited_texts=[],
        boxes=boxes,
        work_dir=tmp_path / "b" / "same",
    )
    assert same.ok


async def test_s4_t16_timeout_and_parallel(cv_fixtures, tmp_path, monkeypatch) -> None:
    """S4-T16: a hung conversion is killed and reported; two conversions run in parallel with
    separate profiles."""
    a, b = cv_fixtures.path("cv_single_column"), cv_fixtures.path("cv_layout_table")
    pdfs = await asyncio.gather(to_pdf(a, tmp_path / "pa"), to_pdf(b, tmp_path / "pb"))
    assert all(p.is_file() and page_count(p) >= 1 for p in pdfs)

    if sys.platform == "win32":
        hang = tmp_path / "soffice.bat"
        hang.write_text("@ping -n 30 127.0.0.1 >nul\n")
    else:
        hang = tmp_path / "soffice"
        hang.write_text("#!/bin/sh\nsleep 30\n")
        hang.chmod(hang.stat().st_mode | stat.S_IEXEC)
    import core.render as render

    monkeypatch.setattr(render, "soffice_path", lambda: str(hang))
    started = asyncio.get_running_loop().time()
    with pytest.raises(RenderError, match="longer than 1 seconds"):
        await to_pdf(a, tmp_path / "pc", Settings(soffice_timeout_s=1))
    assert asyncio.get_running_loop().time() - started < 10
    assert hang.exists()  # noqa: ASYNC240


def test_tailor_cli_end_to_end(cv_fixtures, tmp_path, monkeypatch) -> None:
    """`groundcv tailor` with scripted answers writes a valid DOCX and PDF (FakeLLM)."""
    import yaml
    from typer.testing import CliRunner

    from core.cli import app
    from core.writer.validate import validate_docx
    from tests.stage2.test_results_cli import JD

    reqs = [
        {"text": t, "type": "must", "category": "skill"} for t in ("Python", "Kafka", "PostgreSQL")
    ]
    script = {
        "responses": {
            "jd_check": [{"multiple": False, "titles": ["Backend Engineer"]}],
            "extract_jd": [{"requirements": reqs}],
            "draft_addition": [{"text": "Processed order events on Kafka, about 50k a day."}],
        },
        "defaults": {
            "extract_cv": {"facts": []},
            "match_judge": {"results": []},
            "score_reason": {"reason": "Strong backend match."},
            "verify_line": {"supported": True},
            "rewrite_summary": {
                "text": "Backend engineer with seven years of Python work on "
                "logistics and billing systems.",
                "fact_ids": [],
            },
        },
    }
    (tmp_path / "script.yaml").write_text(yaml.safe_dump(script))
    answers = [
        {
            "requirement": "Kafka",
            "status": "yes",
            "kind": "work",
            "where": "Northwind Logistics",
            "what": "order events",
            "scale": "about 50k a day",
            "level": "production",
        }
    ]
    (tmp_path / "answers.yaml").write_text(yaml.safe_dump(answers))
    (tmp_path / "jd.txt").write_text(JD)
    monkeypatch.setenv("GROUNDCV_TESTING", "1")
    monkeypatch.setenv("GROUNDCV_LLM", f"fake:{tmp_path / 'script.yaml'}")
    out = tmp_path / "result" / "tailored.docx"
    result = CliRunner().invoke(
        app,
        [
            "tailor",
            str(cv_fixtures.path("cv_single_column")),
            str(tmp_path / "jd.txt"),
            "--answers",
            str(tmp_path / "answers.yaml"),
            "--out",
            str(out),
            "--pdf",
        ],
    )
    assert result.exit_code == 0, result.output
    validate_docx(out)
    assert out.with_suffix(".pdf").is_file()
    from core.ingest.region_map import build_region_map

    text = " ".join(r.text for r in build_region_map(DocxPackage.open(out, tmp_path / "c")).regions)
    assert "Processed order events on Kafka, about 50k a day." in text
