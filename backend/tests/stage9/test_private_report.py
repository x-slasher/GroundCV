"""scripts/private_report.py on synthetic fixtures: the report holds counts and fixed labels
only (hard rule 7), one run covers a folder, and a stopped run resumes. Never run on private/
by tests; the owner runs it there."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from core.ingest.pipeline import ingest
from tests.conftest import FakeLLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import private_report  # noqa: E402

NAMES = ["cv_reference", "cv_layout_table", "cv_textbox_sidebar", "cv_word_template_sdt"]
LABELS = {"field": "software", "seniority": "senior", "skills_format": "comma_line",
          "role_line_format": "title_company_dates_one_line", "language": "english",
          "heading_kinds": []}  # fmt: skip


def _folder(cv_fixtures, tmp_path: Path) -> Path:
    folder = tmp_path / "cvs"
    (folder / "more").mkdir(parents=True)
    for i, name in enumerate(NAMES):
        target = folder / ("more" if i % 2 else "") / f"Jane Example {i}.docx"
        shutil.copy(cv_fixtures.path(name), target)
    shutil.copy(cv_fixtures.path("bad_traversal"), folder / "broken.docx")
    (folder / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    (folder / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0")
    (folder / "training").mkdir()
    shutil.copy(cv_fixtures.path("cv_long"), folder / "training" / "skip me.docx")
    return folder


def _cv_texts(cv_fixtures, tmp_path: Path) -> list[str]:
    texts = []
    for name in NAMES:
        result = ingest(cv_fixtures.path(name), tmp_path / f"t_{name}")
        texts += [r.text for r in result.region_map.non_empty() if len(r.text.split()) >= 3]
    return texts


def test_report_has_numbers_and_labels_only(cv_fixtures, tmp_path, capsys) -> None:
    folder, out = _folder(cv_fixtures, tmp_path), tmp_path / "out"
    assert private_report.main(["--dir", str(folder), "--out", str(out), "--no-render"]) == 0
    report_text = (out / private_report.REPORT_NAME).read_text()
    report = json.loads(report_text)
    assert report["summary"]["cvs"] == 6 and report["summary"]["refused"] == 1
    assert report["summary"]["errors"] == 1 and report["summary"]["pdf"] == 0
    assert report["summary"]["test_edit_fully_applied"] == 4
    assert report["other_formats_skipped"] == {".doc": 1}
    assert sorted(report["cvs"]) == [f"cv{i:02d}" for i in range(1, 7)]
    good = [c for c in report["cvs"].values() if "reading" in c]
    assert len(good) == 4
    for entry in good:
        assert set(entry) >= {"xml", "reading", "test_edit"}
        assert entry["test_edit"]["output_valid"] is True
        assert entry["test_edit"]["other_parts_identical"] is True
        assert entry["test_edit"]["unedited_paragraphs_changed"] == 0  # incl. the text box CV
        assert sorted(entry["test_edit"]["ops_applied"]) == sorted(entry["test_edit"]["ops_tried"])
    # No CV text and no file names in the shared report or in the printed progress.
    printed = capsys.readouterr().out
    for text in _cv_texts(cv_fixtures, tmp_path):
        assert text not in report_text and text not in printed
    assert "Jane" not in report_text and "Jane" not in printed
    ids = json.loads((out / private_report.IDS_NAME).read_text())
    assert any("Jane Example" in v for v in ids.values())
    assert not any("training" in v for v in ids.values())


def test_patterns_use_fixed_labels_and_resume(cv_fixtures, tmp_path, capsys) -> None:
    folder, out = tmp_path / "cvs", tmp_path / "out"
    folder.mkdir()
    shutil.copy(cv_fixtures.path("cv_reference"), folder / "a.docx")
    private_report.main(["--dir", str(folder), "--out", str(out), "--no-render"])
    llm = FakeLLM()
    llm.respond("extract_cv", lambda _m: {"facts": []})
    llm.respond("cv_patterns", lambda _m: LABELS)
    args = ["--dir", str(folder), "--out", str(out), "--no-render", "--patterns"]
    assert private_report.main(args, llm=llm) == 0
    report = json.loads((out / private_report.REPORT_NAME).read_text())
    entry = report["cvs"]["cv01"]
    assert "reading" in entry and entry["patterns"]["labels"]["field"] == "software"
    assert set(entry["patterns"]["date_formats"]) <= set(private_report.DATE_PATTERNS)
    call = llm.calls_for("cv_patterns")[0]
    assert "<cv_text>" in call.messages[1]["content"]  # CV text goes to the local model only
    # A second run finds everything done and makes no new model call.
    before = len(llm.calls)
    private_report.main(args, llm=llm)
    assert len(llm.calls) == before
    assert "already done" in capsys.readouterr().out


@pytest.mark.needs_lo
def test_pdf_part_numbers_only(cv_fixtures, tmp_path, capsys) -> None:
    """PDFs: text layer, columns, headings and sections, bullet stats; a page with no text
    is reported as having no text layer; patterns use the same fixed labels; no CV text."""
    import asyncio

    from pypdf import PdfWriter

    from core.render import to_pdf

    folder, out = tmp_path / "cvs", tmp_path / "out"
    folder.mkdir()
    pdf = asyncio.run(to_pdf(cv_fixtures.path("cv_reference"), tmp_path / "pdf"))
    shutil.copy(pdf, folder / "Jane Example.pdf")
    blank = PdfWriter()
    blank.add_blank_page(width=595, height=842)
    with (folder / "scan.pdf").open("wb") as handle:
        blank.write(handle)
    llm = FakeLLM()
    llm.respond("cv_patterns", lambda _m: LABELS)
    args = ["--dir", str(folder), "--out", str(out), "--no-render", "--patterns"]
    assert private_report.main(args, llm=llm) == 0
    report_text = (out / private_report.REPORT_NAME).read_text()
    report = json.loads(report_text)
    assert report["summary"]["pdf"] == 2 and report["summary"]["pdf_without_text_layer"] == 1
    entries = sorted(report["cvs"].values(), key=lambda e: e["pdf"]["chars"])
    scan, real = entries
    assert scan["pdf"]["text_layer"] is False and "patterns" not in scan
    assert real["pdf"]["text_layer"] is True and real["pdf"]["likely_columns"] == 1
    assert "experience" in real["pdf"]["sections_in_order"]
    assert real["pdf"]["bullet_lines"] > 0
    assert real["patterns"]["labels"]["field"] == "software"
    printed = capsys.readouterr().out
    for text in _cv_texts(cv_fixtures, tmp_path):
        assert text not in report_text and text not in printed
    assert "Jane" not in report_text
