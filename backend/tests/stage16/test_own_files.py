"""Hard rule 4: no command writes over the user's own files (not an acceptance test ID)."""

from __future__ import annotations

import os

import pytest
from typer.testing import CliRunner

from core.cli import app
from core.docx_package import DocxPackage


@pytest.mark.parametrize("target", ["same", "other spelling", "hard link", "pdf"])
def test_tailor_never_overwrites_an_input(cv_fixtures, tmp_path, target) -> None:
    cv, jd = tmp_path / "cv.docx", tmp_path / "jd.pdf"
    cv.write_bytes(cv_fixtures.path("cv_single_column").read_bytes())
    jd.write_text("Python developer", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    out = {
        "same": cv,
        "other spelling": tmp_path / "sub" / ".." / "cv.docx",
        "hard link": tmp_path / "copy.docx",
        "pdf": tmp_path / "jd.docx",
    }[target]
    if target == "hard link":
        os.link(cv, out)
    before = cv.read_bytes(), jd.read_bytes()
    extra = ["--pdf"] if target == "pdf" else []
    got = CliRunner().invoke(app, ["tailor", str(cv), str(jd), "--out", str(out), *extra])
    assert got.exit_code == 1 and "overwrite one of your own files" in got.output
    assert (cv.read_bytes(), jd.read_bytes()) == before


def test_package_never_saves_over_the_upload(cv_fixtures, tmp_path) -> None:
    cv, link = tmp_path / "cv.docx", tmp_path / "link.docx"
    cv.write_bytes(cv_fixtures.path("cv_single_column").read_bytes())
    os.link(cv, link)
    pkg = DocxPackage.open(cv, tmp_path / "work")
    with pytest.raises(ValueError, match="overwrite"):
        pkg.save(link)
