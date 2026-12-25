"""S1-T20 (needs_lo): a round-tripped file renders like the original in LibreOffice."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from pypdf import PdfReader

from core.docx_package import DocxPackage
from core.render import soffice_path

pytestmark = pytest.mark.needs_lo


def _convert(files: list[Path], out_dir: Path, profile: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            soffice_path(),
            f"-env:UserInstallation={profile.as_uri()}",
            "--headless",
            "--norestore",
            "--convert-to",
            "pdf",
            "--outdir",
            str(out_dir),
            *map(str, files),
        ],
        check=True,
        capture_output=True,
        timeout=300,
    )


def _pdf(path: Path) -> tuple[int, str]:
    reader = PdfReader(str(path))
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    return len(reader.pages), re.sub(r"\s+", " ", text).strip()


def test_s1_t20_round_trip_renders_the_same(cv_fixtures, tmp_path) -> None:
    """S1-T20: round-trip file renders with the same page count and extracted text."""
    originals, round_trips = [], []
    for name in cv_fixtures.good():
        original = tmp_path / "orig" / f"{name}.docx"
        original.parent.mkdir(exist_ok=True)
        shutil.copy(cv_fixtures.path(name), original)
        pkg = DocxPackage.open(original, tmp_path / "work" / name)
        rt = pkg.save(tmp_path / "rt" / f"{name}.docx")
        originals.append(original)
        round_trips.append(rt)
    _convert(originals, tmp_path / "pdf_orig", tmp_path / "profile_a")
    _convert(round_trips, tmp_path / "pdf_rt", tmp_path / "profile_b")
    for name in cv_fixtures.good():
        pages_a, text_a = _pdf(tmp_path / "pdf_orig" / f"{name}.pdf")
        pages_b, text_b = _pdf(tmp_path / "pdf_rt" / f"{name}.pdf")
        assert pages_a == pages_b, name
        assert text_a == text_b, name
        assert pages_a >= 1 and text_a, name
