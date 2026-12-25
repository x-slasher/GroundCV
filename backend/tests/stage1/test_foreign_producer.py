"""Robustness (not an acceptance test ID): DOCX files written by another producer.

LibreOffice re-saves every fixture as DOCX, which gives different XML (its own styles,
text-box markup, headers). Ingest must find the same text, resolve every address, keep
hidden text hidden, and round-trip byte-identically.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from core.docx_package import DocxPackage
from core.ingest.pipeline import ingest
from core.render import soffice_path

pytestmark = pytest.mark.needs_lo


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _entries(path: Path) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(path) as z:
        return [(i.filename, z.read(i.filename)) for i in z.infolist()]


def test_libreoffice_written_docx_ingests_the_same(cv_fixtures, tmp_path) -> None:
    """Hard rule 3 and PLAN 6.2 on files from a second producer (LibreOffice)."""
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    for name in cv_fixtures.good():
        shutil.copy(cv_fixtures.path(name), src / f"{name}.docx")
    subprocess.run(
        [soffice_path(), f"-env:UserInstallation={(tmp_path / 'p').as_uri()}",
         "--headless", "--norestore", "--convert-to", "docx:MS Word 2007 XML",
         "--outdir", str(out), *sorted(map(str, src.glob("*.docx")))],
        check=True, capture_output=True, timeout=300,
    )  # fmt: skip
    hidden = cv_fixtures.expected["cv_hidden_text.docx"]["hidden_texts"]
    for name in cv_fixtures.good():
        original = ingest(src / f"{name}.docx", tmp_path / "a" / name)
        foreign = ingest(out / f"{name}.docx", tmp_path / "b" / name)
        want = {_norm(r.text) for r in original.region_map.non_empty()}
        got = {_norm(r.text) for r in foreign.region_map.non_empty()}
        assert want <= got, (name, sorted(want - got)[:3])
        assert foreign.region_map.sections() == original.region_map.sections(), name
        assert foreign.editable_ratio == pytest.approx(original.editable_ratio), name
        for region in foreign.region_map.regions:
            assert foreign.region_map.text_at(region.address) == region.text, (name, region.address)
        all_text = " ".join(got)
        assert not any(h in all_text for h in hidden), name
        rt = DocxPackage.open(out / f"{name}.docx", tmp_path / "rt" / name).save(
            tmp_path / "rt" / f"{name}.docx"
        )
        assert _entries(rt) == _entries(out / f"{name}.docx"), name
