"""S15-T17, T18 (needs_mac): a whole job and the privacy of the files on a real Mac."""

from __future__ import annotations

import logging
import os
import stat
import zipfile

import pytest

from core.build import build_cv
from core.config import Settings
from core.docx_package import MAIN_PART
from core.logging import RedactionFilter
from core.store.private import private_file
from tests.stage4.helpers import TODAY, build_llm, job_for
from tests.stage6.test_api import _client, _events, _upload

pytestmark = pytest.mark.needs_mac


@pytest.mark.needs_lo
@pytest.mark.parametrize("name", ["cv_single_column", "cv_textbox_sidebar", "cv_reference"])
async def test_s15_t17_whole_build(cv_fixtures, tmp_path, name) -> None:
    """S15-T17: parts that were not edited are byte-identical, and the PDF passes the layout
    check (`build_cv` runs it and reports any other status when it fails)."""
    job = await job_for(cv_fixtures, tmp_path, name)
    got = await build_cv(
        job, build_llm(), Settings(), tmp_path / "w", tmp_path / "out", today=TODAY
    )
    assert got.status == "ok", got.notes
    assert got.pdf is not None and got.pdf.is_file() and got.pages <= got.base_pages
    with zipfile.ZipFile(job.baseline) as before, zipfile.ZipFile(got.docx) as after:
        assert before.namelist() == after.namelist()
        changed = [n for n in before.namelist() if before.read(n) != after.read(n)]
    assert changed == [MAIN_PART]


def test_s15_t18_files_are_private(cv_fixtures, tmp_path) -> None:
    """S15-T18: the profile, the saved chats and the log can be read by the owner only, and the
    log holds no CV or job post text."""
    job = (cv_fixtures.dir / "jd_reference.txt").read_text(encoding="utf-8")
    marker = "zebrafishmarker"
    log = private_file(tmp_path / "server.log")
    handler = logging.FileHandler(log, encoding="utf-8")
    handler.addFilter(RedactionFilter())
    root, level = logging.getLogger(), logging.getLogger().level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    client, state = _client(tmp_path)
    try:
        cv = _upload(client, cv_fixtures.path("cv_reference"))
        sent = _events(
            client.post(
                "/api/sessions/default/messages",
                json={"text": f"{job}\n{marker}", "file_id": cv},
            )
        )
        assert any(d.get("kind") == "results" for _, d in sent)
    finally:
        client.__exit__(None, None, None)
        root.removeHandler(handler)
        root.setLevel(level)
        handler.close()
    home = state.settings.home_dir
    text = log.read_text(encoding="utf-8")
    assert text and marker not in text
    assert not [line for line in job.splitlines() if len(line) > 25 and line in text]
    assert stat.S_IMODE(os.stat(home).st_mode) == 0o700
    databases = sorted(home.glob("*.db"))
    assert len(databases) >= 2
    for path in [log, *databases]:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name


@pytest.mark.needs_lo
def test_s15_t08_libreoffice_brings_its_fonts() -> None:
    """S15-T08 on a real Mac: the substitutes inside LibreOffice.app are found, so a CV in
    Calibri or Cambria gives no false warning."""
    from core import fonts, programs

    assert programs.mac_libreoffice_apps()
    fonts._families.cache_clear()
    for name in ("Carlito", "Caladea", "Liberation Sans"):
        assert fonts.installed_match(name) == name
    assert fonts.installed_match("Calibri") in ("Calibri", "Carlito")
