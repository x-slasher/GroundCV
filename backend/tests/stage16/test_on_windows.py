"""S16-T17, T18 (needs_windows): a whole job and the privacy of the files on real Windows."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pytest

from core import fonts, programs
from core.build import build_cv
from core.config import Settings
from core.docx_package import MAIN_PART
from tests.stage4.helpers import TODAY, build_llm, job_for

pytestmark = pytest.mark.needs_windows


@pytest.mark.needs_lo
@pytest.mark.parametrize("name", ["cv_single_column", "cv_textbox_sidebar", "cv_reference"])
async def test_s16_t17_whole_build(cv_fixtures, tmp_path, name) -> None:
    """S16-T17: parts that were not edited are byte-identical, and the PDF passes the layout
    check."""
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


def _accounts(path: Path) -> list[str]:
    script = f"(Get-Acl -LiteralPath '{path}').Access | ForEach-Object {{ $_.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value }}"  # noqa: E501
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=True
    )
    return sorted(set(out.stdout.split()))


def test_s16_t18_files_are_private(tmp_path) -> None:
    """S16-T18: only the user and the system account can open the folder, the databases and a file
    made later inside it."""
    from core.store.history import ChatHistory
    from core.store.private import _windows_user
    from core.store.profile import Profile

    home = tmp_path / "home"
    home.mkdir()  # a folder that everyone could open before
    subprocess.run(["icacls", str(home), "/grant", "*S-1-1-0:(OI)(CI)F"], check=True)
    settings = Settings(home=home)
    Profile(settings).close()
    ChatHistory(settings).close()
    later = home / "sessions" / "default"
    later.mkdir(parents=True)
    (later / "state.json").write_text("{}")
    wanted = sorted([_windows_user().removeprefix("*"), "S-1-5-18"])
    for path in (home, home / "profile.db", home / "history.db", later / "state.json"):
        assert _accounts(path) == wanted, path.name


@pytest.mark.needs_lo
def test_s16_t03_fonts_of_real_windows() -> None:
    """S16-T03 on real Windows: its own fonts and those inside LibreOffice are found."""
    assert programs.windows_libreoffice_folders()
    fonts._families.cache_clear()
    for name in ("Arial", "Times New Roman", "Courier New", "Carlito", "Caladea"):
        assert fonts.installed_match(name) == name
