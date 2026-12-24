"""S15-T01 to T03: finding LibreOffice and other programs on Linux and on a Mac."""

from __future__ import annotations

from pathlib import Path

import pytest

from core import programs
from core.render import RenderError, soffice_path
from tests.conftest import not_on_windows

pytestmark = not_on_windows  # shell scripts stand in for the programs

LAUNCHD_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


def _program(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


class Mac:
    """A simulated Mac whose program folders are all empty temporary folders."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.on_path = tmp_path / "bin"
        self.homebrew = tmp_path / "homebrew"
        self.apps = [tmp_path / where / "LibreOffice.app" for where in ("Applications", "home")]
        monkeypatch.setenv("PATH", str(self.on_path))
        monkeypatch.setattr(programs, "is_mac", lambda: True)
        monkeypatch.setattr(programs, "MAC_BIN_DIRS", (self.homebrew,))
        monkeypatch.setattr(programs, "MAC_LIBREOFFICE_APPS", tuple(self.apps))

    def install_app(self, index: int) -> Path:
        return _program(self.apps[index] / "Contents/MacOS/soffice")


@pytest.fixture
def mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mac:
    return Mac(tmp_path, monkeypatch)


def test_s15_t01_libreoffice_search_order(mac: Mac) -> None:
    """S15-T01: PATH, then /Applications, then ~/Applications; the existing message if none."""
    with pytest.raises(RenderError, match="LibreOffice is not installed, so I can't make a PDF."):
        soffice_path()
    own = mac.install_app(1)
    assert soffice_path() == str(own)
    shared = mac.install_app(0)
    assert soffice_path() == str(shared)
    first = _program(mac.on_path / "soffice")
    assert soffice_path() == str(first)


def test_s15_t01_mac_folders() -> None:
    """S15-T01: the real folders searched on a Mac."""
    assert [str(app) for app in programs.MAC_LIBREOFFICE_APPS] == [
        "/Applications/LibreOffice.app",
        "~/Applications/LibreOffice.app",
    ]


def test_s15_t01_linux_ignores_mac_folders(mac: Mac, monkeypatch) -> None:
    """S15-T01: on Linux only PATH counts, as before."""
    mac.install_app(0)
    _program(mac.homebrew / "soffice")
    monkeypatch.setattr(programs, "is_mac", lambda: False)
    assert programs.libreoffice() is None
    other_name = _program(mac.on_path / "libreoffice")
    assert programs.libreoffice() == str(other_name)


def test_s15_t02_every_user_shares_the_lookup(mac: Mac, monkeypatch) -> None:
    """S15-T02: with LibreOffice only in /Applications, the status check, the PDF step and the
    test set-up all find it; with none, none does."""
    import api.app as app
    from core.config import Settings
    from tests.conftest import _lo_missing

    monkeypatch.setattr(app, "ollama_status", lambda settings: (True, set()))
    assert app.health_report(Settings())["libreoffice"] is False
    assert _lo_missing()
    found = mac.install_app(0)
    assert app.health_report(Settings())["libreoffice"] is True
    assert soffice_path() == str(found)
    assert _lo_missing() is None


def test_s15_t03_homebrew_programs_with_the_launchd_path(mac: Mac, monkeypatch) -> None:
    """S15-T03: launchd gives a short PATH; programs in Homebrew's folder are still found."""
    monkeypatch.setenv("PATH", LAUNCHD_PATH)
    tool = _program(mac.homebrew / "groundcv-test-tool")
    assert programs.find("groundcv-test-tool") == str(tool)
    assert programs.find("groundcv-no-such-tool") is None


def test_s15_t03_homebrew_folder() -> None:
    """S15-T03: the real Homebrew folder on Apple silicon."""
    assert Path("/opt/homebrew/bin") in programs.MAC_BIN_DIRS
