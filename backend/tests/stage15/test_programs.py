"""S15-T01, T02: finding LibreOffice."""

from __future__ import annotations

from pathlib import Path

import pytest

from core import programs
from core.render import RenderError, soffice_path


def _program(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


def test_s15_t01_libreoffice_search_order(tmp_path, monkeypatch) -> None:
    """S15-T01: `soffice`, then `libreoffice`, both on PATH; a clear message if there is none."""
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    with pytest.raises(RenderError, match="LibreOffice is not installed, so I can't make a PDF."):
        soffice_path()
    other_name = _program(tmp_path / "bin/libreoffice")
    assert programs.libreoffice() == str(other_name)
    first = _program(tmp_path / "bin/soffice")
    assert soffice_path() == str(first)


def test_s15_t02_every_user_shares_the_lookup(tmp_path, monkeypatch) -> None:
    """S15-T02: the status check, the PDF step and the test set-up all find the same program."""
    import api.app as app
    from core.config import Settings
    from tests.conftest import _lo_missing

    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(app, "ollama_status", lambda settings: (True, set()))
    assert app.health_report(Settings())["libreoffice"] is False
    assert _lo_missing()
    found = _program(tmp_path / "bin/soffice")
    assert app.health_report(Settings())["libreoffice"] is True
    assert soffice_path() == str(found)
    assert _lo_missing() is None
