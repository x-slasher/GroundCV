"""S15-T19: the licence of the page image library."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent


def test_s15_t19_licences() -> None:
    """S15-T19: pypdfium2 is a direct dependency, passes the licence check and is in the README."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "pypdfium2" in project["dependencies"]
    got = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_licenses.py")],
        capture_output=True,
        text=True,
    )
    assert got.returncode == 0, got.stdout
    assert "pypdfium2" in (REPO / "README.md").read_text(encoding="utf-8")
