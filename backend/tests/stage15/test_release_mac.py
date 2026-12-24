"""S15-T19 and the Mac CI job (Build 1, 9)."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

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


def test_mac_ci_job() -> None:
    """The Mac job runs on Apple silicon with every kind of test, and the Linux jobs stay."""
    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())
    jobs = workflow["jobs"]
    assert {"python", "web", "python-mac"} <= set(jobs)
    assert jobs["python-mac"]["runs-on"].startswith("macos-")
    text = "\n".join(s.get("run", "") for s in jobs["python-mac"]["steps"])
    for part in ("ruff check", "not needs_lo and not needs_models", "needs_lo and not live",
                 "needs_models and not live", "ci_evals.py", "cask libreoffice"):  # fmt: skip
        assert part in text, part


def test_app_starts_without_the_network() -> None:
    """Hard rule 5: the services and the launcher never let uv look for packages at start."""
    script = (REPO / "install.sh").read_text(encoding="utf-8")
    starts = [line for line in script.splitlines() if "groundcv serve" in line and "run" in line]
    assert len(starts) == 2 and all(" run --no-sync " in line for line in starts)
    assert "<string>--no-sync</string>" in script
