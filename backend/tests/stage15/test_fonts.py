"""S15-T09: installed fonts, asked of fc-match."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import docx

from core import fonts
from core.docx_package import DocxPackage


def _pkg(tmp_path: Path, *names: str) -> DocxPackage:
    """A package that uses exactly `names` (python-docx's template fonts are left out)."""
    d = docx.Document()
    for name in names:
        d.add_paragraph().add_run("Hello").font.name = name
    path = tmp_path / "fonts.docx"
    d.save(path)
    return DocxPackage.open(path, tmp_path / "w")


def _missing(pkg: DocxPackage, *asked: str) -> list[str]:
    return [name for name in fonts.missing_fonts(pkg) if name in asked]


def test_s15_t09_asks_fc_match(tmp_path, monkeypatch) -> None:
    """S15-T09: every font is asked of fc-match, and its answer decides."""
    monkeypatch.setattr(fonts.shutil, "which", lambda name, path=None: f"/usr/bin/{name}")
    answers = {"Calibri": "Carlito", "House Sans": "House Sans,House Sans Text"}
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        family = answers.get(command[-1], "DejaVu Sans")
        return subprocess.CompletedProcess(command, 0, stdout=family, stderr="")

    monkeypatch.setattr(fonts.subprocess, "run", run)
    names = ("Calibri", "House Sans", "Fancy Script Pro")
    pkg = _pkg(tmp_path, *names)
    assert _missing(pkg, *names) == ["Fancy Script Pro"]
    assert {c[-1] for c in commands} == fonts.used_fonts(pkg)
    assert all(c[0].endswith("fc-match") and c[1:3] == ["-f", "%{family}"] for c in commands)


def test_s15_t09_without_fc_match(monkeypatch) -> None:
    """S15-T09: with fc-match missing the answer is empty."""
    monkeypatch.setattr(fonts.shutil, "which", lambda name, path=None: None)
    assert fonts.fc_match("Calibri") == ""


def test_s15_t09_same_answer_as_fc_match_itself() -> None:
    """S15-T09: the lookup returns what the fc-match program prints (when it is installed)."""
    tool = shutil.which("fc-match")
    if tool is None:
        assert fonts.fc_match("Arial") == ""
        return
    printed = subprocess.run([tool, "-f", "%{family}", "Arial"], capture_output=True, text=True)
    assert fonts.fc_match("Arial") == printed.stdout.split(",")[0].strip()
