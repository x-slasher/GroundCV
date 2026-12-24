"""Files dropped on a Mac terminal after /upload (not an acceptance test ID)."""

from __future__ import annotations

import pytest

from core import programs
from core.cli import _typed_path


@pytest.mark.parametrize(
    ("typed", "path"),
    [
        (r" /Users/x/My\ CV\ \(new\).docx ", "/Users/x/My CV (new).docx"),
        ("'/Users/x/My CV.docx'", "/Users/x/My CV.docx"),
        ("/Users/x/cv.docx", "/Users/x/cv.docx"),
        (r"'/Users/x/a\b.docx'", r"/Users/x/a\b.docx"),
    ],
)
def test_path_dropped_on_a_mac_terminal(monkeypatch, typed, path) -> None:
    monkeypatch.setattr(programs, "is_mac", lambda: True)
    assert _typed_path(typed) == path


def test_linux_path_is_read_as_before(monkeypatch) -> None:
    monkeypatch.setattr(programs, "is_mac", lambda: False)
    assert _typed_path(r" '/home/x/My CV.docx' ") == "/home/x/My CV.docx"
    assert _typed_path(r"/home/x/a\b.docx") == r"/home/x/a\b.docx"
