"""Paths typed or dropped after /upload in the terminal chat (not an acceptance test ID)."""

from __future__ import annotations

from core.cli import _typed_path


def test_typed_path() -> None:
    assert _typed_path(r" '/home/x/My CV.docx' ") == "/home/x/My CV.docx"
    assert _typed_path(r"/home/x/a\b.docx") == r"/home/x/a\b.docx"
