"""Layout check (R16) paragraph matching: a short unedited paragraph is found where it really is.

Regression from the Stage 7 live gate (S4-L01, 2026-11-27): a one-word heading matched a wrapped
line of the rewritten summary that began with the same word, so the check reported a font change
that never happened and the pair got no tailored file.
"""

from __future__ import annotations

from core.render import Word, check_paragraphs

BODY = ("Caladea-Regular", 11.0)
HEADING = ("Carlito-Bold", 14.0)


def _line(text: str, top: float, style: tuple[str, float], x: float = 90.1) -> list[Word]:
    words = []
    for token in text.split():
        words.append(Word(page=0, text=token, x0=x, top=top, font=style[0], size=style[1]))
        x += 6.0 * len(token) + 3.0
    return words


def test_s4_l01_heading_not_matched_inside_wrapped_edited_line() -> None:
    """The heading "Experience" is unedited. The rewritten summary wraps so one line starts with
    "Experience"; the check must compare the heading with the heading, not with that line."""
    base = _line("Frontend developer focused on web apps.", 180.0, BODY)
    base += _line("Experience", 223.5, HEADING)
    base += _line("Rebuilt the course player.", 240.0, BODY)
    edited = _line("Frontend developer with five years of", 180.0, BODY)
    edited += _line("Experience in React and TypeScript.", 198.0, BODY)
    edited += _line("Experience", 223.5, HEADING)
    edited += _line("Rebuilt the course player.", 240.0, BODY)
    assert check_paragraphs(base, edited, ["Experience", "Rebuilt the course player."]) == []


def test_s4_l01_real_heading_change_still_caught() -> None:
    """A heading whose font really changed is still reported, wrapped look-alike or not."""
    base = _line("Summary line here.", 180.0, BODY) + _line("Experience", 223.5, HEADING)
    edited = _line("Summary line that wraps", 180.0, BODY)
    edited += _line("Experience in React.", 198.0, BODY)
    edited += _line("Experience", 223.5, BODY)
    problems = check_paragraphs(base, edited, ["Experience"])
    assert problems and "changed font, size or position" in problems[0]


def test_s4_l01_short_table_cell_sharing_a_line_still_checked() -> None:
    """A short cell that shares its printed line with the next cell keeps the plain rule, so a
    font change in it is still caught."""
    base = _line("Skills", 300.0, HEADING) + _line("Python, Go", 300.0, BODY, x=200.0)
    edited = _line("Skills", 300.0, BODY) + _line("Python, Go", 300.0, BODY, x=200.0)
    problems = check_paragraphs(base, edited, ["Skills"])
    assert problems and "changed font, size or position" in problems[0]
