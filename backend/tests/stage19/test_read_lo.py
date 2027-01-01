"""Stage 19 with LibreOffice: Word CVs printed to PDF and read back (S19-T12)."""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from core.ingest.pdf import pdf_to_docx
from core.ingest.pipeline import ingest
from core.render import to_pdf
from tests.fixtures.build_fixtures import GOOD

pytestmark = pytest.mark.needs_lo

# The text of these runs in columns or boxes, so its order in the file is not its order on paper
COLUMNS = {"cv_layout_table", "cv_textbox_sidebar", "cv_canva_style", "cv_sections_columns"}
SIGNS = set("•▪◦‣●○■□–—-*·o")
PAGE_NUMBER = re.compile(r"(?i)^\s*(page\s+)?\d{1,2}(\s*(of|/)\s*\d{1,2})?\s*$")


def paragraphs(path: Path, work: Path) -> list[str]:
    """Every visible paragraph, Word headers and footers too, each text once."""
    work.mkdir(parents=True, exist_ok=True)
    regions = ingest(path, work).region_map.non_empty()
    # As on paper: the header is above the text and the footer below it
    regions.sort(key=lambda r: ("/header" not in r.part) + ("/footer" in r.part))
    seen: set[str] = set()
    out = []
    for region in regions:
        if region.textbox_pair and region.textbox_pair in seen:
            continue  # the second copy that Word keeps of a text box
        seen.add(region.address)
        if not PAGE_NUMBER.match(region.text):
            out.append(region.text)
    return out


def words(texts: list[str]) -> list[str]:
    return [w for text in texts for w in text.split() if w not in SIGNS]


def letters(texts: list[str]) -> Counter[str]:
    """The bag of words with the hyphens out, so a word cut at a line end does not count."""
    return Counter(w.replace("-", "") for w in words(texts) if w.replace("-", ""))


def mend(got: list[str], want: list[str]) -> list[str]:
    """LibreOffice cuts a word that is wider than its text box (a long email address) and prints
    the rest on the next line, without a hyphen. Put such a word together again: only one of
    more than 20 characters that is in the Word file."""
    long_words = {w for w in words(want) if len(w) > 20}
    out: list[str] = []
    for text in got:
        last = out[-1].split()[-1] if out and out[-1].split() else ""
        first, _, rest = text.strip().partition(" ")
        if last and last + first in long_words:
            out[-1] += first
            text = rest
        out.append(text)
    return out


@pytest.mark.parametrize("name", [make.__name__ for make in GOOD])
async def test_s19_t12_word_to_pdf_and_back(cv_fixtures, tmp_path: Path, name: str) -> None:
    """S19-T12: no word lost or added, and at least 99% of the words in order."""
    assert name in cv_fixtures.good()
    # Print the cleaned copy: tracked changes and comments would be printed as marks.
    source = ingest(cv_fixtures.path(name), tmp_path / "clean").baseline
    pdf = await to_pdf(source, tmp_path / "pdf")
    copy = pdf_to_docx(pdf, tmp_path / "copy.docx")
    want = paragraphs(source, tmp_path / "a")
    got = mend(paragraphs(copy.docx, tmp_path / "b"), want)

    lost, added = letters(want) - letters(got), letters(got) - letters(want)
    assert (dict(lost), dict(added)) == ({}, {})

    if name in COLUMNS:
        pieces = [(words([text]), _nearest(text, got)) for text in want if words([text])]
    else:
        pieces = [(words(want), words(got))]
    total = sum(len(a) for a, _ in pieces)
    kept = sum(
        block.size
        for a, b in pieces
        for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    )
    assert kept / total >= 0.99


def _nearest(text: str, got: list[str]) -> list[str]:
    """The words of the paragraph of the copy that shares most words with `text`."""
    bag = Counter(words([text]))
    return max((words([g]) for g in got), key=lambda g: (bag & Counter(g)).total(), default=[])
