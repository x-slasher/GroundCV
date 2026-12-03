"""Table classification (PLAN 6.3) and data-table rows as dicts.

Data table: a header row plus 3 or more rows of the same grid width, short cell text, no
headings, bullets or nested tables in cells. Everything else is a layout table, whose cells
are treated like a document body. Merged cells (`w:gridSpan`, `w:vMerge`) are read once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lxml import etree

from core.ingest.ooxml import (
    W_P,
    W_TBL,
    W_TC,
    W_TR,
    W_VAL,
    StyleSheet,
    paragraph_numbering,
    paragraph_style,
    paragraph_text,
    qn,
)

SHORT_CELL_CHARS = 60
SHORT_SHARE = 0.8
MIN_DATA_ROWS = 3  # plus the header row

# Canonical keys for common CV table headers.
HEADER_ALIASES = {
    "institute": "institute",
    "institution": "institute",
    "university": "institute",
    "school": "institute",
    "college": "institute",
    "degree": "degree",
    "qualification": "degree",
    "programme": "degree",
    "program": "degree",
    "result": "result",
    "grade": "result",
    "gpa": "result",
    "cgpa": "result",
    "class": "result",
    "year": "year",
    "passing year": "year",
    "year of passing": "year",
    "graduation year": "year",
    "category": "category",
    "skills": "skills",
    "skill": "skills",
}


@dataclass
class Cell:
    element: etree._Element
    grid_col: int
    span: int
    vmerge: str | None  # None, "restart" or "continue"


def rows(tbl: etree._Element) -> list[etree._Element]:
    return [tr for tr in tbl if tr.tag == W_TR]


def cells(tr: etree._Element) -> list[Cell]:
    out: list[Cell] = []
    col = 0
    for tc in tr:
        if tc.tag != W_TC:
            continue
        tcpr = tc.find(qn("w:tcPr"))
        span, vmerge = 1, None
        if tcpr is not None:
            gs = tcpr.find(qn("w:gridSpan"))
            if gs is not None and (gs.get(W_VAL) or "1").isdigit():
                span = max(1, int(gs.get(W_VAL)))
            vm = tcpr.find(qn("w:vMerge"))
            if vm is not None:
                vmerge = "restart" if vm.get(W_VAL) == "restart" else "continue"
        out.append(Cell(tc, col, span, vmerge))
        col += span
    return out


def cell_paragraph_texts(tc: etree._Element, styles: StyleSheet) -> list[str]:
    return [paragraph_text(p, styles).text for p in tc if p.tag == W_P]


def cell_text(tc: etree._Element, styles: StyleSheet) -> str:
    return "\n".join(t for t in cell_paragraph_texts(tc, styles) if t.strip()).strip()


def classify(tbl: etree._Element, styles: StyleSheet) -> str:
    trs = rows(tbl)
    if len(trs) < 1 + MIN_DATA_ROWS:
        return "layout_table"
    widths = set()
    texts: list[str] = []
    for tr in trs:
        row_cells = cells(tr)
        widths.add(sum(c.span for c in row_cells))
        for c in row_cells:
            if c.element.find(W_TBL) is not None:
                return "layout_table"
            paragraphs = [p for p in c.element if p.tag == W_P]
            non_empty = [p for p in paragraphs if paragraph_text(p, styles).text.strip()]
            if len(non_empty) > 2:
                return "layout_table"
            for p in non_empty:
                if styles.is_heading(paragraph_style(p)) or paragraph_numbering(p, styles):
                    return "layout_table"
            if c.vmerge != "continue":
                text = cell_text(c.element, styles)
                if text:
                    texts.append(text)
    if len(widths) != 1 or not texts:
        return "layout_table"
    short = sum(1 for t in texts if len(t) < SHORT_CELL_CHARS)
    return "data_table" if short / len(texts) >= SHORT_SHARE else "layout_table"


def header_key(text: str, used: set[str]) -> str:
    norm = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    key = HEADER_ALIASES.get(norm) or norm.replace(" ", "_") or "column"
    base, n = key, 2
    while key in used:
        key, n = f"{base}_{n}", n + 1
    used.add(key)
    return key


def grid_values(tbl: etree._Element, styles: StyleSheet) -> list[list[str]]:
    """Cell text per grid column for every row; merged cells give their value to every
    grid slot they cover, and vertical continuations repeat the value above."""
    out: list[list[str]] = []
    width = max((sum(c.span for c in cells(tr)) for tr in rows(tbl)), default=0)
    for tr in rows(tbl):
        values = [""] * width
        for c in cells(tr):
            if c.vmerge == "continue" and out:
                text = out[-1][c.grid_col] if c.grid_col < width else ""
            else:
                text = cell_text(c.element, styles)
            for col in range(c.grid_col, min(width, c.grid_col + c.span)):
                values[col] = text
        out.append(values)
    return out


def rows_as_dicts(tbl: etree._Element, styles: StyleSheet) -> tuple[list[str], list[dict]]:
    """Header keys and one dict per data row (header row = first row)."""
    grid = grid_values(tbl, styles)
    if not grid:
        return [], []
    used: set[str] = set()
    keys: list[str] = []
    previous = None
    for text in grid[0]:
        # A header cell spanning several columns gives one key; extra columns get suffixes.
        keys.append(header_key(text if text != previous else f"{text} more", used))
        previous = text
    records = []
    for values in grid[1:]:
        if any(v.strip() for v in values):
            records.append(dict(zip(keys, values, strict=True)))
    return keys, records
