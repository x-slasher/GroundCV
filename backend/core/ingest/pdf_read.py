"""Read the text of a PDF CV and rebuild its structure (Stage 19). Runs as its own process, so a
hostile or broken file can only end this process: `python -m core.ingest.pdf_read FILE PAGES MB`.

Prints one JSON object: `{"error": code}`, or the paragraphs in reading order. Steps: words that a
reader of the page can see, columns, lines, paragraphs, then what each paragraph is. Everything is
decided in code from positions, sizes and fonts; no model is used.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_WORDS = 15_000
MAX_CHARS = 120_000
MAX_SIDE_PT = 3_000  # a page larger than this is no CV, and drawing it would take the memory
MIN_WORDS = 30  # fewer: a scan or a picture of a CV
DRAW_DPI = 108
TINY_PT = 3.0
PAGE_NUMBER = re.compile(r"^\W*(?:page\s*)?\d{1,3}(?:\s*(?:of|/|\|)\s*\d{1,3})?\W*$", re.I)
SIGNS = "•▪◦‣●○■□➢►✓–—-*·∙➤❖◆◇✔▸▶❯➔→"
_CID = re.compile(r"\(cid:\d+\)")
_BOLD = re.compile(r"bold|black|heavy|demi|semibd|-bd", re.I)
_CONTACT = re.compile(r"\S@\S|https?:|www\.|linkedin|github|\+?\d[\d ()-]{7,}\d", re.I)
_DOMAIN = re.compile(
    r"\.(?:com|org|net|edu|io|dev|info|me|ai|app|(?:co|ac)\.[a-z]{2})(?:/\S*)?$", re.I
)
_SIGN_FONT = re.compile(r"courier|symbol|wingdings|dingbats", re.I)
_ITALIC = re.compile(r"italic|oblique", re.I)
# Headings that name no section of their own but start a new part of the CV.
OTHER_HEADINGS = frozenset(
    ["languages", "interests", "hobbies", "references", "awards", "publications", "volunteering"]
    + ["volunteer", "achievements", "activities", "honors", "honours", "memberships", "hobby"]
    + ["additional", "information", "leadership", "affiliations", "strengths", "links"]
)
HEADING_FILLERS = frozenset(
    ["and", "professional", "personal", "technical", "key", "core", "relevant", "my", "other"]
    + ["history", "background", "career", "work", "me", "about", "details", "stack", "summary"]
    + ["of", "the", "areas", "selected", "additional", "soft", "hard", "main"]
)


class Refused(Exception):
    """`code` is turned into a plain reason by `core.ingest.pdf`."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    base: float  # baseline, from the top of the page
    size: float
    bold: bool = False
    italic: bool = False
    color: tuple[int, int, int] | None = None
    link: str = ""
    sign: bool = False  # a bullet sign
    moved: bool = False  # a date from the left margin, put at the end of its line


@dataclass
class Seg:
    """Words next to each other on one line, or one ruled table."""

    page: int
    words: list[Word]
    x0: float
    x1: float
    top: float
    bottom: float
    base: float
    table: list[list[str]] | None = None

    @property
    def size(self) -> float:
        return _main([(w.size, len(w.text)) for w in self.words]) if self.words else 0.0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class Line:
    page: int
    words: list[Word]
    gaps: list[str]  # what stands before each word: "", " " or a tab
    bullet: bool = False
    sign_x: float | None = None  # where its bullet sign stands
    table: list[list[str]] | None = None
    right: float = 0.0  # right edge of the column
    left: float = 0.0
    center: bool = False

    @property
    def text(self) -> str:
        return "".join(g + w.text for g, w in zip(self.gaps, self.words, strict=True))

    @property
    def x0(self) -> float:
        return self.words[0].x0

    @property
    def x1(self) -> float:
        return self.words[-1].x1

    @property
    def base(self) -> float:
        return self.words[0].base

    @property
    def size(self) -> float:
        return _main([(w.size, len(w.text)) for w in self.words])

    @property
    def bold(self) -> bool:
        return all(w.bold for w in self.words)

    @property
    def caps(self) -> bool:
        letters = [c for w in self.words for c in w.text if c.isalpha()]
        return len(letters) > 2 and all(c.isupper() for c in letters)

    @property
    def style(self) -> tuple:
        return (round(self.size), self.bold, self.caps, self.words[0].color)


@dataclass
class Page:
    number: int
    width: float
    height: float
    segs: list[Seg] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    footer: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)  # page numbers


def _main(weighted: Iterable[tuple[float, int]]) -> float:
    """The value that most characters have."""
    count: Counter[float] = Counter()
    for value, weight in weighted:
        count[round(value, 1)] += weight
    return count.most_common(1)[0][0] if count else 0.0


# ---------------------------------------------------------------------------
# Words


def _rgb(color: Any, space: Any) -> tuple[int, int, int] | None:
    """The fill colour, or None when its colour space says nothing simple."""
    if color is None:
        return (0, 0, 0)
    values = list(color) if isinstance(color, tuple | list) else [color]
    if not values or not all(isinstance(v, int | float) for v in values):
        return None
    if str(space) not in ("DeviceGray", "DeviceRGB", "DeviceCMYK", "ICCBased", "CalRGB", "CalGray"):
        return None
    values = [min(1.0, max(0.0, float(v))) for v in values]
    if len(values) == 1:
        values = values * 3
    elif len(values) == 4:
        c, m, y, k = values
        values = [(1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k)]
    if len(values) != 3:
        return None
    return tuple(round(v * 255) for v in values)  # type: ignore[return-value]


def _luma(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _clean(text: str) -> tuple[str, int]:
    """The text without control and private-use characters, and how many of its characters have
    no readable meaning."""
    text, bad = _CID.subn("", text)
    text = unicodedata.normalize("NFC", text.replace("\u00ad", ""))
    out = []
    for c in text:
        kind = unicodedata.category(c)
        if kind in ("Co", "Cn", "Cs") or c == "\ufffd":
            bad += 1
        elif kind not in ("Cc", "Cf", "Zl", "Zp"):
            out.append(" " if kind == "Zs" else c)
    return "".join(out).strip(), bad


def _seen(word: Word, gray: Any, scale: float) -> bool:
    """The word can be read on the drawn page."""
    import numpy as np

    height, width = gray.shape
    middle = ((word.x0 + word.x1) / 2 * scale, (word.top + word.bottom) / 2 * scale)
    if word.size < TINY_PT or not (0 <= middle[0] < width and 0 <= middle[1] < height):
        return False
    x0, x1 = max(0, int(word.x0 * scale)), min(width, int(word.x1 * scale) + 1)
    y0, y1 = max(0, int(word.top * scale)), min(height, int(word.bottom * scale) + 1)
    box = gray[y0:y1, x0:x1]
    if box.size == 0 or int(box.max()) - int(box.min()) < 24:
        return False
    if word.color is None or not any(c.isalnum() for c in word.text):
        return True  # a dash or a dot is too thin to compare its colour
    off = np.abs(box.astype(float) - _luma(word.color))
    # Something in its own colour is there, and something else around it.
    return bool(off.min() <= 110 and (off > 30).mean() >= 0.15)


def _overlapping(words: Sequence[Word]) -> bool:
    """Two different words in the same place: one of them is not what the reader sees."""
    rows: dict[int, list[Word]] = {}
    for w in words:
        for key in {int(w.top // 20), int(w.bottom // 20)}:
            rows.setdefault(key, []).append(w)
    for row in rows.values():
        row.sort(key=lambda w: w.x0)
        for i, a in enumerate(row):
            for b in row[i + 1 : i + 40]:
                if b.x0 >= a.x1:
                    break
                wide = min(a.x1, b.x1) - b.x0
                high = min(a.bottom, b.bottom) - max(a.top, b.top)
                small = min((a.x1 - a.x0) * (a.bottom - a.top), (b.x1 - b.x0) * (b.bottom - b.top))
                if high > 0 and small > 0 and wide * high > 0.5 * small:
                    return True
    return False


def _links(page: Any) -> list[tuple[float, float, float, float, str]]:
    out = []
    for link in (page.hyperlinks or [])[:200]:
        uri = str(link.get("uri") or "")
        if re.match(r"(?:https?://|mailto:|tel:)[\x21-\x7e]{1,400}$", uri, re.I):
            out.append((link["x0"], link["x1"], link["top"], link["bottom"], uri))
    return out


def read_words(page: Any) -> tuple[list[Word], list[str], int]:
    """(words a reader sees, words nobody sees, how many characters have no meaning)."""
    import numpy as np

    left, top = page.bbox[0], page.bbox[1]
    tiny = [c["text"] for c in page.chars if c["size"] < TINY_PT and c["text"].strip()]
    page = page.filter(lambda o: o["object_type"] != "char" or o["size"] >= TINY_PT)
    page = page.dedupe_chars(tolerance=1)  # bold made by printing twice
    found = page.extract_words(x_tolerance_ratio=0.15, y_tolerance=2, return_chars=True)
    if len(found) > MAX_WORDS:
        raise Refused("too_long")
    if not found:
        return [], tiny, 0
    drawn = page.to_image(resolution=DRAW_DPI, antialias=True).original.convert("L")
    gray, scale = np.asarray(drawn), DRAW_DPI / 72
    links = _links(page)
    words: list[Word] = []
    hidden = tiny
    unreadable = 0
    for w in found:
        chars = w["chars"]
        text, bad = _clean(w["text"])
        first = chars[0]
        fonts = [str(c["fontname"]) for c in chars]
        word = Word(
            text=text,
            x0=w["x0"] - left,
            x1=w["x1"] - left,
            top=w["top"] - top,
            bottom=w["bottom"] - top,
            base=round(w["bottom"] - top, 2),
            size=_main([(c["size"], 1) for c in chars]),
            bold=sum(bool(_BOLD.search(f)) for f in fonts) * 2 > len(fonts),
            italic=sum(bool(_ITALIC.search(f)) for f in fonts) * 2 > len(fonts),
            color=_rgb(first.get("non_stroking_color"), first.get("ncs")),
        )
        matrix = first.get("matrix")
        if matrix:
            word.base = round(page.height - float(matrix[5]), 2)
        if not _seen(word, gray, scale):
            hidden.append(text)
            continue
        if not w.get("upright", True):
            if len(text) > 1:
                raise Refused("rotated")
            continue
        if not text:
            if len(chars) > 1:
                unreadable += bad
                continue
            word.text, word.sign = "•", True  # a sign of a symbol font: a bullet or an icon
        else:
            unreadable += bad
            round_o = text == "o" and bool(_SIGN_FONT.search(fonts[0]))  # Word's second level
            word.sign = round_o or (len(text) == 1 and text in SIGNS)
        cx, cy = (word.x0 + word.x1) / 2, (word.top + word.bottom) / 2
        for x0, x1, y0, y1, uri in links:
            if x0 - left <= cx <= x1 - left and y0 - top <= cy <= y1 - top:
                word.link = uri
                break
        words.append(word)
    if _overlapping(words):
        raise Refused("overlapping")
    return words, hidden, unreadable


def drawn_signs(page: Any, words: Sequence[Word]) -> list[Word]:
    """Bullets drawn as small filled shapes: one just left of a line, nothing else before it."""
    left, top = page.bbox[0], page.bbox[1]
    out: list[Word] = []
    shapes = [*page.rects, *page.curves]
    if len(shapes) > 3_000:
        return out
    for s in shapes:
        wide, high = s["x1"] - s["x0"], s["bottom"] - s["top"]
        if not (1.5 <= wide <= 8 and 1.5 <= high <= 8 and 0.6 <= wide / high <= 1.7):
            continue
        x0, x1, mid = s["x0"] - left, s["x1"] - left, (s["top"] + s["bottom"]) / 2 - top
        row = [w for w in words if w.top <= mid <= w.bottom]
        after = [w for w in row if w.x0 >= x1 - 0.5]
        before = [w for w in row if w.x1 <= x0 + 0.5 and x0 - w.x1 < 60]
        if before or not after:
            continue
        first = min(after, key=lambda w: w.x0)
        if first.x0 - x1 > 25 or first.sign or any(abs(o.x0 - x0) < 3 and o.base == first.base
                                                   for o in out):  # fmt: skip
            continue
        out.append(Word("•", x0, x1, first.top, first.bottom, first.base, first.size, sign=True))
    return out


# ---------------------------------------------------------------------------
# Lines on the page


def _tables(page: Any, words: list[Word], number: int) -> tuple[list[Seg], list[Word]]:
    """Tables drawn with lines, and the words outside them."""
    left, top = page.bbox[0], page.bbox[1]
    if len(page.rects) + len(page.lines) + len(page.curves) > 2_000:
        return [], words
    out: list[Seg] = []
    for table in page.find_tables()[:20]:
        rows = [[c for c in row.cells] for row in table.rows]
        if len(rows) < 2 or max(len([c for c in r if c]) for r in rows) < 2:
            continue
        x0, y0, x1, y1 = table.bbox[0] - left, table.bbox[1] - top, table.bbox[2] - left, table.bbox[3] - top  # fmt: skip  # noqa: E501
        inside = [w for w in words if x0 <= (w.x0 + w.x1) / 2 <= x1 and y0 <= (w.top + w.bottom) / 2 <= y1]  # fmt: skip  # noqa: E501
        cells: list[list[str]] = []
        used = 0
        for row in rows:
            texts = []
            for cell in row:
                mine = []
                if cell:
                    a, b, c, d = cell[0] - left, cell[1] - top, cell[2] - left, cell[3] - top
                    mine = [w for w in inside if a <= (w.x0 + w.x1) / 2 < c and b <= (w.top + w.bottom) / 2 < d]  # fmt: skip  # noqa: E501
                used += len(mine)
                lines = join_words([s for s in segments(mine, number)])
                texts.append(" ".join(line.text.replace("\t", " ") for line in lines))
            cells.append(texts)
        filled = [t for row in cells for t in row if t]
        size = sum(len(r) for r in cells)
        if used != len(inside) or len(filled) < 0.6 * size or len(filled) < 4:
            continue
        if max(len(t.split()) for t in filled) > 25:
            continue  # boxes around whole parts of the page, not a table of facts
        out.append(Seg(number, [], x0, x1, y0, y1, y0, table=cells))
        taken = {id(w) for w in inside}
        words = [w for w in words if id(w) not in taken]
    return out, words


def segments(words: Sequence[Word], number: int) -> list[Seg]:
    """Words on one baseline without a wide space between them."""
    out: list[Seg] = []
    rows: list[list[Word]] = []
    for w in sorted(words, key=lambda w: (w.base, w.x0)):
        if rows and abs(rows[-1][0].base - w.base) <= 1.2:
            rows[-1].append(w)
        else:
            rows.append([w])
    for row in rows:
        row = _small_caps(sorted(row, key=lambda w: w.x0))
        part: list[Word] = []
        for w in row:
            wide = part and w.x0 - part[-1].x1 > max(part[-1].size, w.size, 7.0)
            if wide and not (len(part) == 1 and part[0].sign and w.x0 - part[0].x1 < 40):
                out.append(_seg(number, part))
                part = []
            part.append(w)
        out.append(_seg(number, part))
    return _raised(out)


def _small_caps(row: list[Word]) -> list[Word]:
    """A word set in two sizes without a space ("D" and "ANIEL") is one word."""
    out: list[Word] = []
    for w in row:
        last = out[-1] if out else None
        if (
            last is not None
            and abs(last.size - w.size) > 0.5
            and -1 < w.x0 - last.x1 < 0.1 * max(last.size, w.size)
            and last.text[-1:].isupper()
            and w.text[:1].isupper()
        ):
            last.text += w.text
            last.x1 = w.x1
        else:
            out.append(w)
    return out


def _seg(number: int, words: list[Word]) -> Seg:
    return Seg(
        number, words, words[0].x0, words[-1].x1,
        min(w.top for w in words), max(w.bottom for w in words), words[0].base,
    )  # fmt: skip


def _raised(segs: list[Seg]) -> list[Seg]:
    """Put a raised or lowered bit ("1st", "x2") back into its line."""
    out: list[Seg] = []
    for s in segs:
        host = None
        if len(s.words) <= 2:
            for o in segs:
                near = abs(o.base - s.base) <= 0.5 * o.size and o is not s and o.size > s.size + 0.5
                if near and any(abs(s.x0 - w.x1) <= 0.3 * o.size for w in o.words):
                    host = o
                    break
        if host is None:
            out.append(s)
        else:
            for w in s.words:
                w.base = host.base
            host.words = sorted([*host.words, *s.words], key=lambda w: w.x0)
            host.x1 = max(host.x1, s.x1)
    return out


def strip_margins(pages: list[Page]) -> None:
    """Move page numbers, repeated headers and footers, and a single line that stands apart in
    the margin out of the text."""
    body = _main([(w.size, len(w.text)) for p in pages for s in p.segs for w in s.words])
    repeated: dict[tuple[str, str], set[int]] = {}
    edges: list[tuple[Page, str, list[Seg], str, float, bool]] = []
    for p in pages:
        rows: list[list[Seg]] = []
        for s in sorted((s for s in p.segs if s.table is None), key=lambda s: s.base):
            if rows and abs(rows[-1][0].base - s.base) <= 1.2:
                rows[-1].append(s)
            else:
                rows.append([s])
        for side, picked in (("top", rows[:2]), ("bottom", rows[::-1][:2])):
            for i, row in enumerate(picked):
                at = row[0].base / p.height
                if not (at < 0.1 if side == "top" else at > 0.9) or len(rows) <= 3:
                    break
                text = " ".join(s.text for s in sorted(row, key=lambda s: s.x0))
                order = rows if side == "top" else rows[::-1]
                gap = abs(order[i + 1][0].base - row[0].base)
                next_size = max(s.size for s in order[i + 1])
                edges.append((p, side, row, text, gap, i == 0 and next_size > body * 1.25))
                repeated.setdefault((side, re.sub(r"\d+", "#", text)), set()).add(p.number)
    kept: set[tuple[str, str]] = set()
    for p, side, row, text, gap, above_name in edges:
        key = (side, re.sub(r"\d+", "#", text))
        size = max(s.size for s in row)
        # The last line of a page, far below the text, or a small line far above the name.
        apart = gap > 2.2 * max(size, body) and size <= body + 0.5
        alone = apart and (side == "bottom" or above_name)
        if not (PAGE_NUMBER.match(text) or len(repeated[key]) > 1 or alone):
            continue
        p.segs = [s for s in p.segs if not any(s is r for r in row)]
        for seg in row:
            if PAGE_NUMBER.match(seg.text) or key in kept:
                p.dropped.append(seg.text)
            else:
                (p.header if side == "top" else p.footer).append(seg.text)
        kept.add(key)


# ---------------------------------------------------------------------------
# Columns


@dataclass
class Block:
    """Lines over the full width, or two columns next to each other."""

    segs: list[Seg] = field(default_factory=list)
    gutter: float | None = None
    left: list[Block] = field(default_factory=list)
    right: list[Block] = field(default_factory=list)


_MONTH = r"(?:[A-Za-z]{3,9}\.?\s+|\d{1,2}[/.])?"
_WHEN = rf"(?:{_MONTH}(?:19|20)\d{{2}}|present|current|now|today|ongoing)"
_DATES = re.compile(rf"^\(?{_WHEN}(?:\s*(?:[-–—/]|to|until)\s*(?:{_WHEN})?)?\)?$", re.I)


def _beside(seg: Seg, segs: Sequence[Seg]) -> Seg | None:
    """The text right of `seg` on its line, when nothing stands left of it."""
    row = [s for s in segs if s is not seg and s.words and abs(s.base - seg.base) <= 0.4 * seg.size]
    if any(s.x0 < seg.x0 for s in row) or not row:
        return None
    return min(row, key=lambda s: s.x0)


def _margin(segs: list[Seg], body: float) -> list[Seg]:
    """Dates, or headings, in a narrow left margin beside the text they belong to. They are no
    column of their own: a date goes to the end of its line, a heading above it."""
    for dates in (True, False):
        words = [s for s in segs if s.words]
        picked = [
            s
            for s in words
            if (_DATES.match(s.text) if dates else _exact_heading(_spaced(s.words)))
            and (dates or _emphasised(s, body))
        ]
        pairs = [(s, t) for s in picked if (t := _beside(s, words)) is not None]
        if len(pairs) < 2:
            continue
        edge = min(t.x0 for _, t in pairs)
        top, low = min(s.top for s, _ in pairs), max(s.bottom for s, _ in pairs)
        left = [s for s in words if s.x1 <= edge and s.bottom > top and s.top < low + 2 * body]
        own = [s for s in left if not _exact_heading(_spaced(s.words)) and not any(
            s is p for p in picked)]  # fmt: skip
        if len(own) > (len(pairs) if dates else 0):
            continue
        if not dates:
            for s, t in pairs:
                s.base = min(s.base, t.base) - 1.5
                s.top = min(s.top, t.top) - 1.5
                s.x1 = max(s.x1, t.x1)  # it heads the whole width now
                for w in s.words:
                    w.base = s.base
            continue
        gone: list[Seg] = []
        pairs += [(s, t) for s in own if (t := _beside(s, words)) is not None]
        for s, t in sorted(pairs, key=lambda p: p[0].base):
            if any(s is g for g in gone) or any(t is q for q, _ in pairs):
                continue
            more = [s]
            if re.search(r"(?:[-–—]|to)$", s.text):  # "Jan 2020 -" and "Present" below it
                under = [
                    o for o in left if abs(o.x0 - s.x0) < 4 and 0 < o.base - s.base < 2 * s.size
                ]
                more += [o for o in under if _DATES.match(o.text)][:1]
            for part in more:
                gone.append(part)
                for w in part.words:
                    w.moved, w.base = True, t.base
                t.words = [*t.words, *part.words]
        segs = [s for s in segs if not any(s is g for g in gone)]
    return segs


def _emphasised(seg: Seg, body: float) -> bool:
    letters = [c for c in seg.text if c.isalpha()]
    caps = len(letters) > 2 and all(c.isupper() for c in letters)
    return caps or seg.size > body + 0.7 or all(w.bold for w in seg.words)


def _has_heading(segs: Sequence[Seg], body: float) -> bool:
    return any(s.words and _exact_heading(_spaced(s.words)) and _emphasised(s, body) for s in segs)


def _paired(a: Sequence[Seg], b: Sequence[Seg]) -> float:
    """How much of `a` stands on the same lines as `b`."""
    other = sorted(s.base for s in b)
    import bisect

    hits = 0
    for s in a:
        i = bisect.bisect_left(other, s.base - 1.5)
        hits += i < len(other) and other[i] <= s.base + 1.5
    return hits / len(a) if a else 1.0


def _are_columns(left: Sequence[Seg], right: Sequence[Seg], body: float) -> bool:
    """Two texts next to each other, and not one text with dates at its edge or a list of pairs."""
    top = max(min(s.top for s in left), min(s.top for s in right)) - 2
    low = min(max(s.bottom for s in left), max(s.bottom for s in right)) + 2
    left = [s for s in left if s.bottom > top and s.top < low]
    right = [s for s in right if s.bottom > top and s.top < low]
    if not left or not right:
        return False
    rows = min(len({round(s.base) for s in left}), len({round(s.base) for s in right}))
    lists = [sum(bool(s.words) and s.words[0].sign for s in side) for side in (left, right)]
    if lists[0] * 2 >= len(left) and lists[1] * 2 >= len(right):
        return rows >= 2  # two lists of bullets
    a, b = _has_heading(left, body), _has_heading(right, body)
    if a and b:
        return rows >= 2
    few, many = (left, right) if len(left) <= len(right) else (right, left)
    if _paired(few, many) >= 0.75 and not _has_heading(few, body):
        return False
    return rows >= (2 if a or b else 4)


def split_columns(segs: list[Seg], body: float, depth: int = 0) -> list[Block]:
    """The blocks of one page (or of one column) from top to bottom."""
    segs = sorted(_margin(segs, body), key=lambda s: (s.top, s.x0))
    if depth >= 3 or len(segs) < 6:
        return [Block(segs)] if segs else []
    starts = Counter(round(s.x0 / 2) * 2 for s in segs)
    first = min(starts)
    edges = [x for x, _ in starts.most_common(25) if x > first + 30]
    best: tuple[int, float, int, int] | None = None
    for edge in edges:
        x = edge - 2.0
        start = 0
        for end in range(len(segs) + 1):
            crossing = end < len(segs) and segs[end].x0 < x and segs[end].x1 > x - 4
            if end < len(segs) and not crossing:
                continue
            band = segs[start:end]
            left = [s for s in band if s.x1 <= x]
            right = [s for s in band if s.x0 >= x]
            larger = left and right and (best is None or len(band) > best[0])
            if larger and _are_columns(left, right, body):
                best = (len(band), x, start, end)
            start = end + 1
    if best is None:
        return [Block(segs)]
    _, x, start, end = best
    band = segs[start:end]
    left = [s for s in band if s.x1 <= x]
    right = [s for s in band if s.x0 >= x]
    above, below = segs[:start], segs[end:]
    # Short lines next to nothing, before or after a full-width line, belong to the full width.
    if above:
        edge_top = min(s.top for s in right) - 2
        above += [s for s in left if s.bottom < edge_top]
        left = [s for s in left if s.bottom >= edge_top]
    if below:
        edge_low = max(s.bottom for s in right) + 2
        below = [s for s in left if s.top > edge_low] + below
        left = [s for s in left if s.top <= edge_low]
    if not left:
        return [Block(segs)]
    return [
        *split_columns(above, body, depth + 1),
        Block(
            gutter=x,
            left=split_columns(left, body, depth + 1),
            right=split_columns(right, body, depth + 1),
        ),
        *split_columns(below, body, depth + 1),
    ]


def _flat(blocks: Sequence[Block]) -> list[Seg]:
    return [s for b in blocks for s in (*b.segs, *_flat(b.left), *_flat(b.right))]


def merge_pages(pages: Sequence[list[Block]]) -> list[Block]:
    """One list of blocks: a column goes on in the same column of the next page."""
    out: list[Block] = []
    for blocks in pages:
        for block in blocks:
            last = out[-1] if out else None
            if last is None:
                out.append(block)
            elif last.gutter is None and block.gutter is None:
                last.segs = [*last.segs, *block.segs]  # one text over the page break
            elif last.gutter is None:
                out.append(block)
            elif block.gutter is not None and abs(block.gutter - last.gutter) < 15:
                last.left += block.left
                last.right += block.right
            elif block.gutter is None and all(s.x0 >= last.gutter for s in block.segs):
                last.right.append(block)
            elif block.gutter is None and all(s.x1 <= last.gutter for s in block.segs):
                last.left.append(block)
            else:
                out.append(block)
    return out


# ---------------------------------------------------------------------------
# Lines and paragraphs


def _spaced(words: Sequence[Word]) -> str:
    """The text, with "E X P E R I E N C E" read as one word."""
    return " ".join(w.text for w in _close_up(list(words)))


def _close_up(words: list[Word]) -> list[Word]:
    single = [w for w in words if len(w.text) == 1 and w.text.isalpha()]
    if len(words) < 4 or len(single) < 0.8 * len(words):
        return words
    gaps = [b.x0 - a.x1 for a, b in zip(words, words[1:], strict=False)]
    usual = statistics.median(gaps)
    out = [Word(**vars(words[0]))]
    for gap, w in zip(gaps, words[1:], strict=True):
        if gap <= usual * 1.6 + 0.5:
            out[-1].text += w.text
            out[-1].x1 = w.x1
        else:
            out.append(Word(**vars(w)))
    return out


def join_words(segs: Sequence[Seg]) -> list[Line]:
    """Lines from left to right, top to bottom, of the segments of one column."""
    lines: list[Line] = []
    rows: list[list[Seg]] = []
    for s in sorted(segs, key=lambda s: (s.page, s.base, s.x0)):
        same = rows and rows[-1][0].page == s.page and abs(rows[-1][0].base - s.base) <= 1.2
        if same and s.table is None and rows[-1][0].table is None:
            rows[-1].append(s)
        else:
            rows.append([s])
    for row in rows:
        if row[0].table is not None:
            lines.append(Line(row[0].page, [], [], table=row[0].table))
            continue
        row.sort(key=lambda s: s.x0)
        starts = [i for i, s in enumerate(row) if i and s.words[0].sign and len(s.words) > 1]
        if starts:  # lists next to each other that are too short for columns
            for a, b in zip([0, *starts], [*starts, len(row)], strict=True):
                lines += join_words(row[a:b])
            continue
        words: list[Word] = []
        for s in row:
            words += _close_up(s.words)
        bullet = words[0].sign and len(words) > 1
        sign_x = words[0].x0 if bullet else None
        if bullet:
            words = words[1:]
        while words and words[0].sign and words[0].text == "•":
            words = words[1:]
        while words and words[-1].sign and words[-1].text == "•":
            words = words[:-1]
        if not words:
            continue
        gaps = [""]
        for a, b in zip(words, words[1:], strict=False):
            space = b.x0 - a.x1
            wide = space > 1.3 * max(a.size, b.size) or (b.moved and not a.moved)
            gaps.append("\t" if wide else " ")
        lines.append(Line(row[0].page, words, gaps, bullet=bullet, sign_x=sign_x))
    return lines


def _mark_edges(lines: list[Line], page_mid: float | None) -> None:
    """Left and right edge of the column, and lines that are centred in it."""
    text = [line for line in lines if line.words]
    if not text:
        return
    left, right = (
        min(w.x0 for w in text),
        max(w.x1 for line in text for w in line.words if not w.moved),
    )
    for line in text:
        line.left, line.right = left, right
        a, b = line.x0 - left, right - line.x1
        line.center = (
            page_mid is not None
            and a > 20
            and abs((line.x0 + line.x1) / 2 - page_mid) < 4
            and "\t" not in line.gaps
            and not line.bullet
            and b > 20
        )


def _goes_on(prev: Line, line: Line, pitch: float, start_x: float) -> bool:
    """`line` is the rest of the paragraph that `prev` belongs to."""
    if prev.table is not None or line.table is not None or line.bullet:
        return False
    first_sign = line.words[0].text[:1]
    if not first_sign.isalnum() and first_sign not in "&–—-(/\"'“‘$£€+%#@.":
        return False  # an icon or another list sign starts something new
    if abs(prev.size - line.size) > 0.6 or prev.center != line.center or "\t" in prev.gaps:
        return False
    if prev.caps != line.caps and (prev.caps or line.caps) and len(line.words) > 1:
        return False
    if prev.bold != line.bold and (prev.bold or len(line.words) > 2 and line.bold):
        return False
    if prev.page == line.page:
        if not 0 < line.base - prev.base <= max(pitch * 1.25, line.size * 1.15):
            return False
    elif line.page != prev.page + 1:
        return False
    starts = [start_x, *([prev.sign_x] if prev.sign_x is not None else [])]
    if not line.center and all(abs(line.x0 - x) > 3.5 for x in starts):
        return False
    if _cut_address(prev, line):
        return True
    if _CONTACT.search(prev.text) and _CONTACT.search(line.text):
        return False
    ends = prev.text.rstrip()[-1:] in ".!?"
    if line.words[0].text[:1].islower() and not ends and (prev.bullet or len(prev.words) > 3):
        return True
    width = prev.right - prev.left
    used = prev.x1 - prev.left
    first = line.words[0]
    fits = prev.x1 + 0.25 * prev.size + (first.x1 - first.x0) < prev.right - 1
    if fits or width <= 0 or used < 0.55 * width:
        return False
    if len(prev.words) < 3 and len(line.words) < 3:
        return False  # a list of short items, one on each line
    if ends and first.text[:1].isupper() and prev.page != line.page:
        return False
    return not (ends and first.text[:1].isupper() and used < 0.8 * width)


def _cut_address(prev: Line, line: Line) -> bool:
    """An email or web address too long for its column: "jo@example.co" and "m" below it."""
    if len(prev.words) != 1 or len(line.words) != 1 or not re.search(r"\S@|www\.|//", prev.text):
        return False
    return not _DOMAIN.search(prev.text) and bool(_DOMAIN.search(prev.text + line.text))


def _pitch(lines: Sequence[Line]) -> dict[float, float]:
    """The usual distance between lines of one paragraph, by font size."""
    found: dict[float, list[float]] = {}
    for a, b in zip(lines, lines[1:], strict=False):
        if a.words and b.words and a.page == b.page and abs(a.size - b.size) < 0.6:
            step = b.base - a.base
            if 0.9 * b.size <= step <= 2.2 * b.size:
                found.setdefault(round(b.size, 1), []).append(step)
    return {size: sorted(steps)[len(steps) // 5] for size, steps in found.items()}


def _beside_date(prev: Line, line: Line, pitch: dict[float, float]) -> bool:
    """`prev` is "BSc Economics, [tab] 2016 - 2019" and `line` the rest of its left half."""
    if prev.gaps.count("\t") != 1 or line.table is not None or line.bullet or "\t" in line.gaps:
        return False
    half = prev.words[: prev.gaps.index("\t")]
    near = 0 < line.base - prev.base <= 1.25 * pitch.get(round(line.size, 1), line.size * 1.25)
    same = prev.page == line.page and abs(prev.x0 - line.x0) < 3.5 and prev.size == line.size
    alike = half[-1].bold == line.words[0].bold and half[-1].italic == line.words[0].italic
    return near and same and alike and half[-1].text.endswith(",") and len(line.words) <= 6


@dataclass
class Para:
    lines: list[Line]
    kind: str = "text"

    @property
    def head(self) -> Line:
        return self.lines[0]


def paragraphs(lines: Sequence[Line]) -> list[Para]:
    pitch = _pitch(lines)
    out: list[Para] = []
    for line in lines:
        prev = out[-1].lines[-1] if out else None
        if prev is not None and prev.words and line.words:
            start = out[-1].lines[1].x0 if len(out[-1].lines) > 1 else prev.x0
            usual = pitch.get(round(line.size, 1), line.size * 1.25)
            if _goes_on(prev, line, usual, start):
                out[-1].lines.append(line)
                continue
        if prev is not None and _beside_date(prev, line, pitch):
            at = prev.gaps.index("\t")
            prev.words[at:at] = line.words
            prev.gaps[at:at] = [" ", *line.gaps[1:]]
            continue
        kind = "table" if line.table is not None else "bullet" if line.bullet else "text"
        out.append(Para([line], kind))
    return out


# ---------------------------------------------------------------------------
# What a paragraph is


def _exact_heading(text: str) -> bool:
    """The words of a heading and nothing else: "Work Experience", "Languages"."""
    from core.ingest.region_map import SECTION_KEYWORDS

    words = re.sub(r"[^a-z ]+", " ", text.lower()).split()
    if not words or len(words) > 5 or re.search(r"\d", text):
        return False
    known = {w for _, keys in SECTION_KEYWORDS for k in keys for w in k.split()} | OTHER_HEADINGS
    return any(w in known for w in words) and all(w in known | HEADING_FILLERS for w in words)


def classify(paras: list[Para], body: float) -> None:
    """Find the name and the headings."""
    one = [p for p in paras if p.kind == "text" and "\t" not in p.head.gaps]
    early = [p for p in one[:12] if p.head.size >= body * 1.25 and not _exact_heading(p.head.text)]
    if early:
        name = max(early, key=lambda p: p.head.size)
        name.kind = "title"
    headings = [
        p
        for p in one
        if p.kind == "text"
        and len(p.lines) == 1
        and _exact_heading(p.head.text)
        and (p.head.size > body + 0.7 or p.head.bold or p.head.caps)
    ]
    if not headings:
        headings = [
            p for p in one if p.kind == "text" and len(p.lines) == 1 and _exact_heading(p.head.text)
        ]
    for p in headings:
        p.kind = "heading"
    styles = Counter(p.head.style for p in headings)
    if not styles:
        return
    usual, _ = styles.most_common(1)[0]
    bullets = {p.head.style for p in paras if p.kind == "bullet"}
    if usual in bullets or not (usual[0] > body + 0.7 or usual[2]):
        return  # too plain to tell a heading from a company name
    for p in one:
        plain = p.kind == "text" and len(p.lines) == 1 and len(p.head.words) <= 6
        if plain and p.head.style == usual and not re.search(r"[\d@,|]", p.head.text):
            p.kind = "heading"


def _name_skills(paras: Sequence[Para]) -> None:
    """Skills set apart only by space get a bar between them, so they stay separate."""
    from core.ingest.region_map import section_for

    section = None
    for p in paras:
        if p.kind == "heading":
            section = section_for(p.head.text)
        elif section == "skills" and p.kind == "text":
            for line in p.lines:
                pair = line.gaps.count("\t") == 1 and "," in line.text  # "Tools [tab] Git, Jira"
                if not pair and not any(re.search(r"(?:19|20)\d\d", w.text) for w in line.words):
                    line.gaps = [" | " if g == "\t" else g for g in line.gaps]


def order(
    blocks: Sequence[Block], body: float, page_mid: float | None, deep: bool = False
) -> list[Para]:
    """Paragraphs in reading order. Of two columns, what stands above the first heading of the
    main one comes first (the name), then the side column, then the rest of the main one."""
    out: list[Para] = []
    for block in blocks:
        if block.gutter is None:
            lines = join_words(block.segs)
            _mark_edges(lines, None if deep else page_mid)
            out += paragraphs(lines)
            continue
        left, right = _column(block.left, body), _column(block.right, body)
        if not any(_before_heading(side, body)[1] for side in (left, right)):
            out += [*left, *right]
            continue
        size = [sum(len(p.head.text) for p in side) for side in (left, right)]
        main, side = (left, right) if size[0] > size[1] else (right, left)
        before, rest = _before_heading(main, body)
        side_before, side_rest = _before_heading(side, body)
        tall = [max((p.head.size for p in part if p.head.words), default=0.0)
                for part in (before, side_before)]  # fmt: skip
        if tall[1] > tall[0]:
            out += [*side_before, *before, *side_rest, *rest]
        else:
            out += [*before, *side, *rest]
    return out


def _column(blocks: list[Block], body: float) -> list[Para]:
    """A column read as one text, unless it has columns of its own."""
    if all(b.gutter is None for b in blocks):
        lines = join_words([s for b in blocks for s in b.segs])
        _mark_edges(lines, None)
        return paragraphs(lines)
    return order(blocks, body, None, deep=True)


def _before_heading(paras: list[Para], body: float) -> tuple[list[Para], list[Para]]:
    for i, p in enumerate(paras):
        line = p.head
        if line.words and _exact_heading(line.text) and (line.bold or line.caps or line.size > body + 0.7):  # fmt: skip  # noqa: E501
            return paras[:i], paras[i:]
    return paras, []


def runs(para: Para, known: set[str]) -> list[dict[str, Any]]:
    """The text of a paragraph in pieces of one look. A word cut at the end of a line is joined:
    the hyphen stays unless the document has the word without it."""
    pieces: list[tuple[str, Word]] = []
    for line_before, line in zip([para.lines[0], *para.lines], para.lines, strict=False):
        for gap, w in zip(line.gaps, line.words, strict=True):
            if gap == "" and pieces:  # first word of a further line
                before, last = pieces[-1]
                if re.search(r"[A-Za-z]-$", before) and w.text[:1].islower():
                    whole = re.sub(r"\W", "", before.split()[-1] + w.text).lower()
                    if whole in known:
                        pieces[-1] = (before[:-1], last)
                    gap = ""
                elif re.search(r"\w/$", before) or _cut_address(line_before, line):
                    gap = ""
                else:
                    gap = " "
            pieces.append((gap + w.text, w))
    out: list[dict[str, Any]] = []
    for text, w in pieces:
        look = {"b": w.bold, "i": w.italic, "l": w.link}
        if out and {k: out[-1][k] for k in look} == look:
            out[-1]["t"] += text
        else:
            out.append({"t": text, **look})
    return out


# ---------------------------------------------------------------------------
# The whole file


def _letters(text: str) -> Counter[str]:
    return Counter(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def second_reader(path: str) -> Counter[str]:
    """The letters PDFium finds, to compare with."""
    import pypdfium2

    found: Counter[str] = Counter()
    with pypdfium2.PdfDocument(path) as doc:
        for number in range(len(doc)):
            page = doc[number]
            text = page.get_textpage()
            found += _letters(text.get_text_bounded())
            text.close()
            page.close()
    return found


def read(path: str, max_pages: int) -> dict[str, Any]:
    import pdfplumber
    from pdfminer.pdfdocument import PDFPasswordIncorrect

    try:
        doc = pdfplumber.open(path)
    except Exception as exc:
        cause = exc.args[0] if exc.args else exc
        locked = isinstance(exc, PDFPasswordIncorrect) or isinstance(cause, PDFPasswordIncorrect)
        raise Refused("password" if locked else "damaged") from exc
    with doc:
        if not doc.pages:
            raise Refused("damaged")
        if len(doc.pages) > max_pages:
            raise Refused("pages")
        pages: list[Page] = []
        unreadable = total = 0
        hidden: list[str] = []
        fonts: Counter[str] = Counter()
        seen: list[str] = []
        for number, page in enumerate(doc.pages):
            if max(page.width, page.height) > MAX_SIDE_PT:
                raise Refused("page_size")
            words, unseen, bad = read_words(page)
            hidden += unseen
            unreadable += bad
            total += sum(len(w.text) for w in words)
            if total > MAX_CHARS:
                raise Refused("too_long")
            for c in page.chars:
                fonts[str(c["fontname"])] += 1
            seen += [w.text for w in words if not w.sign]
            words += drawn_signs(page, words)
            tables, rest = _tables(page, words, number)
            sheet = Page(number, float(page.width), float(page.height))
            sheet.segs = [*tables, *segments(rest, number)]
            pages.append(sheet)
            page.close()
    if unreadable > max(3, 0.01 * total):
        raise Refused("unreadable")
    if len(seen) < MIN_WORDS:
        raise Refused("scan")
    strip_margins(pages)
    body = _main([(w.size, len(w.text)) for p in pages for s in p.segs for w in s.words]) or 10.0
    blocks = merge_pages([split_columns(p.segs, body) for p in pages])
    paras = order(blocks, body, pages[0].width / 2)
    classify(paras, body)
    _name_skills(paras)
    known = {re.sub(r"\W", "", w).lower() for w in seen}
    out = []
    for p in paras:
        if p.kind == "table":
            out.append({"kind": "table", "rows": p.head.table})
        else:
            head = p.head
            out.append(
                {
                    "kind": p.kind,
                    "runs": runs(p, known),
                    "size": head.size,
                    "color": head.words[0].color,
                    "center": head.center,
                }
            )
    return {
        "pages": len(pages),
        "hidden": sum(len(w) for w in hidden),
        "hidden_letters": _letters(" ".join(hidden)),
        "dropped": [t for p in pages for t in p.dropped],
        "width": pages[0].width,
        "height": pages[0].height,
        "body": body,
        "font": fonts.most_common(1)[0][0] if fonts else "",
        "header": list(dict.fromkeys(t for p in pages for t in p.header)),
        "footer": list(dict.fromkeys(t for p in pages for t in p.footer)),
        "paras": out,
        "seen": seen,
        "second": second_reader(path),
    }


def main(argv: Sequence[str]) -> int:
    import resource

    path, max_pages, megabytes, seconds = argv[0], int(argv[1]), int(argv[2]), int(argv[3])
    resource.setrlimit(resource.RLIMIT_AS, (megabytes << 20, megabytes << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 2))
    try:
        result = read(path, max_pages)
    except Refused as exc:
        result = {"error": exc.code}
    except (MemoryError, RecursionError):
        result = {"error": "limits"}
    except Exception as exc:  # any parser error: the file is broken, whatever the library says
        result = {"error": "damaged", "kind": type(exc).__name__}
    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
