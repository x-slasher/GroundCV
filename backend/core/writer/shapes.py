"""CVs in which every line is a text box at a fixed place on the page (Stage 18).

Nothing flows there, so a new line needs room of its own: it is a copy of the shape before it,
and the shapes under it move down by its height, as text would. A dropped line does the opposite.
All sizes are in points from the top left corner of the page."""

from __future__ import annotations

import copy
import re
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field

from lxml import etree

from core.docx_package import MAIN_PART
from core.ingest.ooxml import (
    MC_ALT,
    MC_FALLBACK,
    W_BODY,
    W_P,
    W_PPR,
    W_RPR,
    W_T,
    W_TXBX,
    W_VAL,
    StyleSheet,
    paragraph_style,
    paragraph_text,
    qn,
)
from core.ingest.region_map import RegionMap

EMU_PER_PT = 12700
CHAR_WIDTH = 0.52  # of the font size; a little more than the average of proportional fonts
LINE_HEIGHT = 1.25  # of the font size
DEFAULT_INSETS = (7.2, 7.2)  # left and right, when the shape does not say
MARGIN_PT = (18.0, 50.0)  # least and most room kept free at the bottom of the page
TOUCH_PT = 2.0  # an overlap up to this size does not count
WP_ANCHOR, WP_EXTENT = qn("wp:anchor"), qn("wp:extent")
WPS = "{http://schemas.microsoft.com/office/word/2010/wordprocessingShape}"
W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"
_MARGIN_TOP = re.compile(r"(margin-top:\s*)(-?[\d.]+)(pt|in|px)?", re.I)
_HEIGHT = re.compile(r"((?:^|;)\s*height:\s*)([\d.]+)(pt|in|px)?", re.I)
_UNIT = {"pt": 1.0, "in": 72.0, "px": 0.75, "": 0.75}

Fill = Callable[[etree._Element, str], etree._Element]

NO_ROOM = "there is no room left on the page"
NO_POSITION = "I can't read the exact position of every part of the page"
OVERLAP = "something else on the page would overlap"
CONTINUED = "the text before it goes on in the next line of the design"
OUTSIDE = "some of the text lies outside the shapes"
NO_BULLET = "there is no bullet to copy under that job"


class ShapeProblem(Exception):
    """The page cannot take this change; the text says why, for the user."""


@dataclass(eq=False)
class Shape:
    node: etree._Element  # mc:AlternateContent or w:drawing: all of it is copied or removed
    anchor: etree._Element
    vml: etree._Element | None  # the old copy of the shape, when there is one
    page: int
    x: float
    y: float
    w: float
    h: float
    text: str = ""
    paragraphs: int = 0
    edited: bool = False
    old_text: str = ""  # before an edit in place
    before: tuple[float, float, float, float] | None = None  # x, y, w, h; None for a new shape

    def __post_init__(self) -> None:
        if self.before is None and not self.edited:
            self.before = (self.x, self.y, self.w, self.h)
            self.old_text = self.text

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def shift(self) -> float:
        return self.y - self.before[1] if self.before else 0.0

    @property
    def fallback_y(self) -> float:
        """Where the old copy says it is."""
        if self.vml is None:
            return self.y
        found = _MARGIN_TOP.search(self.vml.get("style") or "")
        return _points(found) if found else float("nan")


@dataclass
class Shapes:
    items: list[Shape] = field(default_factory=list)
    page_height: float = 0.0
    problem: str = ""  # why no line can be added or taken out; "" when it is safe
    removed: list[Shape] = field(default_factory=list)
    changed: bool = False  # a shape was added, removed or moved

    def of(self, p: etree._Element) -> Shape | None:
        """The shape that holds paragraph `p`."""
        node = p
        while node is not None:
            for shape in self.items:
                if shape.node is node:
                    return shape
            node = node.getparent()
        return None


def _points(found: re.Match[str]) -> float:
    return float(found.group(2)) * _UNIT[(found.group(3) or "").lower()]


def _above(el: etree._Element, tag: str) -> etree._Element | None:
    node = el.getparent()
    while node is not None and node.tag != tag:
        node = node.getparent()
    return node


def _number(value: str | None) -> float | None:
    try:
        return int(value or "") / EMU_PER_PT
    except ValueError:
        return None


def _position(anchor: etree._Element, tag: str, margin: float) -> float | None:
    """The distance from the page's edge, when the file states it relative to page or margin."""
    el = anchor.find(qn(tag))
    if el is None:
        return None
    offset = _number(el.findtext(qn("wp:posOffset")))
    base = {"page": 0.0, "margin": margin}.get(el.get("relativeFrom", ""))
    return None if offset is None or base is None else base + offset


def _page_layout(body: etree._Element) -> tuple[float, float, float] | None:
    """Page height, top margin and left margin; None when pages differ or say nothing."""
    found = set()
    for sect in body.iter(qn("w:sectPr")):
        size, margin = sect.find(qn("w:pgSz")), sect.find(qn("w:pgMar"))
        if size is None or margin is None:
            continue
        try:
            found.add(
                (
                    int(size.get(qn("w:h"))) / 20,
                    int(margin.get(qn("w:top"))) / 20,
                    int(margin.get(qn("w:left"))) / 20,
                )
            )
        except (TypeError, ValueError):
            return None
    return found.pop() if len(found) == 1 else None


def _vml_shape(node: etree._Element) -> etree._Element | None:
    """The placed VML element in the fallback copy of `node`."""
    fallback = next(iter(node.iter(MC_FALLBACK)), None)
    pict = next(iter(fallback.iter(qn("w:pict"))), None) if fallback is not None else None
    if pict is None:
        return None
    return next((el for el in pict if el.get("style") and "position" in el.get("style", "")), None)


def _pages(body: etree._Element) -> dict[etree._Element, int]:
    """The page of every block of the body, counted from the breaks written in the file."""
    page, out = 0, {}
    for block in body:
        ppr = block.find(W_PPR)
        if ppr is not None and ppr.find(qn("w:pageBreakBefore")) is not None and len(out):
            page += 1
        out[block] = page
        page += sum(1 for br in block.iter(qn("w:br")) if br.get(qn("w:type")) == "page")
        sect = ppr.find(qn("w:sectPr")) if ppr is not None else None
        if sect is not None:
            kind = sect.find(qn("w:type"))
            page += 0 if kind is not None and kind.get(W_VAL) == "continuous" else 1
    return out


def read_shapes(rmap: RegionMap) -> Shapes:
    """Every placed shape of the main part. `problem` is set when something on the page has no
    position that can be read: a change could then cover it without anyone noticing."""
    body = rmap.pkg.xml(MAIN_PART).getroot().find(W_BODY)
    out = Shapes()
    layout = _page_layout(body) if body is not None else None
    if body is None or layout is None:
        out.problem = NO_POSITION
        return out
    out.page_height, top, left = layout
    pages = _pages(body)
    for anchor in body.iter(WP_ANCHOR):
        if _above(anchor, MC_FALLBACK) is not None or _above(anchor, W_TXBX) is not None:
            continue
        drawing = anchor.getparent()
        alternate = _above(anchor, MC_ALT)
        node = alternate if alternate is not None else drawing
        block = node
        while block.getparent() is not body:
            block = block.getparent()
        extent = anchor.find(WP_EXTENT)
        x = _position(anchor, "wp:positionH", left)
        y = _position(anchor, "wp:positionV", top)
        w = _number(extent.get("cx")) if extent is not None else None
        h = _number(extent.get("cy")) if extent is not None else None
        if x is None or y is None or w is None or h is None:
            out.problem = NO_POSITION
            continue
        paragraphs = [
            p for box in anchor.iter(W_TXBX) for p in box.iter(W_P)
            if paragraph_text(p, rmap.styles).text.strip()
        ]  # fmt: skip
        shape = Shape(
            node, anchor, _vml_shape(node), pages[block], x, y, w, h,
            " ".join(paragraph_text(p, rmap.styles).text for p in paragraphs), len(paragraphs),
        )  # fmt: skip
        has_old_copy = next(iter(node.iter(qn("w:pict"))), None) is not None
        if has_old_copy and (shape.vml is None or shape.fallback_y != shape.fallback_y):
            out.problem = NO_POSITION
        out.items.append(shape)
    placed = {id(s.anchor) for s in out.items}
    for region in rmap.regions:
        if region.part != MAIN_PART or not region.text.strip():
            continue
        if region.region not in ("text_box", "locked") or not region.textbox:
            out.problem = out.problem or OUTSIDE
        else:
            anchor = _above(rmap.resolve(region.address), WP_ANCHOR)
            if anchor is None or id(anchor) not in placed:
                out.problem = NO_POSITION
    if next(iter(body.iter(qn("wp:inline"))), None) is not None:
        out.problem = out.problem or OUTSIDE
    return out


# ---------------------------------------------------------------------------
# Moving


def _move(shape: Shape, delta: float) -> None:
    offset = shape.anchor.find(qn("wp:positionV")).find(qn("wp:posOffset"))
    offset.text = str(int(offset.text) + round(delta * EMU_PER_PT))
    if shape.vml is not None:
        _restyle(shape.vml, _MARGIN_TOP, shape.fallback_y + delta)
    # Text wraps around a shape, and here only empty paragraphs do. Moving the shape would push
    # them, up to a new page.
    for name in ("wrapSquare", "wrapTight", "wrapThrough", "wrapTopAndBottom"):
        for wrap in shape.anchor.findall(qn(f"wp:{name}")):
            shape.anchor.replace(wrap, etree.Element(qn("wp:wrapNone")))
    shape.y += delta


def _restyle(vml: etree._Element, pattern: re.Pattern[str], points: float) -> None:
    style = vml.get("style") or ""
    vml.set("style", pattern.sub(lambda m: f"{m.group(1)}{points:.1f}pt", style, count=1))


def _side_by_side(a: Shape, b: Shape) -> bool:
    """True when neither is above or below the other: their widths do not overlap."""
    return min(a.right, b.right) - max(a.x, b.x) <= TOUCH_PT


def _under(shapes: Shapes, line: Shape) -> list[Shape]:
    """The shapes that follow `line` in its column, and all that lies under those."""
    found: list[Shape] = []
    todo = [line]
    while todo:
        top = todo.pop()
        # Boxes are often higher than their text, so "under" is judged by where they start.
        start = top.y + (min(top.h, 12.0) / 2 if top is line else 0.0)
        for other in shapes.items:
            if (
                other is not line
                and other not in found
                and other.page == line.page
                and other.y > start
                and not _side_by_side(top, other)
            ):
                found.append(other)
                todo.append(other)
    return found


def _gap(shapes: Shapes, line: Shape, under: list[Shape]) -> float:
    """The room between a bullet and the next one (negative when the boxes overlap)."""
    column = [
        s for s in shapes.items
        if s is not line and s.page == line.page and s.text and abs(s.x - line.x) <= TOUCH_PT
    ]  # fmt: skip
    above = max((s for s in column if s.y < line.y), key=lambda s: s.y, default=None)
    below = min((s for s in under if s in column), key=lambda s: s.y, default=None)
    gaps = [line.y - above.bottom] if above is not None else []
    gaps += [below.y - line.bottom] if below is not None else []
    # The smaller one: the other may be the space between two jobs.
    return min(gaps, default=0.0)


# ---------------------------------------------------------------------------
# Changes


def _insets(anchor: etree._Element) -> float:
    body = next(iter(anchor.iter(f"{WPS}bodyPr")), None)
    out = 0.0
    for name, default in zip(("lIns", "rIns"), DEFAULT_INSETS, strict=True):
        value = _number(body.get(name)) if body is not None else None
        out += default if value is None else value
    return out


def font_size(p: etree._Element, styles: StyleSheet) -> float:
    run = next((t.getparent() for t in p.iter(W_T)), None)
    direct = run.find(W_RPR) if run is not None else None
    half = styles.run_props(paragraph_style(p), None, direct).size_half_points
    return (half or 20) / 2  # 10 points is what Word uses when nothing is said


def _line_count(text: str, width: float, size: float) -> int:
    return len(textwrap.wrap(text, max(8, int(width / (size * CHAR_WIDTH))))) or 1


def _continues(shapes: Shapes, line: Shape, under: list[Shape]) -> bool:
    """The bullet's sentence goes on in the next shape: indented under it, or in lower case."""
    below = [s for s in under if s.text and s.y - line.y < 2.5 * line.h]
    if not below:
        return False
    following = min(below, key=lambda s: s.y)
    text = following.text.lstrip()
    if not text[0].isalnum():  # a bullet sign
        return False
    return following.x > line.x + 3 or text[0].islower()


def check_target(shapes: Shapes, line: Shape | None, *, bullet_missing: bool = False) -> Shape:
    if shapes.problem:
        raise ShapeProblem(shapes.problem)
    if bullet_missing:
        raise ShapeProblem(NO_BULLET)
    if line is None or line.paragraphs != 1:
        raise ShapeProblem(NO_POSITION)
    body = next(iter(line.anchor.iter(f"{WPS}bodyPr")), None)
    turned = next((x for x in line.anchor.iter(qn("a:xfrm")) if x.get("rot", "0") != "0"), None)
    if turned is not None or (body is not None and body.get("vert", "horz") != "horz"):
        raise ShapeProblem(NO_POSITION)
    return line


def insert_shape(
    shapes: Shapes,
    line: Shape,
    p: etree._Element,
    fill: Fill,
    text: str,
    styles: StyleSheet,
) -> Shape:
    """A copy of `line` under it, holding `text`. `p` is the paragraph in `line`, and
    `fill(paragraph, text)` returns the paragraph for the copy."""
    under = _under(shapes, line)
    if _continues(shapes, line, under):
        raise ShapeProblem(CONTINUED)
    size = font_size(p, styles)
    width = line.w - _insets(line.anchor)
    more = _line_count(text, width, size) - _line_count(line.text, width, size)
    height = max(line.h + more * size * LINE_HEIGHT, size * LINE_HEIGHT)
    gap = _gap(shapes, line, under)

    node = copy.deepcopy(line.node)
    anchor = next(iter(node.iter(WP_ANCHOR)))
    for box in list(node.iter(W_TXBX)):
        old = next(q for q in box.iter(W_P) if any((t.text or "").strip() for t in q.iter(W_T)))
        old.getparent().replace(old, fill(old, text))
    new = Shape(
        node, anchor, _vml_shape(node), line.page, line.x, line.y, line.w, line.h, text, 1,
        edited=True,
    )  # fmt: skip
    _new_ids(new, line)
    _set_height(new, height)
    _move(new, line.h + gap)
    line.node.addnext(node)
    for other in under:
        _move(other, height + gap)
    shapes.items.insert(shapes.items.index(line) + 1, new)
    shapes.changed = True
    return new


def drop_shape(shapes: Shapes, line: Shape) -> None:
    under = _under(shapes, line)
    if _continues(shapes, line, under):
        raise ShapeProblem(CONTINUED)
    gap = _gap(shapes, line, under)
    line.node.getparent().remove(line.node)
    shapes.items.remove(line)
    shapes.removed.append(line)
    for other in under:
        _move(other, -(line.h + gap))
    shapes.changed = True


def _set_height(shape: Shape, height: float) -> None:
    emu = str(round(height * EMU_PER_PT))
    shape.anchor.find(WP_EXTENT).set("cy", emu)
    for ext in shape.anchor.iter(qn("a:ext")):
        if ext.get("cy"):
            ext.set("cy", emu)
    if shape.vml is not None:
        _restyle(shape.vml, _HEIGHT, height)
    shape.h = height


def _new_ids(new: Shape, line: Shape) -> None:
    root = line.node.getroottree()
    used = [int(el.get("id")) for el in root.iter(qn("wp:docPr")) if (el.get("id") or "").isdigit()]
    number = max(used, default=0) + 1
    for el in new.node.iter(qn("wp:docPr")):
        el.set("id", str(number))
        el.set("name", f"Text Box {number}")
    for el in new.node.iter():
        if not isinstance(el.tag, str):
            continue
        for name in list(el.attrib):
            # Word gives these to one object only, and makes new ones when it saves.
            if name.startswith(W14) or name.endswith(("}anchorId", "}editId", "}spid")):
                del el.attrib[name]
    if new.vml is not None and new.vml.get("id"):
        new.vml.set("id", f"Text Box {number}")


# ---------------------------------------------------------------------------
# The page as a whole


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return (
        min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) > TOUCH_PT
        and min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) > TOUCH_PT
    )


def _holds(panel: tuple[float, ...], inner: tuple[float, ...]) -> bool:
    return (
        panel[0] - TOUCH_PT <= inner[0]
        and panel[1] - TOUCH_PT <= inner[1]
        and panel[0] + panel[2] + TOUCH_PT >= inner[0] + inner[2]
        and panel[1] + panel[3] + TOUCH_PT >= inner[1] + inner[3]
    )


def check_page(shapes: Shapes) -> None:
    """After all changes: everything is still on the page, inside its panel, and nothing lies on
    something it did not lie on before."""
    now = {id(s): (s.x, s.y, s.w, s.h) for s in shapes.items}
    for page in {s.page for s in shapes.items}:
        here = [s for s in shapes.items if s.page == page]
        old = [s for s in here if s.before]
        first = min((s.before[1] for s in old if s.text), default=MARGIN_PT[1])  # type: ignore[index]
        limit = shapes.page_height - min(max(first, MARGIN_PT[0]), MARGIN_PT[1])
        moved = [s for s in here if s.before is None or abs(s.shift) > 0.01]
        if any(s.bottom > limit and (s.shift > 0 or s.before is None) for s in moved):
            raise ShapeProblem(NO_ROOM)
        padding = _padding(here)
        for shape in moved:
            # A new line is judged by the place of the line above it, which it copies.
            origin = shape.before or _source(here, shape)
            for other in here:
                if other is shape or not other.before:
                    continue
                was, near = _overlap(origin, other.before), now[id(other)]
                if not other.text and _holds(other.before, origin):
                    if not _holds(near, now[id(shape)]):
                        raise ShapeProblem(NO_ROOM)
                elif not was and _overlap(now[id(shape)], near):
                    depth = min(shape.bottom, other.bottom) - max(shape.y, other.y)
                    if not other.text or depth > padding + 0.5:
                        raise ShapeProblem(OVERLAP)


def _source(here: list[Shape], new: Shape) -> tuple[float, float, float, float]:
    above = [s for s in here if s.before and s.y < new.y and abs(s.x - new.x) <= TOUCH_PT]
    return max(above, key=lambda s: s.y).before  # type: ignore[return-value]


def _padding(here: list[Shape]) -> float:
    """How far the boxes of neighbouring lines overlap in this design, where they are empty."""
    most = 0.0
    rects = [s.before for s in here if s.before and s.text]
    for a in rects:
        for b in rects:
            if a[1] < b[1] and min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) > TOUCH_PT:
                depth = a[1] + a[3] - b[1]
                if depth <= min(a[3], b[3]) / 2:  # more is a real overlap, not empty room
                    most = max(most, depth)
    return most
