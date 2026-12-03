"""WordprocessingML helpers: namespaces, style resolution, visible text, text boxes.

Shared by the ingest modules. Pure functions over lxml elements; no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from lxml import etree

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "wpg": "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup",
    "v": "urn:schemas-microsoft-com:vml",
    "o": "urn:schemas-microsoft-com:office:office",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
    "xml": "http://www.w3.org/XML/1998/namespace",
}

REL_BASE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"


def qn(tag: str) -> str:
    """'w:p' -> '{namespace}p'."""
    prefix, local = tag.split(":")
    return f"{{{NS[prefix]}}}{local}"


W_P, W_R, W_T, W_TBL, W_TR, W_TC = (qn(f"w:{t}") for t in ("p", "r", "t", "tbl", "tr", "tc"))
W_SDT, W_SDTCONTENT, W_BODY = qn("w:sdt"), qn("w:sdtContent"), qn("w:body")
W_PPR, W_RPR, W_TXBX = qn("w:pPr"), qn("w:rPr"), qn("w:txbxContent")
W_HYPERLINK, W_CUSTOMXML = qn("w:hyperlink"), qn("w:customXml")
MC_ALT, MC_CHOICE, MC_FALLBACK = qn("mc:AlternateContent"), qn("mc:Choice"), qn("mc:Fallback")
W_VAL = qn("w:val")
XML_SPACE = qn("xml:space")

FALSE_VALUES = {"0", "false", "off", "none"}


def local(tag: object) -> str:
    return etree.QName(tag).localname if isinstance(tag, str) else ""


def on(el: etree._Element | None) -> bool | None:
    """Value of an on/off property element: None when absent."""
    if el is None:
        return None
    return el.get(W_VAL, "true").lower() not in FALSE_VALUES


# ---------------------------------------------------------------------------
# Styles


@dataclass
class RunProps:
    bold: bool = False
    vanish: bool = False
    color: str | None = None
    size_half_points: int | None = None

    def merged(self, rpr: etree._Element | None) -> RunProps:
        if rpr is None:
            return self
        out = RunProps(self.bold, self.vanish, self.color, self.size_half_points)
        if (b := on(rpr.find(qn("w:b")))) is not None:
            out.bold = b
        if (v := on(rpr.find(qn("w:vanish")))) is not None:
            out.vanish = v
        color = rpr.find(qn("w:color"))
        if color is not None and color.get(W_VAL):
            out.color = color.get(W_VAL)
        size = rpr.find(qn("w:sz"))
        if size is not None and (size.get(W_VAL) or "").isdigit():
            out.size_half_points = int(size.get(W_VAL))
        return out


@dataclass
class Style:
    style_id: str
    name: str
    type: str
    based_on: str | None
    ppr: etree._Element | None
    rpr: etree._Element | None


_HEADING_NAME = re.compile(r"^(heading \d|title|subtitle)$", re.I)


@dataclass
class StyleSheet:
    styles: dict[str, Style] = field(default_factory=dict)
    defaults: RunProps = field(default_factory=RunProps)
    default_paragraph: str | None = None

    @classmethod
    def from_xml(cls, root: etree._Element | None) -> StyleSheet:
        sheet = cls()
        if root is None:
            return sheet
        rpr_default = root.find(f"{qn('w:docDefaults')}/{qn('w:rPrDefault')}/{W_RPR}")
        sheet.defaults = RunProps().merged(rpr_default)
        for el in root.findall(qn("w:style")):
            sid = el.get(qn("w:styleId"), "")
            name_el, based = el.find(qn("w:name")), el.find(qn("w:basedOn"))
            style = Style(
                style_id=sid,
                name=name_el.get(W_VAL, sid) if name_el is not None else sid,
                type=el.get(qn("w:type"), ""),
                based_on=based.get(W_VAL) if based is not None else None,
                ppr=el.find(W_PPR),
                rpr=el.find(W_RPR),
            )
            sheet.styles[sid] = style
            if style.type == "paragraph" and el.get(qn("w:default")) in ("1", "true"):
                sheet.default_paragraph = sid
        return sheet

    def chain(self, style_id: str | None) -> list[Style]:
        """The style and its basedOn ancestors, nearest first."""
        out: list[Style] = []
        seen: set[str] = set()
        while style_id and style_id in self.styles and style_id not in seen:
            seen.add(style_id)
            out.append(self.styles[style_id])
            style_id = self.styles[style_id].based_on
        return out

    def name(self, style_id: str | None) -> str:
        if style_id and style_id in self.styles:
            return self.styles[style_id].name
        return style_id or ""

    def run_props(
        self, p_style: str | None, r_style: str | None, direct: etree._Element | None
    ) -> RunProps:
        props = self.defaults
        for style in reversed(self.chain(p_style or self.default_paragraph)):
            props = props.merged(style.rpr)
        for style in reversed(self.chain(r_style)):
            props = props.merged(style.rpr)
        return props.merged(direct)

    def numbering(self, p_style: str | None) -> tuple[str, str] | None:
        for style in self.chain(p_style):
            if style.ppr is not None and (num := style.ppr.find(qn("w:numPr"))) is not None:
                return _num_pair(num)
        return None

    def is_heading(self, p_style: str | None) -> bool:
        for style in self.chain(p_style):
            if _HEADING_NAME.match(style.name):
                return True
            if style.ppr is not None:
                lvl = style.ppr.find(qn("w:outlineLvl"))
                value = lvl.get(W_VAL) if lvl is not None else None
                if value and value.isdigit() and int(value) < 9:
                    return True
        return False

    def is_title(self, p_style: str | None) -> bool:
        return any(s.name.lower() == "title" for s in self.chain(p_style))


def _num_pair(num_pr: etree._Element) -> tuple[str, str] | None:
    num_id = num_pr.find(qn("w:numId"))
    ilvl = num_pr.find(qn("w:ilvl"))
    if num_id is None:
        return None
    nid = num_id.get(W_VAL, "0")
    if nid == "0":
        return None
    return nid, ilvl.get(W_VAL, "0") if ilvl is not None else "0"


def paragraph_style(p: etree._Element) -> str | None:
    ps = p.find(f"{W_PPR}/{qn('w:pStyle')}")
    return ps.get(W_VAL) if ps is not None else None


def paragraph_numbering(p: etree._Element, styles: StyleSheet) -> tuple[str, str] | None:
    num = p.find(f"{W_PPR}/{qn('w:numPr')}")
    if num is not None:
        return _num_pair(num)
    return styles.numbering(paragraph_style(p))


# ---------------------------------------------------------------------------
# Hidden text and visible text


def is_near_white(color: str | None) -> bool:
    """All RGB channels at least 0xF0 (R40). 'auto' and theme-only colours are not white."""
    if not color or not re.fullmatch(r"[0-9A-Fa-f]{6}", color):
        return False
    return all(int(color[i : i + 2], 16) >= 0xF0 for i in (0, 2, 4))


def run_hidden(props: RunProps) -> bool:
    if props.vanish or is_near_white(props.color):
        return True
    return props.size_half_points is not None and props.size_half_points < 8  # under 4 pt


# Subtrees that never contribute visible paragraph text.
_SKIP = {
    W_PPR,
    W_RPR,
    W_TXBX,
    MC_FALLBACK,
    qn("w:del"),
    qn("w:moveFrom"),
    qn("w:instrText"),
    qn("w:delText"),
    qn("w:commentReference"),
    qn("w:footnoteReference"),
    qn("w:endnoteReference"),
}


@dataclass
class TextResult:
    text: str = ""
    hidden_chars: int = 0
    hidden_runs: int = 0
    bold_chars: int = 0
    visible_chars: int = 0


def run_text(r: etree._Element) -> str:
    parts: list[str] = []
    for child in r:
        tag = child.tag
        if tag == W_T:
            parts.append(child.text or "")
        elif tag == qn("w:tab"):
            parts.append("\t")
        elif tag in (qn("w:br"), qn("w:cr")):
            parts.append("\n")
        elif tag == qn("w:noBreakHyphen"):
            parts.append("-")
    return "".join(parts)


def paragraph_text(p: etree._Element, styles: StyleSheet) -> TextResult:
    """Visible text of one paragraph, excluding text boxes, deletions and hidden runs."""
    result = TextResult()
    p_style = paragraph_style(p)
    parts: list[str] = []

    def visit(el: etree._Element) -> None:
        for child in el:
            tag = child.tag
            if not isinstance(tag, str) or tag in _SKIP:
                continue
            if tag == W_R:
                text = run_text(child)
                if not text:
                    # A run can still hold a text box or other content to skip.
                    continue
                rstyle = child.find(f"{W_RPR}/{qn('w:rStyle')}")
                props = styles.run_props(
                    p_style, rstyle.get(W_VAL) if rstyle is not None else None, child.find(W_RPR)
                )
                if run_hidden(props):
                    result.hidden_chars += len(text)
                    result.hidden_runs += 1
                    continue
                parts.append(text)
                stripped = len(text.strip())
                result.visible_chars += stripped
                if props.bold:
                    result.bold_chars += stripped
            elif tag == W_P:
                continue  # nested paragraphs belong to their own region
            else:
                visit(child)

    visit(p)
    result.text = "".join(parts)
    return result


# ---------------------------------------------------------------------------
# Text boxes


@dataclass
class TextBox:
    primary: etree._Element  # w:txbxContent
    fallback: etree._Element | None
    grouped: bool  # inside a group shape -> locked


def _nearest(el: etree._Element, tags: set[str], stop: etree._Element) -> etree._Element | None:
    node = el.getparent()
    while node is not None and node is not stop:
        if node.tag in tags:
            return node
        node = node.getparent()
    return None


def _owner_paragraph(el: etree._Element) -> etree._Element | None:
    node = el.getparent()
    while node is not None:
        if node.tag == W_P:
            return node
        node = node.getparent()
    return None


_GROUP_TAGS = {qn("wpg:wgp"), qn("v:group")}


def text_boxes(p: etree._Element) -> list[TextBox]:
    """Logical text boxes anchored in paragraph `p`, in document order.

    The `mc:Choice` (DrawingML) and `mc:Fallback` (VML) copies of one box are linked as one
    logical box. Boxes inside text boxes belong to the inner paragraphs, not to `p`.
    """
    contents = [t for t in p.iter(W_TXBX) if _owner_paragraph(t) is p]
    groups: dict[int, dict[str, list[etree._Element]]] = {}
    order: list[int] = []
    for t in contents:
        alt = _nearest(t, {MC_ALT}, p)
        key = id(alt) if alt is not None else id(t)
        if key not in groups:
            groups[key] = {"choice": [], "fallback": []}
            order.append(key)
        branch = _nearest(t, {MC_CHOICE, MC_FALLBACK}, p) if alt is not None else None
        side = "fallback" if branch is not None and branch.tag == MC_FALLBACK else "choice"
        groups[key][side].append(t)
    boxes: list[TextBox] = []
    for key in order:
        choice, fallback = groups[key]["choice"], groups[key]["fallback"]
        primaries = choice or fallback
        twins = fallback if choice else []
        for i, primary in enumerate(primaries):
            twin = twins[i] if i < len(twins) else None
            grouped = _nearest(primary, _GROUP_TAGS, p) is not None
            boxes.append(TextBox(primary=primary, fallback=twin, grouped=grouped))
    return boxes


_NON_TEXTBOX_GRAPHICS = {qn("w:drawing"), qn("w:pict"), qn("w:object")}


def has_locked_content(p: etree._Element) -> bool:
    """Fields, images, charts or SmartArt in the paragraph itself (PLAN 6.4 locked)."""
    for el in p.iter(qn("w:fldSimple"), qn("w:fldChar")):
        if _owner_paragraph(el) is p:
            return True
    for el in p.iter(*_NON_TEXTBOX_GRAPHICS):
        if _owner_paragraph(el) is not p:
            continue
        if _nearest(el, {MC_FALLBACK}, p) is not None:
            continue  # the fallback copy of something already judged via mc:Choice
        if next(el.iter(W_TXBX), None) is None:
            return True
    return False
