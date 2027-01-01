"""WordprocessingML helpers: namespaces, style resolution, visible text, text boxes.

Shared by the ingest modules. Pure functions over lxml elements; no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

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


def qn(tag: str) -> str:
    """'w:p' -> '{namespace}p'."""
    prefix, local = tag.split(":")
    return f"{{{NS[prefix]}}}{local}"


W_P, W_R, W_T, W_TBL, W_TR, W_TC = (qn(f"w:{t}") for t in ("p", "r", "t", "tbl", "tr", "tc"))
W_SDT, W_SDTCONTENT, W_BODY = qn("w:sdt"), qn("w:sdtContent"), qn("w:body")
W_PPR, W_RPR, W_TXBX = qn("w:pPr"), qn("w:rPr"), qn("w:txbxContent")
W_SHD = qn("w:shd")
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
# Theme colours

# Names used in styles and runs, and in drawings, for the colours of a theme part. The first
# group goes through the colour mapping in the settings part.
_MAPPED = {
    "background1": "bg1", "text1": "t1", "background2": "bg2", "text2": "t2",
    "bg1": "bg1", "tx1": "t1", "bg2": "bg2", "tx2": "t2",
}  # fmt: skip
_MAP_DEFAULT = {"bg1": "light1", "t1": "dark1", "bg2": "light2", "t2": "dark2"}
_THEME_TAGS = {
    "light1": "lt1", "dark1": "dk1", "light2": "lt2", "dark2": "dk2",
    "hyperlink": "hlink", "followedHyperlink": "folHlink",
}  # fmt: skip
_SYSTEM_COLORS = {"window": "FFFFFF", "windowText": "000000"}
_HEX = re.compile(r"[0-9A-Fa-f]{6}")
LIGHT_FILL = 0xD0  # mean channel value from which white text on it cannot be read


@dataclass
class Theme:
    colors: dict[str, str] = field(default_factory=lambda: {"lt1": "FFFFFF", "dk1": "000000"})
    mapping: dict[str, str] = field(default_factory=lambda: dict(_MAP_DEFAULT))

    @classmethod
    def from_xml(cls, theme: etree._Element | None, settings: etree._Element | None) -> Theme:
        out = cls()
        scheme = next(theme.iter(qn("a:clrScheme")), None) if theme is not None else None
        for slot in scheme if scheme is not None else ():
            rgb, system = slot.find(qn("a:srgbClr")), slot.find(qn("a:sysClr"))
            value = rgb.get("val") if rgb is not None else None
            if system is not None:
                value = _SYSTEM_COLORS.get(system.get("val", ""), system.get("lastClr"))
            if value and _HEX.fullmatch(value):
                out.colors[local(slot.tag)] = value
        mapping = settings.find(qn("w:clrSchemeMapping")) if settings is not None else None
        for name in _MAP_DEFAULT if mapping is not None else ():
            out.mapping[name] = mapping.get(qn(f"w:{name}")) or out.mapping[name]
        return out

    def resolve(self, name: str, tint: str | None = None, shade: str | None = None) -> str | None:
        """The colour as six hex digits; None when the file does not say what it is."""
        name = self.mapping[_MAPPED[name]] if name in _MAPPED else name
        color = self.colors.get(_THEME_TAGS.get(name, name))
        if color is None:
            return None
        channels = [int(color[i : i + 2], 16) for i in (0, 2, 4)]
        if shade:
            channels = [round(c * _share(shade)) for c in channels]
        if tint:
            channels = [round(255 - (255 - c) * _share(tint)) for c in channels]
        return "".join(f"{c:02X}" for c in channels)


def _share(value: str) -> float:
    return int(value, 16) / 255 if re.fullmatch(r"[0-9A-Fa-f]{1,2}", value) else 1.0


# ---------------------------------------------------------------------------
# Styles


@dataclass
class RunProps:
    bold: bool = False
    vanish: bool = False
    color: str | None = None
    size_half_points: int | None = None
    theme: tuple[str, str | None, str | None] | None = None  # name, tint, shade
    theme_white: bool = False  # the theme makes the text white and nothing dark is behind it

    def merged(self, rpr: etree._Element | None) -> RunProps:
        if rpr is None:
            return self
        out = replace(self)
        if (b := on(rpr.find(qn("w:b")))) is not None:
            out.bold = b
        if (v := on(rpr.find(qn("w:vanish")))) is not None:
            out.vanish = v
        color = rpr.find(qn("w:color"))
        if color is not None and color.get(W_VAL):
            out.color, out.theme = color.get(W_VAL), None
        if color is not None and (name := color.get(qn("w:themeColor"))):
            out.theme = (name, color.get(qn("w:themeTint")), color.get(qn("w:themeShade")))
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
    fills: list[etree._Element] = field(default_factory=list)  # every w:shd of a table style


_HEADING_NAME = re.compile(r"^(heading \d|title|subtitle)$", re.I)


@dataclass
class StyleSheet:
    styles: dict[str, Style] = field(default_factory=dict)
    defaults: RunProps = field(default_factory=RunProps)
    default_paragraph: str | None = None
    theme: Theme = field(default_factory=Theme)

    @classmethod
    def from_xml(cls, root: etree._Element | None, theme: Theme | None = None) -> StyleSheet:
        sheet = cls(theme=theme or Theme())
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
                fills=list(el.iter(W_SHD)) if el.get(qn("w:type")) == "table" else [],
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
        props = props.merged(direct)
        if props.theme and is_near_white(self.theme.resolve(*props.theme)):
            props = replace(props, theme_white=not self._on_dark(p_style, r_style, direct))
        return props

    # -- what is behind a run ----------------------------------------------

    def _on_dark(
        self, p_style: str | None, r_style: str | None, direct: etree._Element | None
    ) -> bool:
        """True when the nearest background is dark enough for white text. Without direct
        formatting only the styles are known."""
        return next((d for d in self._behind(p_style, r_style, direct) if d is not None), False)

    def _behind(
        self, p_style: str | None, r_style: str | None, direct: etree._Element | None
    ) -> Iterator[bool | None]:
        """Backgrounds from the run outwards: True dark, False light, None nothing drawn."""
        p_chain = self.chain(p_style or self.default_paragraph)
        for rpr in (direct, *(s.rpr for s in self.chain(r_style)), *(s.rpr for s in p_chain)):
            if rpr is not None:
                mark = rpr.find(qn("w:highlight"))
                if mark is not None and mark.get(W_VAL) != "none":
                    yield mark.get(W_VAL) != "white"
                yield self._shading(rpr.find(W_SHD))
        styled = [self._shading(s.ppr.find(W_SHD)) for s in p_chain if s.ppr is not None]
        own_paragraph = True
        for el in direct.iterancestors() if direct is not None else ():
            if el.tag == W_P:
                yield self._shading(el.find(f"{W_PPR}/{W_SHD}"))
                if own_paragraph:
                    yield from styled
                    own_paragraph = False
            elif el.tag == W_TC:
                yield self._shading(el.find(f"{qn('w:tcPr')}/{W_SHD}"))
            elif el.tag == W_TBL:
                yield self._shading(el.find(f"{qn('w:tblPr')}/{W_SHD}"))
                named = el.find(f"{qn('w:tblPr')}/{qn('w:tblStyle')}")
                table = self.chain(named.get(W_VAL) if named is not None else None)
                # Which cells a table style colours is not worked out: one dark one is enough.
                yield any(self._shading(shd) for s in table for shd in s.fills) or None
            elif el.tag == qn("wps:wsp"):
                yield self._shape_fill(el)
            elif isinstance(el.tag, str) and el.tag.startswith(f"{{{NS['v']}}}"):
                yield self._vml_fill(el)
        if direct is None:
            yield from styled

    def _dark(self, color: str | None) -> bool:
        """A colour that cannot be read counts as dark, so that no visible text is lost."""
        if not color or not _HEX.fullmatch(color):
            return True
        return sum(int(color[i : i + 2], 16) for i in (0, 2, 4)) / 3 < LIGHT_FILL

    def _shading(self, shd: etree._Element | None) -> bool | None:
        if shd is None or shd.get(W_VAL) == "nil":
            return None
        if shd.get(W_VAL, "clear") != "clear":
            if shd.get(W_VAL) != "solid":
                return True  # a pattern
            plain, theme = "color", "themeColor"
        else:
            plain, theme = "fill", "themeFill"
        if name := shd.get(qn(f"w:{theme}")):
            tint, shade = (shd.get(qn(f"w:{theme}{kind}")) for kind in ("Tint", "Shade"))
            return self._dark(self.theme.resolve(name, tint, shade))
        value = shd.get(qn(f"w:{plain}"), "auto")
        if value == "auto":
            return None if plain == "fill" else True
        return self._dark(value)

    def _shape_fill(self, shape: etree._Element) -> bool | None:
        props, style = shape.find(qn("wps:spPr")), shape.find(qn("wps:style"))
        for el in props if props is not None else ():
            kind = local(el.tag)
            if kind == "noFill":
                return None
            if kind == "solidFill":
                return self._drawing_color(el)
            if kind in ("gradFill", "blipFill", "pattFill", "grpFill"):
                return True
        ref = style.find(qn("a:fillRef")) if style is not None else None
        return self._drawing_color(ref) if ref is not None and ref.get("idx") != "0" else None

    def _drawing_color(self, holder: etree._Element) -> bool:
        rgb, scheme = holder.find(qn("a:srgbClr")), holder.find(qn("a:schemeClr"))
        if scheme is not None and len(scheme) == 0:
            return self._dark(self.theme.resolve(scheme.get("val", "")))
        return self._dark(rgb.get("val") if rgb is not None else None)

    def _vml_fill(self, shape: etree._Element) -> bool | None:
        color = shape.get("fillcolor")
        if not color or shape.get("filled", "t").lower() in ("f", "false"):
            return None
        found = re.match(r"\s*#([0-9A-Fa-f]{6})", color)
        return color.split()[0].lower() not in ("white", "window") and self._dark(
            found.group(1) if found else None
        )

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
    """All RGB channels at least 0xF0 (R40). 'auto' is not white."""
    if not color or not _HEX.fullmatch(color):
        return False
    return all(int(color[i : i + 2], 16) >= 0xF0 for i in (0, 2, 4))


def run_hidden(props: RunProps) -> bool:
    if props.vanish or is_near_white(props.color) or props.theme_white:
        return True
    return props.size_half_points is not None and props.size_half_points < 8  # under 4 pt


# What a mc:Choice may ask for: the parts of the format that Word 2010 and later draw. Word shows
# the mc:Fallback for anything else.
_MS = "http://schemas.microsoft.com/office"
_SUPPORTED = {
    NS["wps"],
    NS["wpg"],
    f"{_MS}/word/2010/wordml",  # w14
    f"{_MS}/word/2010/wordprocessingDrawing",  # wp14
    f"{_MS}/word/2010/wordprocessingCanvas",
    f"{_MS}/word/2010/wordprocessingInk",
    f"{_MS}/word/2012/wordml",  # w15
    f"{_MS}/word/2012/wordprocessingDrawing",
    f"{_MS}/word/2015/wordml/symex",  # w16se, emoji
    f"{_MS}/drawing/2010/main",  # a14
    f"{_MS}/drawing/2014/chartex",
    f"{_MS}/drawing/2015/9/8/chartex",
    f"{_MS}/drawing/2016/ink",
    f"{_MS}/drawing/2017/model3d",
}


def shown_branch(alt: etree._Element) -> etree._Element | None:
    """The branch of a mc:AlternateContent that Word shows: the first mc:Choice whose
    namespaces it knows, else the mc:Fallback."""
    for choice in alt.findall(MC_CHOICE):
        needed = choice.get("Requires", "").split()
        if needed and all(choice.nsmap.get(prefix) in _SUPPORTED for prefix in needed):
            return choice
    return alt.find(MC_FALLBACK)


def _not_shown(el: etree._Element, stop: etree._Element) -> bool:
    """True inside a branch that Word does not show, below `stop`."""
    child, node = el, el.getparent()
    while node is not None and child is not stop:
        if node.tag == MC_ALT and shown_branch(node) is not child:
            return True
        child, node = node, node.getparent()
    return False


def _alternates(p: etree._Element) -> Iterator[tuple[etree._Element, etree._Element | None]]:
    """Each mc:AlternateContent of the paragraph itself, with the branch that is shown."""
    for alt in p.iter(MC_ALT):
        if _owner_paragraph(alt) is p:
            yield alt, shown_branch(alt)


def _all_text(el: etree._Element) -> str:
    return "".join(t.text or "" for t in el.iter(W_T))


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
            if tag == MC_ALT:
                branch = shown_branch(child)
                if branch is not None:
                    visit(branch)
                continue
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
    for alt, branch in _alternates(p):
        shown = _all_text(branch) if branch is not None else ""
        for choice in alt.findall(MC_CHOICE):
            text = _all_text(choice)
            if choice is not branch and text.strip() and text != shown:
                result.hidden_chars += len(text)
                result.hidden_runs += 1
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


def _in_dead_choice(el: etree._Element, p: etree._Element) -> bool:
    """True inside a mc:Choice that Word does not show. The mc:Fallback next to a shown one is
    not dead: it is the second copy, edited together with the first."""
    node = el.getparent()
    while node is not None and node is not p:
        if node.tag == MC_CHOICE and shown_branch(node.getparent()) is not node:
            return True
        node = node.getparent()
    return False


_GROUP_TAGS = {qn("wpg:wgp"), qn("v:group")}


def text_boxes(p: etree._Element) -> list[TextBox]:
    """Logical text boxes anchored in paragraph `p`, in document order.

    The `mc:Choice` (DrawingML) and `mc:Fallback` (VML) copies of one box are linked as one
    logical box. Boxes inside text boxes belong to the inner paragraphs, not to `p`. A
    `mc:Choice` that Word does not show is left out.
    """
    contents = [t for t in p.iter(W_TXBX) if _owner_paragraph(t) is p and not _in_dead_choice(t, p)]
    # Keyed by the element itself: lxml gives a freed element's id() to the next one.
    groups: dict[etree._Element, dict[str, list[etree._Element]]] = {}
    for t in contents:
        alt = _nearest(t, {MC_ALT}, p)
        key = alt if alt is not None else t
        if key not in groups:
            groups[key] = {"choice": [], "fallback": []}
        branch = _nearest(t, {MC_CHOICE, MC_FALLBACK}, p) if alt is not None else None
        side = "fallback" if branch is not None and branch.tag == MC_FALLBACK else "choice"
        groups[key][side].append(t)
    boxes: list[TextBox] = []
    for group in groups.values():
        choice, fallback = group["choice"], group["fallback"]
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
        if _not_shown(el, p):
            continue  # the other copy of something judged in the branch that is shown
        if next(el.iter(W_TXBX), None) is None:
            return True
    # The writer edits text in every mc:Choice and in no mc:Fallback. Where the reader sees
    # something else, nothing may be edited.
    for alt, shown in _alternates(p):
        for branch in alt:
            if (branch.tag == MC_CHOICE) != (branch is shown) and any(
                _owner_paragraph(r) is p and run_text(r) for r in branch.iter(W_R)
            ):
                return True
    return False
