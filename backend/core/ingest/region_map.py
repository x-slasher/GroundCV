"""Region map: every paragraph with an address, a region type and a section (PLAN 6.2).

Walks in reading order through the body, block content controls, tables (nested), cells and
text boxes, then headers and footers. Addresses look like `body/tbl[2]/tr[3]/tc[1]/p[0]`,
`body/p[5]/txbx[0]/p[1]` (text box, DrawingML copy), `body/p[5]/txbxfb[0]/p[1]` (the VML
fallback copy of the same paragraph) and `header1/p[0]`. Every address resolves back to its
node with `resolve`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Literal

from lxml import etree

from core.docx_package import MAIN_PART, DocxPackage
from core.ingest.ooxml import (
    W_BODY,
    W_CUSTOMXML,
    W_P,
    W_PPR,
    W_SDT,
    W_SDTCONTENT,
    W_TBL,
    W_TC,
    W_TR,
    W_TXBX,
    W_VAL,
    StyleSheet,
    TextResult,
    Theme,
    has_locked_content,
    paragraph_numbering,
    paragraph_style,
    paragraph_text,
    qn,
    text_boxes,
)
from core.ingest.tables import classify, rows
from core.schemas import Numbering, Region, TableInfo

EDITABLE_RATIO_MIN = 0.30
TEXTBOX_EDITABLE_MIN_PARAGRAPHS = 3  # R21

SECTION_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "experience",
        (
            "experience",
            "employment",
            "work history",
            "career history",
            "work",
            "employment history",
        ),
    ),
    ("education", ("education", "academic", "academics", "qualifications")),
    (
        "skills",
        ("skills", "skill", "competencies", "technologies", "tools", "expertise", "tech stack"),
    ),
    ("projects", ("projects", "project", "portfolio")),
    (
        "certifications",
        ("certifications", "certification", "certificates", "licenses", "training", "courses"),
    ),
    ("summary", ("summary", "profile", "about me", "about", "objective", "overview")),
    ("contact", ("contact", "personal details", "personal information", "contact details")),
]
MAX_HEADING_WORDS = 6
SHORT_BOLD_MAX_WORDS = 5
SHORT_BOLD_MAX_CHARS = 40
BULLET_SIGN = re.compile(r"^\s*[•▪◦‣●○■□➢►✓–—\-*·]\s+")


def section_for(text: str) -> str | None:
    words = re.sub(r"[^a-z ]+", " ", text.lower()).split()
    if not words or len(words) > MAX_HEADING_WORDS:
        return None
    joined = f" {' '.join(words)} "
    for section, keywords in SECTION_KEYWORDS:
        if any(f" {k} " in joined for k in keywords):
            return section
    return None


@dataclass
class _Ctx:
    kind: str | None = None  # data_table, layout_table, text_box, locked
    table: str | None = None
    textbox: str | None = None
    textbox_paragraphs: int | None = None
    twin: str | None = None  # address of the same container in the other text box copy


@dataclass
class RegionMap:
    pkg: DocxPackage
    regions: list[Region]
    tables: list[TableInfo]
    part_keys: dict[str, str]  # address prefix -> part name
    textbox_count: int = 0
    hidden_runs: int = 0
    hidden_chars: int = 0
    styles: StyleSheet = field(default_factory=StyleSheet)
    _by_address: dict[str, Region] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._by_address = {r.address: r for r in self.regions}

    def get(self, address: str) -> Region:
        return self._by_address[address]

    def resolve(self, address: str) -> etree._Element:
        return resolve_address(self.pkg, address, self.part_keys)

    def text_at(self, address: str) -> str:
        """Visible text of the paragraph at `address`, read fresh from the XML."""
        return paragraph_text(self.resolve(address), self.styles).text

    def non_empty(self) -> list[Region]:
        return [r for r in self.regions if r.text.strip()]

    def counts(self) -> dict[str, int]:
        counter = Counter(r.region for r in self.non_empty())
        return {
            k: counter.get(k, 0)
            for k in ("body", "data_table", "layout_table", "text_box", "locked")
        }

    def sections(self) -> list[str]:
        """Sections of non-empty paragraphs outside headers and footers, in first-seen order."""
        seen: list[str] = []
        for r in self.non_empty():
            if r.part == MAIN_PART and r.section not in seen:
                seen.append(r.section)
        return seen


class _Walker:
    def __init__(self, pkg: DocxPackage, styles: StyleSheet) -> None:
        self.pkg = pkg
        self.styles = styles
        self.regions: list[Region] = []
        self.tables: list[TableInfo] = []
        self.textbox_count = 0
        self.hidden_runs = 0
        self.hidden_chars = 0
        self.section = "contact"
        self.seen_mapped = False

    # -- containers --------------------------------------------------------

    def container(self, el: etree._Element, path: str, part: str, ctx: _Ctx) -> None:
        counters: Counter[str] = Counter()
        for child in el:
            tag = child.tag
            if tag == W_P:
                name = "p"
            elif tag == W_TBL:
                name = "tbl"
            elif tag == W_SDT:
                name = "sdt"
            elif tag == W_CUSTOMXML:
                name = "customXml"
            else:
                continue
            index = counters[name]
            counters[name] += 1
            seg = f"{name}[{index}]"
            address = f"{path}/{seg}"
            twin = f"{ctx.twin}/{seg}" if ctx.twin else None
            sub = _Ctx(ctx.kind, ctx.table, ctx.textbox, ctx.textbox_paragraphs, twin)
            if name == "p":
                self.paragraph(child, address, part, sub)
            elif name == "tbl":
                self.table(child, address, part, sub)
            elif name == "sdt":
                content = child.find(W_SDTCONTENT)
                if content is not None:
                    self.container(content, address, part, sub)
            else:
                self.container(child, address, part, sub)

    def table(self, tbl: etree._Element, address: str, part: str, ctx: _Ctx) -> None:
        kind = classify(tbl, self.styles)
        trs = rows(tbl)
        header = []
        if trs:
            from core.ingest.tables import cell_text, cells

            header = [cell_text(c.element, self.styles) for c in cells(trs[0])]
        width = max((len([c for c in tr if c.tag == W_TC]) for tr in trs), default=0)
        self.tables.append(
            TableInfo(address=address, kind=kind, rows=len(trs), columns=width, header=header)
        )
        # Locked and text-box context wins over the table type (stricter rules).
        cell_kind = ctx.kind if ctx.kind in ("locked", "text_box") else kind
        for r_index, tr in enumerate(trs):
            c_index = 0
            for tc in tr:
                if tc.tag != W_TC:
                    continue
                seg = f"tr[{r_index}]/tc[{c_index}]"
                twin = f"{ctx.twin}/{seg}" if ctx.twin else None
                sub = _Ctx(cell_kind, address, ctx.textbox, ctx.textbox_paragraphs, twin)
                self.container(tc, f"{address}/{seg}", part, sub)
                c_index += 1

    # -- paragraphs --------------------------------------------------------

    def paragraph(self, p: etree._Element, address: str, part: str, ctx: _Ctx) -> None:
        result = paragraph_text(p, self.styles)
        self.hidden_runs += result.hidden_runs
        self.hidden_chars += result.hidden_chars
        text = result.text
        p_style = paragraph_style(p)
        numbering = paragraph_numbering(p, self.styles)
        is_bullet = bool(numbering) or bool(BULLET_SIGN.match(text))
        is_heading = self._is_heading(p, p_style, text, result, is_bullet)
        if ctx.kind != "locked" and part == MAIN_PART and is_heading and text.strip():
            self._update_section(text, p_style)
        locked = ctx.kind == "locked" or has_locked_content(p)
        kind = "locked" if locked else (ctx.kind or "body")
        section = self.section if part == MAIN_PART else ctx_section(part)
        self.regions.append(
            Region(
                address=address,
                part=part,
                region=kind,
                section=section,
                text=text,
                style=self.styles.name(p_style),
                numbering=Numbering(num_id=numbering[0], ilvl=numbering[1]) if numbering else None,
                is_heading=is_heading,
                is_bullet=is_bullet and not is_heading,
                table=ctx.table,
                textbox=ctx.textbox,
                textbox_paragraphs=ctx.textbox_paragraphs,
                textbox_pair=ctx.twin,
                hidden_chars=result.hidden_chars,
            )
        )
        for index, box in enumerate(text_boxes(p)):
            self.textbox_count += 1
            box_address = f"{address}/txbx[{index}]"
            twin = f"{address}/txbxfb[{index}]" if box.fallback is not None else None
            count = sum(
                1
                for bp in box.primary
                if bp.tag == W_P and paragraph_text(bp, self.styles).text.strip()
            )
            kind = "locked" if box.grouped or ctx.kind == "locked" else "text_box"
            sub = _Ctx(kind, None, box_address, count, twin)
            self.container(box.primary, box_address, part, sub)

    def _is_heading(
        self, p: etree._Element, p_style: str | None, text: str, result: TextResult, is_bullet: bool
    ) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        if self.styles.is_heading(p_style):
            return True
        lvl = p.find(f"{W_PPR}/{qn('w:outlineLvl')}")
        if lvl is not None and (lvl.get(W_VAL) or "9").isdigit() and int(lvl.get(W_VAL)) < 9:
            return True
        if is_bullet:
            return False
        words = stripped.split()
        short = len(words) <= SHORT_BOLD_MAX_WORDS and len(stripped) <= SHORT_BOLD_MAX_CHARS
        bold = result.visible_chars > 0 and result.bold_chars == result.visible_chars
        if not (short and bold):
            return False
        letters = [c for c in stripped if c.isalpha()]
        all_caps = bool(letters) and all(c.isupper() for c in letters)
        return all_caps or section_for(stripped) is not None

    def _update_section(self, text: str, p_style: str | None) -> None:
        mapped = section_for(text)
        if mapped:
            self.section = mapped
            self.seen_mapped = True
        elif self.styles.is_title(p_style):
            self.section = "contact"  # the name line belongs with the contact details
        elif not self.seen_mapped:
            pass  # an unnamed heading before the first section (usually the name) stays in contact
        else:
            self.section = "other"


def ctx_section(part: str) -> str:
    return "contact" if PurePosixPath(part).stem.startswith("header") else "other"


def _part_key(part: str) -> str:
    return "body" if part == MAIN_PART else PurePosixPath(part).stem


def _related_root(pkg: DocxPackage, kind: str) -> etree._Element | None:
    part = next(iter(pkg.related_parts(kind)), None)
    return pkg.xml(part).getroot() if part else None


def build_region_map(pkg: DocxPackage) -> RegionMap:
    styles_part = "word/styles.xml"
    styles = StyleSheet.from_xml(
        pkg.xml(styles_part).getroot() if pkg.has(styles_part) else None,
        Theme.from_xml(_related_root(pkg, "theme"), _related_root(pkg, "settings")),
    )
    walker = _Walker(pkg, styles)
    body = pkg.xml(MAIN_PART).getroot().find(W_BODY)
    part_keys = {"body": MAIN_PART}
    if body is not None:
        walker.container(body, "body", MAIN_PART, _Ctx())
    for kind in ("header", "footer"):
        for part in sorted(pkg.related_parts(kind)):
            key = _part_key(part)
            part_keys[key] = part
            walker.container(pkg.xml(part).getroot(), key, part, _Ctx(kind="locked"))
    return RegionMap(
        pkg=pkg,
        regions=walker.regions,
        tables=walker.tables,
        part_keys=part_keys,
        textbox_count=walker.textbox_count,
        hidden_runs=walker.hidden_runs,
        hidden_chars=walker.hidden_chars,
        styles=styles,
    )


# ---------------------------------------------------------------------------
# Address resolution

_SEGMENT = re.compile(r"^(p|tbl|sdt|customXml|tr|tc|txbx|txbxfb)\[(\d+)\]$")
_CHILD_TAGS = {
    "p": W_P,
    "tbl": W_TBL,
    "sdt": W_SDT,
    "customXml": W_CUSTOMXML,
    "tr": W_TR,
    "tc": W_TC,
}


class AddressError(LookupError):
    pass


def resolve_address(
    pkg: DocxPackage, address: str, part_keys: dict[str, str] | None = None
) -> etree._Element:
    segments = address.split("/")
    key = segments[0]
    keys = part_keys or {"body": MAIN_PART}
    if key not in keys:
        raise AddressError(f"Unknown part in address: {key}")
    root = pkg.xml(keys[key]).getroot()
    node = root.find(W_BODY) if key == "body" else root
    if node is None:
        raise AddressError("The document has no body.")
    for seg in segments[1:]:
        match = _SEGMENT.match(seg)
        if not match:
            raise AddressError(f"Bad address segment: {seg}")
        name, index = match.group(1), int(match.group(2))
        if name in ("txbx", "txbxfb"):
            if node.tag != W_P:
                raise AddressError("A text box segment must follow a paragraph.")
            boxes = text_boxes(node)
            if index >= len(boxes):
                raise AddressError(f"No text box {index} in this paragraph.")
            box = boxes[index]
            target = box.primary if name == "txbx" else box.fallback
            if target is None or target.tag != W_TXBX:
                raise AddressError("This text box has no fallback copy.")
            node = target
            continue
        matches = [c for c in node if c.tag == _CHILD_TAGS[name]]
        if index >= len(matches):
            raise AddressError(f"No {seg} at this point of the address.")
        node = matches[index]
        if name == "sdt":
            content = node.find(W_SDTCONTENT)
            if content is None:
                raise AddressError("Content control without content.")
            node = content
    return node


EditMode = Literal["normal", "shapes", "none"]


def edit_mode(regions: Sequence[Region]) -> EditMode:
    """How this CV can be edited. `normal`: enough experience bullets are in running text or in
    boxes with several lines. `shapes`: its lines are single shapes at fixed places (Stage 18,
    core/writer/shapes.py). `none`: analysis only (PLAN 6.8)."""
    if editable_ratio(regions) >= EDITABLE_RATIO_MIN:
        return "normal"
    lines = [
        r
        for r in regions
        if r.part == MAIN_PART and r.section == "experience" and not r.is_heading and r.text.strip()
    ]
    alone = [r for r in lines if in_own_shape(r)]
    return "shapes" if lines and 2 * len(alone) >= len(lines) else "none"


def in_own_shape(region: Region) -> bool:
    """The only line of a text box that may be edited."""
    return region.region == "text_box" and region.textbox_paragraphs == 1


def editable_ratio(regions: Sequence[Region]) -> float:
    """Share of experience bullets in editable regions (PLAN 6.8, R21).

    Body and layout-table bullets are editable. Text-box bullets count only when their box
    holds 3 or more paragraphs. No experience bullets at all gives 0.0.
    """
    bullets = [
        r
        for r in regions
        if r.part == MAIN_PART and r.section == "experience" and r.is_bullet and r.text.strip()
    ]
    if not bullets:
        return 0.0
    editable = 0
    for r in bullets:
        if r.region in ("body", "layout_table") or (
            r.region == "text_box"
            and (r.textbox_paragraphs or 0) >= TEXTBOX_EDITABLE_MIN_PARAGRAPHS
        ):
            editable += 1
    return editable / len(bullets)
