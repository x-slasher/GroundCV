"""Apply the edit list to a copy of the cleaned baseline (PLAN 6.5 steps 5 to 8).

Only paragraphs named in the edit list change; every other part and paragraph stays
byte-identical (hard rule 3). Ops are resolved to elements first, then applied in a safe order:
rephrase and skill-list edits, inserts, moves, drops. An op whose `expected_old_text` no longer
matches is skipped and logged. Rules that apply per region (PLAN 6.4) are checked here, inside
the writer, so no caller can skip them (hard rule 12).
"""

from __future__ import annotations

import copy
import difflib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from core import tracing
from core.docx_package import MAIN_PART, DocxPackage
from core.ingest.merge_runs import merge_runs
from core.ingest.ooxml import (
    _SKIP,
    W_HYPERLINK,
    W_P,
    W_PPR,
    W_R,
    W_RPR,
    W_T,
    W_VAL,
    XML_SPACE,
    StyleSheet,
    paragraph_style,
    qn,
    run_hidden,
)
from core.ingest.region_map import RegionMap, build_region_map
from core.schemas import EditOp, Region
from core.writer.textbox import fits_in_box, twin_address

log = logging.getLogger(__name__)

W_TAB, W_BR, W_CR = qn("w:tab"), qn("w:br"), qn("w:cr")
FIXED = {W_TAB: "\t", W_BR: "\n", W_CR: "\n"}
# Children of a cloned paragraph that never travel with an insert (fields, bookmarks,
# comments, drawings, hyperlinks without their relationship).
CLONE_DROP = {
    qn("w:bookmarkStart"), qn("w:bookmarkEnd"), qn("w:commentRangeStart"),
    qn("w:commentRangeEnd"), qn("w:fldSimple"), qn("w:proofErr"), qn("w:sdt"),
}  # fmt: skip
_SEPARATORS = (" | ", " • ", "; ", ", ", " · ", "|", ";", ",")
ORDER = {"rephrase": 0, "add_skill": 0, "reorder_skills": 0, "insert": 1, "move": 2, "drop": 3}


class EditRefused(Exception):
    """The op breaks a region rule (PLAN 6.4)."""


@dataclass
class _Seg:
    el: etree._Element  # w:t, or a fixed element (tab, break)
    editable: bool

    @property
    def text(self) -> str:
        return (self.el.text or "") if self.editable else FIXED[self.el.tag]


def _segments(p: etree._Element, styles: StyleSheet) -> list[_Seg]:
    """Visible text pieces of a paragraph in order, mirroring `paragraph_text`."""
    out: list[_Seg] = []
    p_style = paragraph_style(p)

    def visit(el: etree._Element) -> None:
        for child in el:
            tag = child.tag
            if not isinstance(tag, str) or tag in _SKIP:
                continue
            if tag == W_R:
                rstyle = child.find(f"{W_RPR}/{qn('w:rStyle')}")
                props = styles.run_props(
                    p_style, rstyle.get(W_VAL) if rstyle is not None else None, child.find(W_RPR)
                )
                if run_hidden(props):
                    continue
                for part in child:
                    if part.tag == W_T:
                        out.append(_Seg(part, True))
                    elif part.tag in FIXED:
                        out.append(_Seg(part, False))
            elif tag != W_P:
                visit(child)

    visit(p)
    return out


def norm(text: str) -> str:
    return " ".join(text.split())


def paragraph_plain(p: etree._Element, styles: StyleSheet) -> str:
    return "".join(s.text for s in _segments(p, styles))


def _set(seg: _Seg, text: str) -> None:
    seg.el.text = text
    if text != text.strip() or "  " in text:
        seg.el.set(XML_SPACE, "preserve")


def _edit_range(segs: list[_Seg], start: int, end: int, insert: str) -> None:
    """Replace characters [start, end) of the joined text with `insert`. Fixed pieces (tabs,
    breaks) are never deleted. Inserted text goes into the editable piece holding `start`,
    else the next editable piece, else the last one before it."""
    spans = []
    pos = 0
    for seg in segs:
        spans.append((pos, pos + len(seg.text)))
        pos += len(seg.text)
    editable = [(seg, span) for seg, span in zip(segs, spans, strict=True) if seg.editable]
    target = next((seg for seg, (a, b) in editable if a <= start < b), None)
    if target is None:
        target = next((seg for seg, (a, _) in editable if a >= start), None)
    if target is None and editable:
        target = editable[-1][0]
    for seg, (a, b) in editable:
        text = seg.text
        lo, hi = max(start, a), min(end, b)
        new = text[: lo - a] + text[hi - a :] if lo < hi else text
        if seg is target:
            k = min(max(start - a, 0), len(new))
            new = new[:k] + insert + new[k:]
        if new != text:
            _set(seg, new)


def replace_text(p: etree._Element, styles: StyleSheet, new_text: str) -> None:
    """Change the paragraph's visible text to `new_text` with a word-level diff, so words that
    survive keep their run and formatting (bold stays bold)."""
    segs = _segments(p, styles)
    if not any(s.editable for s in segs):
        raise EditRefused("the paragraph has no text runs to edit")
    old = "".join(s.text for s in segs)
    a_tokens = re.findall(r"\s+|[^\s]+", old)
    b_tokens = re.findall(r"\s+|[^\s]+", new_text)
    offsets = [0]
    for token in a_tokens:
        offsets.append(offsets[-1] + len(token))
    matcher = difflib.SequenceMatcher(a=a_tokens, b=b_tokens, autojunk=False)
    for tag, i1, i2, j1, j2 in reversed(matcher.get_opcodes()):
        if tag == "equal":
            continue
        _edit_range(segs, offsets[i1], offsets[i2], "".join(b_tokens[j1:j2]))
    got = "".join(s.text for s in _segments(p, styles))
    if norm(got) != norm(new_text):
        raise EditRefused("the new text could not be placed in this paragraph")


def clone_for_insert(anchor: etree._Element, text: str) -> etree._Element:
    """A copy of a sibling paragraph (same pPr, so the same bullet numbering) holding one
    plain run with the first run's formatting and the new text."""
    new = etree.Element(W_P, nsmap=anchor.nsmap)
    ppr = anchor.find(W_PPR)
    if ppr is not None:
        new.append(copy.deepcopy(ppr))
    first_run = next((r for r in anchor.iter(W_R) if r.find(W_T) is not None), None)
    run = etree.SubElement(new, W_R)
    if first_run is not None and first_run.find(W_RPR) is not None:
        rpr = copy.deepcopy(first_run.find(W_RPR))
        for tag in ("w:rStyle",):  # a hyperlink character style must not come along
            for el in rpr.findall(qn(tag)):
                if first_run.getparent().tag == W_HYPERLINK:
                    rpr.remove(el)
        run.append(rpr)
    t = etree.SubElement(run, W_T)
    t.text = text
    if text != text.strip():
        t.set(XML_SPACE, "preserve")
    return new


# ---------------------------------------------------------------------------
# Skill lists (R37)


def split_skill_line(text: str) -> tuple[str, str, list[str]]:
    """(label with its colon and space, separator, items) for "Languages: Python, Go"."""
    label = ""
    match = re.match(r"^([^:]{1,40}:\s*)(.*)$", text)
    if match:
        label, text = match.group(1), match.group(2)
    sep = next((s for s in _SEPARATORS if s in text), ", ")
    items = [i.strip() for i in text.split(sep.strip()) if i.strip()]
    return label, sep, items


def add_skill(p: etree._Element, styles: StyleSheet, item: str) -> str:
    """Append `item` after the last item, in the last item's run (its formatting); the label
    run is never touched."""
    segs = [s for s in _segments(p, styles) if s.editable and s.text]
    old = paragraph_plain(p, styles)
    label, sep, items = split_skill_line(old)
    if not items:
        raise EditRefused("the skills line has no items to add after")
    last = segs[-1]
    if label and norm(last.text) == norm(label):
        raise EditRefused("the only run is the label")
    _set(last, last.text.rstrip() + sep + item + last.text[len(last.text.rstrip()) :])
    return paragraph_plain(p, styles)


def reorder_skill_line(text: str, first: list[str]) -> str:
    """The same line with the items in `first` moved to the front (in that order)."""
    label, sep, items = split_skill_line(text)
    lowered = [f.lower() for f in first]
    front = sorted(
        (i for i in items if i.lower() in lowered), key=lambda i: lowered.index(i.lower())
    )
    rest = [i for i in items if i.lower() not in lowered]
    return label + sep.join(front + rest)


# ---------------------------------------------------------------------------
# Main entry


@dataclass
class ApplyResult:
    path: Path
    applied: list[EditOp] = field(default_factory=list)
    skipped: list[tuple[EditOp, str]] = field(default_factory=list)
    inserted: dict[int, str] = field(default_factory=dict)  # op index -> anchor address


def _check_region(op: EditOp, region: Region) -> None:
    """PLAN 6.4 per-region rules."""
    if region.region == "locked" or region.part != MAIN_PART:
        raise EditRefused("locked region")
    if region.is_heading and op.op != "rephrase":
        raise EditRefused("headings are never moved, dropped or cloned")
    if region.region == "data_table":
        if op.op in ("drop", "move", "insert"):
            raise EditRefused("no rows or paragraphs change in a data table")
        if op.op == "rephrase" or (
            op.op in ("add_skill", "reorder_skills") and region.section != "skills"
        ):
            raise EditRefused("data table cells are only edited as skill lists")
    if region.region == "text_box" and op.op == "insert":
        raise EditRefused("no new paragraphs in text boxes")


@tracing.traced("docx.write")
def apply_edits(baseline: Path, ops: list[EditOp], out: Path, work_dir: Path) -> ApplyResult:
    """Apply `ops` to a copy of `baseline` and save the result to `out`."""
    pkg = DocxPackage.open(baseline, work_dir)
    rmap: RegionMap = build_region_map(pkg)
    styles = rmap.styles
    result = ApplyResult(path=out)
    resolved: list[tuple[int, EditOp, etree._Element, Region]] = []
    for index, op in enumerate(ops):
        try:
            region = rmap.get(op.address)
            element = rmap.resolve(op.address)
            _check_region(op, region)
        except (KeyError, LookupError, EditRefused) as exc:
            result.skipped.append((op, str(exc) or "unknown address"))
            log.info("edit skipped op=%s reason=%s", op.op, type(exc).__name__)
            continue
        checks_text = op.op not in ("insert", "move", "drop") or op.expected_old_text
        if checks_text and norm(paragraph_plain(element, styles)) != norm(op.expected_old_text):
            result.skipped.append((op, "the paragraph text no longer matches"))
            log.info("edit skipped op=%s reason=text mismatch", op.op)
            continue
        resolved.append((index, op, element, region))
    anchors: dict[str, etree._Element] = {}
    for _, _, element, region in resolved:
        anchors[region.address] = element
    for _index, op, element, region in sorted(resolved, key=lambda r: (ORDER[r[1].op], r[0])):
        try:
            _apply_one(op, element, region, rmap, styles, anchors)
        except (EditRefused, LookupError) as exc:
            result.skipped.append((op, str(exc)))
            log.info("edit skipped op=%s reason=%s", op.op, type(exc).__name__)
            continue
        result.applied.append(op)
    if result.applied:
        pkg.mark_modified(MAIN_PART)
    pkg.save(out)
    return result


def _apply_one(
    op: EditOp,
    element: etree._Element,
    region: Region,
    rmap: RegionMap,
    styles: StyleSheet,
    anchors: dict[str, etree._Element],
) -> None:
    if op.op in ("rephrase", "reorder_skills", "add_skill"):
        old = paragraph_plain(element, styles)
        if op.op == "add_skill":
            new_text = add_skill(element, styles, op.new_text)
            if region.region == "text_box" and not fits_in_box(rmap, region, new_text):
                replace_text(element, styles, old)
                raise EditRefused("the skill does not fit in the text box")
        else:
            if region.region == "text_box" and len(norm(op.new_text)) > len(norm(old)):
                raise EditRefused("text box lines may not get longer")
            merge_runs(element)
            replace_text(element, styles, op.new_text)
            new_text = op.new_text
        twin = twin_address(region)
        if twin:
            other = rmap.resolve(twin)
            merge_runs(other)
            replace_text(
                other,
                styles,
                paragraph_plain(element, styles) if op.op == "add_skill" else new_text,
            )
        return
    if op.op == "insert":
        key = f"tail:{op.after_address or op.address}"
        anchor = anchors.get(key)
        if anchor is None:
            anchor = anchors.get(op.after_address or "")
        if anchor is None and op.after_address:
            anchor = rmap.resolve(op.after_address)
        anchor = anchor if anchor is not None else element
        new = clone_for_insert(element, op.new_text)
        anchor.addnext(new)
        anchors[key] = new  # the next insert after the same paragraph goes after this one
        return
    if op.op == "move":
        target = anchors.get(op.after_address or "")
        if target is None:
            target = rmap.resolve(op.after_address or "")
        if target is element:
            return
        target.addnext(element)
        return
    if op.op == "drop":
        parent = element.getparent()
        siblings = [c for c in parent if c.tag == W_P]
        if len(siblings) <= 1:
            raise EditRefused("a container keeps at least one paragraph")
        parent.remove(element)
        return
    raise EditRefused(f"unknown op {op.op}")
