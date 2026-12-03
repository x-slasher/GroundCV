"""Accept all tracked changes on the working copy (R2, R10).

Insertions are kept, deletions removed, moves resolved to their destination, and property
change records dropped (the current formatting stays). Applied to the body, headers,
footers, footnotes and endnotes.
"""

from __future__ import annotations

from lxml import etree

from core.docx_package import DocxPackage
from core.ingest.ooxml import W_P, W_PPR, W_RPR, W_TC, W_TR, qn

INS, DEL = qn("w:ins"), qn("w:del")
MOVE_FROM, MOVE_TO = qn("w:moveFrom"), qn("w:moveTo")
RANGE_MARKERS = {
    qn("w:moveFromRangeStart"),
    qn("w:moveFromRangeEnd"),
    qn("w:moveToRangeStart"),
    qn("w:moveToRangeEnd"),
}
PROPERTY_CHANGES = {
    qn(f"w:{name}")
    for name in (
        "rPrChange",
        "pPrChange",
        "sectPrChange",
        "tblPrChange",
        "trPrChange",
        "tcPrChange",
        "tblGridChange",
        "tblPrExChange",
        "numberingChange",
    )
}
CELL_INS, CELL_DEL = qn("w:cellIns"), qn("w:cellDel")
REVISION_TAGS = (
    {INS, DEL, MOVE_FROM, MOVE_TO, CELL_INS, CELL_DEL} | RANGE_MARKERS | PROPERTY_CHANGES
)


def _has_revisions(root: etree._Element) -> bool:
    return next(root.iter(*REVISION_TAGS), None) is not None


def has_tracked_changes(pkg: DocxPackage) -> bool:
    return any(_has_revisions(pkg.xml(part).getroot()) for part in pkg.story_parts())


def _unwrap(el: etree._Element) -> None:
    """Replace `el` with its children, keeping tail text."""
    parent = el.getparent()
    index = parent.index(el)
    for offset, child in enumerate(list(el)):
        parent.insert(index + offset, child)
    _remove(el)


def _remove(el: etree._Element) -> None:
    parent = el.getparent()
    if parent is None:
        return
    if el.tail:
        prev = el.getprevious()
        if prev is not None:
            prev.tail = (prev.tail or "") + el.tail
        else:
            parent.text = (parent.text or "") + el.tail
    parent.remove(el)


def _merge_with_next(p: etree._Element) -> None:
    """The paragraph mark of `p` was deleted: its content joins the next paragraph."""
    nxt = p.getnext()
    while nxt is not None and nxt.tag != W_P:
        nxt = nxt.getnext()
    if nxt is None:
        return
    content = [c for c in p if c.tag != W_PPR]
    ppr = nxt.find(W_PPR)
    index = nxt.index(ppr) + 1 if ppr is not None else 0
    for offset, child in enumerate(content):
        nxt.insert(index + offset, child)
    _remove(p)


def accept_in(root: etree._Element) -> bool:
    """Accept every revision under `root`. Returns True if anything changed."""
    changed = False
    # Property change records: drop them (current properties stay).
    for el in list(root.iter(*PROPERTY_CHANGES)):
        _remove(el)
        changed = True
    for el in list(root.iter(*RANGE_MARKERS)):
        _remove(el)
        changed = True
    # Deleted paragraph marks and deleted rows/cells.
    for el in list(root.iter(DEL)):
        parent = el.getparent()
        if parent is not None and parent.tag == W_RPR and parent.getparent() is not None:
            grand = parent.getparent()
            if grand.tag == W_PPR and grand.getparent() is not None:
                _remove(el)
                _merge_with_next(grand.getparent())
                changed = True
        elif parent is not None and parent.tag == qn("w:trPr"):
            row = parent.getparent()
            if row is not None and row.tag == W_TR:
                _remove(row)
                changed = True
    for el in list(root.iter(CELL_DEL)):
        cell = el.getparent().getparent() if el.getparent() is not None else None
        if cell is not None and cell.tag == W_TC:
            _remove(cell)
        else:
            _remove(el)
        changed = True
    # Content deletions and moved-away content.
    for el in list(root.iter(DEL, MOVE_FROM)):
        if el.getparent() is not None:
            _remove(el)
            changed = True
    # Insertions: markers inside properties are dropped, content wrappers unwrapped.
    for el in list(root.iter(INS, MOVE_TO, CELL_INS)):
        parent = el.getparent()
        if parent is None:
            continue
        if parent.tag in (W_RPR, qn("w:trPr"), qn("w:tcPr")) or el.tag == CELL_INS:
            _remove(el)
        else:
            _unwrap(el)
        changed = True
    return changed


def accept_all(pkg: DocxPackage) -> bool:
    """Accept all tracked changes in every story part. Returns True if anything changed."""
    changed = False
    for part in pkg.story_parts():
        if accept_in(pkg.xml(part).getroot()):
            pkg.mark_modified(part)
            changed = True
    return changed
