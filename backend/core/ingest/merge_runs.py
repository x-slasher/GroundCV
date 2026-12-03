"""Merge adjacent text runs with identical formatting in one paragraph (R2).

Called only on paragraphs about to be edited, never on headers or footers. Only runs that
hold nothing but `w:rPr` and `w:t` are merged; anything else (tabs, breaks, fields,
drawings, bookmarks) is a boundary. Spell-check markers (`w:proofErr`) are removed first
because they split runs without affecting what is shown. Visible text never changes.
"""

from __future__ import annotations

from lxml import etree

from core.ingest.ooxml import W_HYPERLINK, W_P, W_R, W_RPR, W_T, XML_SPACE, qn

PROOF_ERR = qn("w:proofErr")
CONTAINERS = {W_P, W_HYPERLINK, qn("w:smartTag"), qn("w:ins")}
LOCKED_ROOTS = {qn("w:hdr"), qn("w:ftr")}


def _key(run: etree._Element) -> bytes | None:
    """Canonical formatting key, or None if the run is not a plain text run."""
    rpr = None
    for child in run:
        if child.tag == W_RPR:
            rpr = child
        elif child.tag != W_T:
            return None
    if not any(child.tag == W_T for child in run):
        return None
    if rpr is None or len(rpr) == 0 and not rpr.attrib:
        return b""
    return etree.tostring(rpr, method="c14n")


def _merge_into(first: etree._Element, other: etree._Element) -> None:
    target = [c for c in first if c.tag == W_T][0]
    texts = [target.text or ""] + [
        (t.text or "") for t in first if t.tag == W_T and t is not target
    ]
    texts += [(t.text or "") for t in other if t.tag == W_T]
    for extra in [t for t in first if t.tag == W_T and t is not target]:
        first.remove(extra)
    target.text = "".join(texts)
    if target.text != target.text.strip() or "  " in target.text:
        target.set(XML_SPACE, "preserve")
    other.getparent().remove(other)


def _merge_children(container: etree._Element) -> int:
    merged = 0
    children = list(container)
    i = 0
    while i < len(children) - 1:
        current, nxt = children[i], children[i + 1]
        if current.tag == W_R and nxt.tag == W_R and not (current.tail or "").strip():
            key = _key(current)
            if key is not None and key == _key(nxt):
                _merge_into(current, nxt)
                children.pop(i + 1)
                merged += 1
                continue
        i += 1
    for child in container:
        if child.tag in CONTAINERS and child.tag != W_P:
            merged += _merge_children(child)
    return merged


def merge_runs(paragraph: etree._Element) -> int:
    """Merge runs in place. Returns the number of runs merged away."""
    if paragraph.tag != W_P:
        raise ValueError("merge_runs expects a w:p element")
    if paragraph.getroottree().getroot().tag in LOCKED_ROOTS:
        raise ValueError("merge_runs never touches headers or footers (R2)")
    for err in list(paragraph.iter(PROOF_ERR)):
        err.getparent().remove(err)
    return _merge_children(paragraph)
