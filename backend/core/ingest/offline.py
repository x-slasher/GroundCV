"""A copy of a DOCX without anything that points outside it, for LibreOffice only (hard rule 5).

A CV may name pictures, templates or embedded web pages on another host, and a program that
opens it may fetch them. The user's file and the delivered file are never changed: this copy is
used to make the PDF and then thrown away.
"""

from __future__ import annotations

import posixpath
import re
import zipfile
from pathlib import Path

from lxml import etree

from core.ingest.ooxml import NS, W_HYPERLINK, local, qn
from core.ingest.safe_xml import parse_bytes, serialize

RELATIONSHIP = f"{{{NS['pr']}}}Relationship"
ALT_CHUNK = qn("w:altChunk")
_OUTSIDE = re.compile(r"\s*([a-z][a-z0-9+.\-]*:|\\\\|//)", re.I)
_CLICKABLE = {"hlinkClick", "hlinkHover", "hlinkMouseOver"}


def _outside(rel: etree._Element) -> bool:
    mode = rel.get("TargetMode", "").strip().lower()
    return mode == "external" or bool(_OUTSIDE.match(rel.get("Target", "")))


def _loaded_ids(root: etree._Element) -> set[str]:
    """Relationship ids used by anything but a link the reader can click."""
    prefix = f"{{{NS['r']}}}"
    return {
        value
        for el in root.iter(etree.Element)
        if el.tag != W_HYPERLINK and local(el.tag) not in _CLICKABLE
        for name, value in el.attrib.items()
        if name.startswith(prefix)
    }


def _tree(data: bytes) -> etree._ElementTree | None:
    try:
        return parse_bytes(data)
    except etree.XMLSyntaxError:
        return None


def _owner(rels_name: str) -> str:
    """'word/_rels/document.xml.rels' -> 'word/document.xml'."""
    folder, base = posixpath.split(rels_name)
    return posixpath.join(posixpath.dirname(folder), base[: -len(".rels")])


def _changes(parts: dict[str, bytes]) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    chunks: set[tuple[str, str]] = set()  # (part, relationship id) of embedded documents
    for name, data in parts.items():
        if not name.lower().endswith(".xml") or not (tree := _tree(data)):
            continue
        found = list(tree.getroot().iter(ALT_CHUNK))
        for el in found:
            chunks.add((name, el.get(qn("r:id"), "")))
            el.getparent().remove(el)
        if found:
            out[name] = serialize(tree, data)
    for name, data in parts.items():
        if not name.lower().endswith(".rels") or not (tree := _tree(data)):
            continue
        root, owner = tree.getroot(), _owner(name)
        loaded: set[str] | None = None
        changed = False
        for rel in list(root.iter(RELATIONSHIP)):
            kind = rel.get("Type", "").rsplit("/", 1)[-1]
            drop = kind == "aFChunk" or (owner, rel.get("Id", "")) in chunks
            if not drop and _outside(rel):
                if loaded is None:
                    part = _tree(parts[owner]) if owner in parts else None
                    loaded = _loaded_ids(part.getroot()) if part is not None else set()
                drop = kind != "hyperlink" or rel.get("Id") in loaded
            if drop:
                rel.getparent().remove(rel)
                changed = True
        if changed:
            out[name] = serialize(tree, data)
    return out


def offline_copy(docx: Path, folder: Path) -> Path:
    """`docx` itself when it points nowhere, else a copy in `folder` with the same name."""
    try:
        with zipfile.ZipFile(docx) as archive:
            infos = archive.infolist()
            parts = {i.filename: archive.read(i) for i in infos}
    except zipfile.BadZipFile:
        return docx  # LibreOffice reports what is wrong with it
    changes = _changes(parts)
    if not changes:
        return docx
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / docx.name
    with zipfile.ZipFile(copy, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            archive.writestr(name, changes.get(name, data))
    return copy
