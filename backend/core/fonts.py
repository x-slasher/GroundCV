"""Fonts used by a DOCX and whether a metric-compatible font is installed (PLAN 6.7).

LibreOffice renders Calibri with Carlito, Cambria with Caladea, and Arial, Times New Roman and
Courier New with the Liberation fonts. `fc-match` tells which installed font would be used.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable

from core.docx_package import DocxPackage
from core.ingest.ooxml import qn

log = logging.getLogger(__name__)

SUBSTITUTES = {
    "calibri": "Carlito",
    "cambria": "Caladea",
    "arial": "Liberation Sans",
    "helvetica": "Liberation Sans",
    "times new roman": "Liberation Serif",
    "courier new": "Liberation Mono",
}
_FONT_ATTRS = ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia")


def _fonts_in(el: object) -> set[str]:
    names = set()
    for rfonts in el.iter(qn("w:rFonts")):  # type: ignore[attr-defined]
        for attr in _FONT_ATTRS:
            value = rfonts.get(qn(attr))
            if value:
                names.add(value)
    return names


def used_fonts(pkg: DocxPackage) -> set[str]:
    """Fonts the document actually uses: document defaults, the styles its paragraphs and runs
    refer to (with their base styles), and fonts set on runs. Theme fonts are skipped."""
    names: set[str] = set()
    referenced: set[str] = set()
    for part in pkg.story_parts():
        root = pkg.xml(part).getroot()
        names |= _fonts_in(root)
        for tag in ("w:pStyle", "w:rStyle"):
            referenced |= {el.get(qn("w:val")) for el in root.iter(qn(tag)) if el.get(qn("w:val"))}
    if not pkg.has("word/styles.xml"):
        return names
    styles = pkg.xml("word/styles.xml").getroot()
    defaults = styles.find(qn("w:docDefaults"))
    if defaults is not None:
        names |= _fonts_in(defaults)
    by_id = {st.get(qn("w:styleId")): st for st in styles.iter(qn("w:style"))}
    for st in by_id.values():
        if st.get(qn("w:default")) == "1":
            referenced.add(st.get(qn("w:styleId")))
    seen: set[str] = set()
    todo = list(referenced)
    while todo:
        style_id = todo.pop()
        if style_id in seen or style_id not in by_id:
            continue
        seen.add(style_id)
        names |= _fonts_in(by_id[style_id])
        based = by_id[style_id].find(qn("w:basedOn"))
        if based is not None and based.get(qn("w:val")):
            todo.append(based.get(qn("w:val")))
    return names


def fc_match(font: str) -> str:
    """The family fontconfig would use for `font` (empty if fc-match is missing)."""
    tool = shutil.which("fc-match")
    if tool is None:
        return ""
    result = subprocess.run(  # noqa: ASYNC221 - short local call
        [tool, "-f", "%{family}", font], capture_output=True, text=True, timeout=10
    )
    return result.stdout.split(",")[0].strip()


def missing_fonts(pkg: DocxPackage, matcher: Callable[[str], str] = fc_match) -> list[str]:
    """Fonts with no installed match or metric-compatible substitute."""
    missing = []
    for font in sorted(used_fonts(pkg)):
        got = matcher(font).lower()
        wanted = {font.lower(), SUBSTITUTES.get(font.lower(), font).lower()}
        if got not in wanted:
            missing.append(font)
    if missing:
        log.warning("fonts without an installed match count=%d", len(missing))
    return missing


def font_warning(missing: list[str]) -> str:
    if not missing:
        return ""
    return (
        "Your CV uses " + ", ".join(missing) + ", which is not installed here, so the PDF may "
        "look slightly different. The Word file keeps your fonts."
    )
