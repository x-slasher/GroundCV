"""Fonts used by a DOCX and whether a metric-compatible font is installed (PLAN 6.7).

LibreOffice renders Calibri with Carlito, Cambria with Caladea, and Arial, Times New Roman and
Courier New with the Liberation fonts. On Linux `fc-match` tells which installed font would be
used. On a Mac and on Windows LibreOffice does not use fontconfig, so the installed fonts are
read instead.
"""

from __future__ import annotations

import functools
import logging
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from PIL import ImageFont

from core import programs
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
MAC_FONT_DIRS = (Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path("~/Library/Fonts"))
_FONT_FILES = (".ttf", ".otf", ".ttc", ".otc", ".dfont")
_MAX_FACES = 256  # in one collection file; more means the file is broken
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
    tool = programs.find("fc-match")
    if tool is None:
        return ""
    result = subprocess.run(  # noqa: ASYNC221 - short local call
        [tool, "-f", "%{family}", font], capture_output=True, text=True, timeout=10
    )
    return result.stdout.split(",")[0].strip()


def _face_count(path: Path) -> int:
    with path.open("rb") as handle:
        header = handle.read(12)
    return int.from_bytes(header[8:12], "big") if header[:4] == b"ttcf" else 1


def _families_in(path: Path) -> set[str]:
    """The family names in one font file, lower case; empty when it cannot be read."""
    names: set[str] = set()
    try:
        faces = min(_face_count(path), _MAX_FACES)
        for index in range(faces):
            # The class, not ImageFont.truetype: that one searches the system folders for a
            # font of the same name when a file is broken.
            font = ImageFont.FreeTypeFont(
                str(path), size=10, index=index, layout_engine=ImageFont.Layout.BASIC
            )
            names.add((font.getname()[0] or "").lower())
    except (OSError, ValueError):
        log.debug("skipped a font file that cannot be read")
    return names - {""}


@functools.lru_cache(maxsize=1)
def _families(folders: tuple[Path, ...]) -> frozenset[str]:
    """Family names of all fonts under `folders`. Read once: it opens every font file."""
    names: set[str] = set()
    for folder in folders:
        for root, _, files in os.walk(folder):
            for file in files:
                if file.lower().endswith(_FONT_FILES):
                    names |= _families_in(Path(root, file))
    log.info("read installed fonts families=%d", len(names))
    return frozenset(names)


def windows_font_dirs() -> list[Path]:
    """The fonts of Windows, and those the user installed only for their own account."""
    folders = [Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "Fonts"]
    if local := os.environ.get("LOCALAPPDATA"):
        folders.append(Path(local) / "Microsoft/Windows/Fonts")
    return folders


def _font_folders() -> tuple[Path, ...]:
    if programs.is_windows():
        bundled = [f / "share/fonts" for f in programs.windows_libreoffice_folders()]
        return (*windows_font_dirs(), *bundled)
    folders = [folder.expanduser() for folder in MAC_FONT_DIRS]
    folders += [app / "Contents/Resources/fonts" for app in programs.mac_libreoffice_apps()]
    return tuple(folders)


def listed_match(font: str) -> str:
    """The font LibreOffice would use for `font` on a Mac or Windows: itself or its
    metric-compatible substitute; empty if neither is installed."""
    families = _families(_font_folders())
    for name in (font, SUBSTITUTES.get(font.lower(), "")):
        if name.lower() in families:
            return name
    return ""


def installed_match(font: str) -> str:
    """The installed font that would be used for `font` on this system."""
    listed = programs.is_mac() or programs.is_windows()
    return listed_match(font) if listed else fc_match(font)


def missing_fonts(pkg: DocxPackage, matcher: Callable[[str], str] = installed_match) -> list[str]:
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
