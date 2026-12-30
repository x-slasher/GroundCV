"""Text box edits (PLAN 6.1, 6.4): both copies (mc:Choice and mc:Fallback) change together,
and a line may not grow beyond what the box can show."""

from __future__ import annotations

from core.ingest.ooxml import qn
from core.ingest.region_map import RegionMap
from core.schemas import Region

EMU_PER_PT = 12700
AVERAGE_CHAR_WIDTH = 0.5  # of the font size, for proportional fonts
DEFAULT_SIZE_PT = 11.0


def twin_address(region: Region) -> str | None:
    """Address of the same paragraph in the other copy of its text box."""
    return region.textbox_pair if region.region == "text_box" else None


def _box_width_pt(rmap: RegionMap, region: Region) -> float | None:
    if not region.textbox:
        return None
    node = rmap.resolve(region.address)
    while node is not None and node.tag not in (qn("wp:anchor"), qn("wp:inline")):
        node = node.getparent()
    extent = node.find(qn("wp:extent")) if node is not None else None
    cx = extent.get("cx") if extent is not None else None
    return int(cx) / EMU_PER_PT if cx and cx.isdigit() else None


def _font_size_pt(rmap: RegionMap, region: Region) -> float:
    p = rmap.resolve(region.address)
    for sz in p.iter(qn("w:sz")):
        value = sz.get(qn("w:val"))
        if value and value.isdigit():
            return int(value) / 2
    return DEFAULT_SIZE_PT


def fits_in_box(rmap: RegionMap, region: Region, text: str) -> bool:
    """True if `text` fits on one line of the box (estimated from its width and font size)."""
    width = _box_width_pt(rmap, region)
    if width is None:
        return len(text) <= len(region.text)
    capacity = width / (_font_size_pt(rmap, region) * AVERAGE_CHAR_WIDTH)
    return len(text) <= max(capacity - 4, len(region.text))
