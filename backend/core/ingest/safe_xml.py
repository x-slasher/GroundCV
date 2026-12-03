"""The one XML parser configuration used for every DOCX part.

Entity resolution, network access and DTD loading are off, and huge trees are refused, so
XXE and entity-expansion attacks do nothing. Modified parts are serialised without
pretty-printing, keeping the part's original XML declaration bytes.
"""

from __future__ import annotations

import re

from lxml import etree

_DECLARATION = re.compile(rb"^\s*<\?xml[^>]*\?>[ \t\r\n]*")
DEFAULT_DECLARATION = b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'


def parser() -> etree.XMLParser:
    return etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        huge_tree=False,
        remove_blank_text=False,
        load_dtd=False,
        dtd_validation=False,
    )


def parse_bytes(data: bytes) -> etree._ElementTree:
    return etree.fromstring(data, parser()).getroottree()


def serialize(tree: etree._ElementTree, original: bytes | None = None) -> bytes:
    """Serialise without pretty-printing; reuse the original declaration if there was one."""
    body = etree.tostring(tree.getroot(), encoding="UTF-8", xml_declaration=False)
    if original is not None:
        match = _DECLARATION.match(original)
        if match:
            return match.group(0) + body
        return body
    return DEFAULT_DECLARATION + body
