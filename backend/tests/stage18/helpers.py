"""Stage 18 helpers: made-up CVs whose lines are positioned shapes."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

from lxml import etree

from core.docx_package import DocxPackage
from core.ingest.region_map import RegionMap, build_region_map
from core.schemas import EditOp, Region
from core.writer.shapes import Shape, read_shapes
from tests.fixtures.build_fixtures import NSDECL, Fixture, new_doc, textbox_run

Line = tuple[str, bool, float, float, float]  # text, bold, x, y, width (inches)
HEIGHT = 0.3

SIDEBAR: list[Line] = [
    ("ROBIN VALE", True, 0.5, 0.5, 2.2),
    ("robin.vale@example.com", False, 0.5, 0.9, 2.2),
    ("SKILLS", True, 0.5, 1.6, 2.2),
    ("Figma, k8s", False, 0.5, 1.9, 2.2),
    ("LANGUAGES", True, 0.5, 5.0, 2.2),
    ("English, Welsh", False, 0.5, 5.3, 2.2),
]
MAIN: list[Line] = [
    ("EXPERIENCE", True, 3.0, 0.5, 4.8),
    ("Product Designer, Lumen Studio, 2020 to Present", False, 3.0, 0.85, 4.8),
    ("• Designed onboarding flows for 40k users.", False, 3.0, 1.1, 4.8),
    ("• Ran 25 usability studies with customers.", False, 3.0, 1.35, 4.8),
    ("Junior Designer, Harbour Prints, 2017 to 2020", False, 3.0, 1.8, 4.8),
    ("• Drew icons for 3 mobile apps.", False, 3.0, 2.05, 4.8),
    ("• Kept the print archive up to date.", False, 3.0, 2.3, 4.8),
    ("EDUCATION", True, 3.0, 2.9, 4.8),
    ("BA Interaction Design, Rivermouth College, 2017", False, 3.0, 3.2, 4.8),
]
FULL_WIDTH: Line = ("References are available on request.", False, 0.5, 6.5, 7.3)
TWO_COLUMNS = [*SIDEBAR, *MAIN, FULL_WIDTH]


def plain_shape(number: int, x: float, y: float, w: float, h: float) -> etree._Element:
    """A shape without text: a panel, a line or a picture stand-in."""
    cx, cy, ox, oy = (int(v * 914400) for v in (w, h, x, y))
    return etree.fromstring(
        f"""<w:r {NSDECL}><w:drawing><wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="{number}" behindDoc="1" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/><wp:positionH relativeFrom="page"><wp:posOffset>{ox}</wp:posOffset></wp:positionH><wp:positionV relativeFrom="page"><wp:posOffset>{oy}</wp:posOffset></wp:positionV><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/><wp:docPr id="{number}" name="Shape {number}"/><wp:cNvGraphicFramePr/><a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"><wps:wsp><wps:cNvSpPr/><wps:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="DDE6F0"/></a:solidFill></wps:spPr><wps:bodyPr/></wps:wsp></a:graphicData></a:graphic></wp:anchor></w:drawing></w:r>"""  # noqa: E501
    )


def make(
    path: Path,
    lines: list[Line],
    plain: list[tuple[float, float, float, float]] = (),  # type: ignore[assignment]
    one_paragraph: bool = False,
    body: str = "",
) -> Path:
    """A one-page Letter CV with one shape per line, in the order given."""
    d = new_doc()
    fx = Fixture("shapes", d, [], 0.0)
    p = d.add_paragraph(body)
    for i, rect in enumerate(plain):
        p._p.append(plain_shape(900 + i, *rect))
    for text, bold, x, y, w in lines:
        if not one_paragraph:
            p = d.add_paragraph()
            p.paragraph_format.space_after = 0
        p._p.append(textbox_run(fx, [(text, bold)], x, y, w, HEIGHT))
    path.parent.mkdir(parents=True, exist_ok=True)
    d.save(str(path))
    return path


def change_document(path: Path, out: Path, change) -> Path:
    """A copy of `path` whose main part went through `change(xml text)`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "word/document.xml":
                data = change(data.decode("utf-8")).encode("utf-8")
            dst.writestr(name, data)
    return out


def grouped(path: Path, out: Path) -> Path:
    """The same CV with each shape inside a group, which GroundCV does not edit."""
    ns = "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"

    def change(xml: str) -> str:
        xml = re.sub(r"<wps:wsp( [^>]*)?>", rf'<wpg:wgp xmlns:wpg="{ns}"><wps:wsp\1>', xml)
        return xml.replace("</wps:wsp>", "</wps:wsp></wpg:wgp>")

    return change_document(path, out, change)


def load(path: Path, work: Path) -> RegionMap:
    return build_region_map(DocxPackage.open(path, work))


def find(rmap: RegionMap, text: str) -> Region:
    return next(r for r in rmap.non_empty() if text in r.text)


def by_text(rmap: RegionMap) -> dict[str, Shape]:
    """Every text shape by its text."""
    shapes = read_shapes(rmap)
    return {s.text: s for s in shapes.items if s.text}


def insert(rmap: RegionMap, after: str, text: str) -> EditOp:
    address = find(rmap, after).address
    return EditOp(
        op="insert", address=address, after_address=address, new_text=text, reason="answer"
    )
