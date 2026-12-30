"""S18-T01 to T08, T13: editing CVs whose lines are positioned shapes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.ingest.region_map import edit_mode
from core.schemas import EditOp
from core.writer.apply_edits import ApplyResult, apply_edits
from core.writer.validate import validate_docx
from tests.stage18.helpers import (
    MAIN,
    SIDEBAR,
    TWO_COLUMNS,
    by_text,
    change_document,
    find,
    grouped,
    insert,
    load,
    make,
)

NEW = "Used Kafka for order events."
AFTER = "Ran 25 usability"
PT = 72


def _apply(cv: Path, tmp_path: Path, *ops: EditOp) -> tuple[ApplyResult, dict, dict]:
    """Apply `ops`; the shapes by text before and after."""
    before = by_text(load(cv, tmp_path / "before"))
    got = apply_edits(cv, list(ops), tmp_path / "out.docx", tmp_path / "work")
    validate_docx(got.path)
    return got, before, by_text(load(got.path, tmp_path / "after"))


def _moved(before: dict, after: dict) -> dict[str, float]:
    return {t: round(after[t].y - s.y, 1) for t, s in before.items() if t in after}


def test_s18_t01_edit_mode(cv_fixtures, tmp_path) -> None:
    """S18-T01."""
    for name in cv_fixtures.good():
        mode = edit_mode(load(cv_fixtures.path(name), tmp_path / name).regions)
        assert mode == ("shapes" if name == "cv_canva_style" else "normal"), name
    cv = grouped(cv_fixtures.path("cv_canva_style"), tmp_path / "grouped.docx")
    assert edit_mode(load(cv, tmp_path / "g").regions) == "none"
    assert edit_mode([]) == "none"


@pytest.mark.parametrize("one_paragraph", [False, True])
def test_s18_t02_new_line(tmp_path, one_paragraph) -> None:
    """S18-T02: also when all shapes hang on one paragraph."""
    cv = make(tmp_path / "cv.docx", MAIN, one_paragraph=one_paragraph)
    rmap = load(cv, tmp_path / "w")
    got, before, after = _apply(cv, tmp_path, insert(rmap, AFTER, NEW))
    assert len(got.applied) == 1 and not got.skipped
    new = after[f"• {NEW}"]
    anchor = before["• Ran 25 usability studies with customers."]
    assert (new.x, new.w, new.h) == (anchor.x, anchor.w, anchor.h)
    assert new.y - anchor.y == pytest.approx(0.25 * PT, abs=0.1)  # the distance of the bullets
    moved = _moved(before, after)
    names = list(before)
    at = names.index(anchor.text) + 1
    assert all(moved[n] == 0 for n in names[:at])
    assert all(moved[n] == pytest.approx(0.25 * PT, abs=0.1) for n in names[at:])
    out = load(got.path, tmp_path / "check")
    region = find(out, NEW)
    assert region.textbox_pair and out.text_at(region.textbox_pair) == region.text
    for shape in read_all(out):  # the old copy (VML) stands where the new one does
        assert shape.fallback_y == pytest.approx(shape.y, abs=0.2)
    ids = re.findall(r'<wp:docPr id="(\d+)"', _xml(got.path))
    assert len(ids) == len(set(ids))


def read_all(rmap) -> list:
    from core.writer.shapes import read_shapes

    return read_shapes(rmap).items


def _xml(path: Path) -> str:
    import zipfile

    return zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")


def test_s18_t02_order_of_two_new_lines(tmp_path) -> None:
    """S18-T02: two lines after the same bullet keep the order in which they were approved."""
    cv = make(tmp_path / "cv.docx", MAIN)
    rmap = load(cv, tmp_path / "w")
    got, before, after = _apply(
        cv, tmp_path, insert(rmap, AFTER, "First new line."), insert(rmap, AFTER, "Second one.")
    )
    assert len(got.applied) == 2
    assert after["• Second one."].y - after["• First new line."].y == pytest.approx(18, abs=0.1)
    assert _moved(before, after)["EDUCATION"] == pytest.approx(36, abs=0.1)
    texts = [r.text for r in load(got.path, tmp_path / "o").non_empty()]
    assert texts.index("• First new line.") + 1 == texts.index("• Second one.")


def test_s18_t03_two_columns(tmp_path) -> None:
    """S18-T03."""
    divider = (3.0, 2.8, 4.8, 0.02)
    cv = make(tmp_path / "cv.docx", TWO_COLUMNS, plain=[divider, (0.3, 0.3, 2.5, 6.0)])
    rmap = load(cv, tmp_path / "w")
    plain_before = [s.y for s in read_all(rmap) if not s.text]
    got, before, after = _apply(cv, tmp_path, insert(rmap, AFTER, NEW))
    assert got.applied
    moved = _moved(before, after)
    assert all(moved[line[0]] == 0 for line in SIDEBAR)
    assert moved["EDUCATION"] == moved["References are available on request."] == 18
    plain_after = [s.y for s in read_all(load(got.path, tmp_path / "o")) if not s.text]
    assert [round(b - a) for a, b in zip(plain_before, plain_after, strict=True)] == [18, 0]


def test_s18_t04_long_line(tmp_path) -> None:
    """S18-T04."""
    cv = make(tmp_path / "cv.docx", MAIN)
    long = "Used Kafka to pass about 50k order events a day between the shop and the warehouse."
    got, before, after = _apply(cv, tmp_path, insert(load(cv, tmp_path / "w"), AFTER, long))
    assert got.applied
    extra = after[f"• {long}"].h - before["• Drew icons for 3 mobile apps."].h
    assert extra > 10
    assert _moved(before, after)["EDUCATION"] == pytest.approx(18 + extra, abs=0.1)


def test_s18_t05_no_room(tmp_path) -> None:
    """S18-T05: a Letter page is 11 inches high; the last line ends just above the margin."""
    low = [*MAIN[:-1], (MAIN[-1][0], False, 3.0, 9.9, 4.8)]
    cv = make(tmp_path / "cv.docx", low)
    rmap = load(cv, tmp_path / "w")
    got, _, after = _apply(
        cv, tmp_path, insert(rmap, AFTER, "First new line."), insert(rmap, AFTER, "Second one.")
    )
    assert [o.new_text for o in got.applied] == ["First new line."]
    assert [(o.new_text, why) for o, why in got.skipped] == [
        ("Second one.", "there is no room left on the page")
    ]
    assert "• First new line." in after and "• Second one." not in after


def _panel(tmp_path: Path) -> Path:
    return make(tmp_path / "cv.docx", MAIN, plain=[(2.9, 0.4, 5.0, 3.15)])


def _no_position(tmp_path: Path) -> Path:
    cv = make(tmp_path / "plain.docx", MAIN)
    return change_document(
        cv, tmp_path / "cv.docx",
        lambda x: x.replace('positionV relativeFrom="page"', 'positionV relativeFrom="paragraph"'),
    )  # fmt: skip


def _continued(tmp_path: Path) -> Path:
    more = ("and wrote up what they said", False, 3.0, 1.55, 4.8)
    return make(tmp_path / "cv.docx", [*MAIN[:4], more, *MAIN[4:]])


def _text_outside(tmp_path: Path) -> Path:
    return make(tmp_path / "cv.docx", MAIN, body="A line of normal text.")


@pytest.mark.parametrize(
    ("build", "why"),
    [
        (_panel, "no room"),
        (_no_position, "position"),
        (_continued, "next line"),
        (_text_outside, "outside"),
    ],
)
def test_s18_t06_unsafe_layouts(tmp_path, build, why) -> None:
    """S18-T06: refused with a reason a user understands; the file stays as it was."""
    cv = build(tmp_path)
    got, before, after = _apply(cv, tmp_path, insert(load(cv, tmp_path / "w"), AFTER, NEW))
    assert not got.applied and why in got.skipped[0][1]
    assert set(_moved(before, after).values()) <= {0}
    assert set(before) == set(after)


def test_s18_t06_something_in_the_way(tmp_path) -> None:
    """S18-T06: closing the gap of a dropped bullet would pull the full-width line up into the
    sidebar, so the bullet stays."""
    lines = [*TWO_COLUMNS[:-1], ("References on request.", False, 0.5, 5.6, 7.3)]
    cv = make(tmp_path / "cv.docx", lines)
    address = find(load(cv, tmp_path / "w"), "Drew icons").address
    got, before, after = _apply(cv, tmp_path, EditOp(op="drop", address=address, reason="drop"))
    assert not got.applied and "overlap" in got.skipped[0][1]
    assert set(_moved(before, after).values()) == {0} and set(before) == set(after)


def test_s18_t07_drop(tmp_path) -> None:
    """S18-T07."""
    cv = make(tmp_path / "cv.docx", MAIN)
    rmap = load(cv, tmp_path / "w")
    drop = EditOp(op="drop", address=find(rmap, "Drew icons").address, reason="drop")
    got, before, after = _apply(cv, tmp_path, drop)
    assert got.applied and "• Drew icons for 3 mobile apps." not in after
    moved = _moved(before, after)
    assert moved["• Kept the print archive up to date."] == moved["EDUCATION"] == -18
    assert moved["Junior Designer, Harbour Prints, 2017 to 2020"] == 0

    full = make(tmp_path / "f" / "cv.docx", [*MAIN[:-1], (MAIN[-1][0], False, 3.0, 10.1, 4.8)])
    rmap = load(full, tmp_path / "fw")
    got, _, after = _apply(full, tmp_path / "f", insert(rmap, AFTER, NEW))
    assert not got.applied
    drop = EditOp(op="drop", address=find(rmap, "Drew icons").address, reason="drop")
    got, _, after = _apply(full, tmp_path / "f2", insert(rmap, AFTER, NEW), drop)
    assert len(got.applied) == 2 and f"• {NEW}" in after


@pytest.mark.parametrize(("width", "fits"), [(2.2, True), (0.85, False)])
def test_s18_t08_in_place(tmp_path, width, fits) -> None:
    """S18-T08."""
    lines = [(t, b, x, y, width if t == "Figma, k8s" else w) for t, b, x, y, w in TWO_COLUMNS]
    cv = make(tmp_path / "cv.docx", lines)
    line = find(load(cv, tmp_path / "w"), "k8s")
    op = EditOp(op="rephrase", address=line.address, expected_old_text=line.text,
                new_text="Figma, Kubernetes", reason="synonym")  # fmt: skip
    got, before, after = _apply(cv, tmp_path, op)
    assert bool(got.applied) is fits and ("Figma, Kubernetes" in after) is fits
    assert set(_moved(before, after).values()) == {0}


def test_s18_t13_reads_back(tmp_path) -> None:
    """S18-T13: read again, the new line is a bullet of the same job."""
    cv = make(tmp_path / "cv.docx", TWO_COLUMNS)
    got, _, _ = _apply(cv, tmp_path, insert(load(cv, tmp_path / "w"), AFTER, NEW))
    lines = load(got.path, tmp_path / "o").non_empty()
    at = next(i for i, r in enumerate(lines) if NEW in r.text)
    assert lines[at].is_bullet and lines[at].section == "experience"
    assert AFTER in lines[at - 1].text and "Junior Designer" in lines[at + 1].text


def test_boxes_of_one_paragraph_keep_their_order_and_their_copy(tmp_path) -> None:
    """Many boxes in one paragraph: each keeps its place in the reading order and its own old
    copy. An edit could write into another line's old copy before (found in Stage 18)."""
    lines = [(f"Line number {i}", False, 3.0, 0.3 + 0.25 * i, 4.8) for i in range(30)]
    rmap = load(make(tmp_path / "cv.docx", lines, one_paragraph=True), tmp_path / "w")
    found = rmap.non_empty()
    assert [r.text for r in found] == [line[0] for line in lines]
    assert [rmap.text_at(r.textbox_pair) for r in found] == [r.text for r in found]


@pytest.mark.parametrize("drop_first", [True, False])
def test_s18_t07_drop_the_bullet_a_new_line_follows(tmp_path, drop_first) -> None:
    """S18-T07: the new line takes the place of the bullet it was put under."""
    cv = make(tmp_path / "cv.docx", MAIN)
    rmap = load(cv, tmp_path / "w")
    ops = [
        insert(rmap, AFTER, NEW),
        EditOp(op="drop", address=find(rmap, AFTER).address, reason="drop"),
    ]
    got, before, after = _apply(cv, tmp_path, *(reversed(ops) if drop_first else ops))
    assert len(got.applied) == 2, got.skipped
    old = before["• Ran 25 usability studies with customers."]
    assert old.text not in after and after[f"• {NEW}"].y == pytest.approx(old.y, abs=0.1)
    assert set(_moved(before, after).values()) == {0}
