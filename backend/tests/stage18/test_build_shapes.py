"""S18-T09 to T12: the rendered check, whole builds and the chat with a CV made of shapes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import core.build as build
from core.build import build_cv
from core.config import Settings
from core.render import LayoutReport, Word, check_shapes, pdf_words, shape_check, to_pdf
from core.writer.apply_edits import apply_edits
from tests.stage3.helpers import answer, parse_reply
from tests.stage4.helpers import TODAY, build_llm, job_for
from tests.stage5.helpers import make_engine, replies, say, state_of
from tests.stage18.helpers import TWO_COLUMNS, find, insert, load, make

NEW = "Used Kafka for order events, about 50k a day."


def _words(shapes, *, before: bool) -> list[Word]:
    """What a renderer would print for these shapes, without LibreOffice."""
    out = []
    items = [*shapes.items, *shapes.removed] if before else shapes.items
    for s in items:
        rect = s.before if before else (s.x, s.y, s.w, s.h)
        text = s.old_text if before else s.text
        if rect is None:
            continue
        x = rect[0] + 7
        for token in text.split():
            out.append(Word(s.page, token, x, rect[1] + 4, "Font", 11.0, x + 5 * len(token)))
            x += 5 * len(token) + 3
    return out


@pytest.fixture
def written(tmp_path):
    cv = make(tmp_path / "cv.docx", TWO_COLUMNS)
    op = insert(load(cv, tmp_path / "w"), "Ran 25 usability", NEW)
    got = apply_edits(cv, [op], tmp_path / "out.docx", tmp_path / "work")
    assert got.applied and got.shapes is not None
    return got.shapes


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda w: w, None),
        (lambda w: [replace(w[0], x0=w[0].x0 + 4), *w[1:]], "stay the same"),
        (lambda w: [replace(w[0], font="Other"), *w[1:]], "stay the same"),
        (lambda w: [replace(w[-1], top=w[-1].top - 18), *w[:-1]], "stay the same"),
        (lambda w: w[1:], "stay the same"),
        (lambda w: [*w, replace(w[0], text="extra", top=700.0)], "unexpected"),
        (
            lambda w: [replace(x, top=x.top + 30) if x.text == "Kafka" else x for x in w],
            "does not fit",
        ),
    ],
)
def test_s18_t09_rendered_check(written, damage, problem) -> None:
    """S18-T09."""
    base, edited = _words(written, before=True), _words(written, before=False)
    problems = check_shapes(base, damage(edited), written)
    assert (problems == []) if problem is None else any(problem in p for p in problems)
    assert not any("Kafka" in p or "ROBIN" in p for p in problems)


class _Made:
    """Lets `job_for` use a CV made in the test."""

    def __init__(self, path: Path) -> None:
        self.file = path

    def path(self, name: str) -> Path:
        return self.file


@pytest.mark.needs_lo
@pytest.mark.parametrize("name", ["cv_canva_style", "two_columns", "two_columns_long"])
async def test_s18_t10_whole_build(cv_fixtures, tmp_path, name) -> None:
    """S18-T10."""
    source = cv_fixtures
    if name != "cv_canva_style":
        panel, divider = (0.3, 0.3, 2.5, 6.0), (3.0, 2.8, 4.8, 0.02)
        source = _Made(make(tmp_path / "cv.docx", TWO_COLUMNS, plain=[panel, divider]))
    job = await job_for(source, tmp_path, name)
    text = NEW
    if name == "two_columns_long":
        text = (
            "Used Kafka to pass about 50k order events a day between the shop and the warehouse, "
            "so that stock levels were right within a few seconds."
        )
        job.approved[0] = job.approved[0].model_copy(update={"text": text})
    got = await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "o", today=TODAY)
    assert got.status == "ok", got.notes
    assert got.docx is not None and got.pdf is not None and got.pages == got.base_pages == 1
    assert any(o.op == "insert" for o in got.applied), got.notes
    assert any("moved the lines below" in n for n in got.notes)
    printed = " ".join(w.text for w in pdf_words(got.pdf))
    assert "".join(text.split()) in "".join(printed.split())


@pytest.mark.needs_lo
async def test_s18_t10_check_sees_a_real_overflow(tmp_path) -> None:
    """S18-T10: a shape that is too small for its text is noticed in the real rendering."""
    cv = make(tmp_path / "cv.docx", TWO_COLUMNS)
    op = insert(load(cv, tmp_path / "w"), "Ran 25 usability", NEW)
    got = apply_edits(cv, [op], tmp_path / "out.docx", tmp_path / "work")
    base = await to_pdf(cv, tmp_path / "a", Settings())
    pdf = await to_pdf(got.path, tmp_path / "b", Settings())
    assert (await shape_check(base, pdf, got.shapes, tmp_path / "c")).ok
    new = next(s for s in got.shapes.items if s.before is None)
    new.w = 60.0  # as if the design had given it this little room
    assert not (await shape_check(base, pdf, got.shapes, tmp_path / "d")).ok


async def test_s18_t11_failed_check(tmp_path, monkeypatch) -> None:
    """S18-T11."""
    job = await job_for(_Made(make(tmp_path / "cv.docx", TWO_COLUMNS)), tmp_path, "made")

    async def render(docx, folder, settings):
        folder.mkdir(parents=True, exist_ok=True)
        pdf = folder / "x.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        return pdf, 1

    async def check(base, pdf, shapes, work):
        return LayoutReport(["a changed line does not fit its place"] if shapes.changed else [])

    monkeypatch.setattr(build, "_render", render)
    monkeypatch.setattr(build, "shape_check", check)
    got = await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "o", today=TODAY)
    assert got.status == "ok" and got.docx is not None
    assert any("couldn't add" in n and "Kafka" in n for n in got.notes)
    assert not any(o.op == "insert" for o in got.applied)
    with pytest.raises(StopIteration):
        find(load(got.docx, tmp_path / "r"), "Kafka")

    async def never(*args):
        return LayoutReport(["the number of pages changed"])

    monkeypatch.setattr(build, "shape_check", never)
    got = await build_cv(
        job, build_llm(), Settings(), tmp_path / "w2", tmp_path / "o2", today=TODAY
    )
    assert got.status == "failed" and got.docx is None and "layout" in got.notes[-1]


@pytest.mark.needs_lo
async def test_s18_t12_chat(cv_fixtures, tmp_path) -> None:
    """S18-T12."""
    engine = make_engine(tmp_path)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text(encoding="utf-8")
    events = await say(engine, jd, [str(cv_fixtures.path("cv_canva_style"))])
    assert not any("can't make a tailored file" in t for t in replies(events))
    assert not state_of(engine).analysis_only
    kafka = next(i.number for i in state_of(engine).view.items if i.text == "Kafka")
    said = "Kafka: yes, at Lumen Studio for order events, about 50k a day"
    parsed = answer(
        kafka,
        where="Lumen Studio",
        what="order events",
        scale="about 50k a day",
        level="production",
    )
    engine.ctx.llm.queue("parse_answers", parse_reply(parsed))
    await say(engine, said)
    events = await say(engine, "go ahead")
    assert "Here's what I'll add" in replies(events)[-1]
    assert "reorder" not in replies(events)[-1]  # never done in a CV made of shapes
    events = await say(engine, "approve, give me docx")
    files = [Path(e.path) for e in events if e.type == "file"]
    docx = next((f for f in files if f.suffix == ".docx"), None)
    assert docx is not None, replies(events)
    lines = [r.text for r in load(docx, tmp_path / "r").non_empty()]
    assert any(t.startswith("• ") and "Kafka" in t for t in lines), lines


@pytest.mark.parametrize("shapes", [True, False])
async def test_dropping_a_bullet_keeps_the_new_line_under_it(
    cv_fixtures, tmp_path, monkeypatch, shapes
) -> None:
    """The user drops the bullet that an approved line was put under: the line stays (it was
    lost without a word in every CV before; found in Stage 18)."""
    source = _Made(make(tmp_path / "cv.docx", TWO_COLUMNS)) if shapes else cv_fixtures
    job = await job_for(source, tmp_path, "cv_single_column")
    target = next(a.target_address for a in job.approved if a.target_address)
    assert target is not None
    job.drop = [target]

    async def render(docx, folder, settings):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "x.pdf").write_bytes(b"%PDF-1.4")
        return folder / "x.pdf", 1

    async def fine(*args, **kwargs):
        return LayoutReport([])

    monkeypatch.setattr(build, "_render", render)
    monkeypatch.setattr(build, "shape_check", fine)
    monkeypatch.setattr(build, "layout_check", fine)
    dropped = load(job.baseline, tmp_path / "r0").text_at(target)
    got = await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "o", today=TODAY)
    assert got.docx is not None, got.notes
    lines = [r.text for r in load(got.docx, tmp_path / "r").non_empty()]
    assert dropped not in lines and any("Kafka" in t for t in lines)
