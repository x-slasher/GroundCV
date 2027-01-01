"""S19-T13 (needs_lo): a PDF CV through a whole session, with the real reader and LibreOffice."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from conversation.states import State
from core.ingest.region_map import build_region_map
from core.render import to_pdf
from core.writer.validate import validate_docx
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import make_engine, replies, say, state_of
from tests.stage5.test_session_lo import BULK

LINE = "Processed order events on Kafka, about 50k a day."


def _texts(docx: Path, work: Path) -> list[str]:
    from core.docx_package import DocxPackage

    return [r.text for r in build_region_map(DocxPackage.open(docx, work)).regions]


@pytest.mark.needs_lo
async def test_s19_t13_pdf_cv_to_tailored_files(cv_fixtures, tmp_path) -> None:
    """S19-T13: the Word CV printed to PDF, uploaded with the job post, accepted, answered and
    approved gives a valid tailored DOCX and a PDF; the uploaded PDF stays byte-identical."""
    pdf = await to_pdf(cv_fixtures.path("cv_reference"), tmp_path / "printed")
    before = hashlib.sha256(pdf.read_bytes()).hexdigest()
    engine = make_engine(tmp_path)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()

    events = await say(engine, jd, [str(pdf)])
    copy = next(Path(e.path) for e in events if e.type == "file")
    picture = next(Path(e.path) for e in events if e.type == "preview")
    assert copy.suffix == ".docx" and picture.stat().st_size > 1000
    assert state_of(engine).jd_waiting and state_of(engine).view is None
    validate_docx(copy)

    events = await say(engine, "Yes, use it")
    assert any(e.kind == "results" for e in events), replies(events)
    view = state_of(engine).view
    number = {i.text: i.number for i in view.items}
    print("score from the PDF:", state_of(engine).score.score)
    assert number["Kafka"] == 10 and number["Team leadership"] == 9  # as from the Word file

    engine.ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(
                10,
                where="company B",
                what="order events",
                scale="about 50k a day",
                level="production",
            ),
            answer(12, "no"),
            answer(9, what="led 4 devs on the payments project", level="led"),
            count=[next(n for t, n in number.items() if t.startswith("BSc"))],
        ),
    )
    await say(engine, BULK)
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(9, where="company B")))
    await say(engine, "company B")
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(11, kind="skill", level="used", text="only locally"))
    )
    events = await say(engine, "only locally")
    assert any(e.kind == "additions" for e in events), replies(events)

    events = await say(engine, "approve")
    assert state_of(engine).conv_state == State.DELIVERED, replies(events)
    files = {Path(e.path).suffix: Path(e.path) for e in events if e.type == "file"}
    assert set(files) == {".docx", ".pdf"} and files[".pdf"].stat().st_size > 1000
    validate_docx(files[".docx"])
    texts = _texts(files[".docx"], tmp_path / "check")
    assert LINE in texts
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == before
