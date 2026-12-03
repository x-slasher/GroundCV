"""Stage 10 helpers: a delivered session through the real engine (FakeLLM, keyword router),
with the document build replaced by a recorder so no LibreOffice is needed."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from conversation.engine import Engine
from conversation.states import State
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import make_engine, say, state_of

KAFKA_ANSWER = answer(
    10,
    where="Company B",
    what="order events",
    scale="about 50k a day",
    level="production",
    text="10 yes, order events at Company B, about 50k a day",
)


def record_builds(monkeypatch) -> list:
    """Replace the document build (core.build.build_cv) with a recorder. BuildCvTool.run and
    everything around it stay real, so the change list and the session updates are tested."""
    jobs: list = []

    async def fake_build(job, llm, settings, work, out, **kwargs):
        jobs.append(job)
        out.mkdir(parents=True, exist_ok=True)
        docx = Path(out) / "cv_tailored.docx"
        docx.write_bytes(b"PK")
        return SimpleNamespace(
            status="ok",
            docx=docx,
            pdf=None,
            pages=1,
            base_pages=1,
            notes=[],
            options=[],
            applied=[],
        )

    monkeypatch.setattr("core.build.build_cv", fake_build)
    return jobs


def route_as(engine: Engine, intent: str, text: str) -> None:
    """The next routing call returns this one intent (the keyword router cannot tell a
    free-form change request from an answer)."""
    engine.ctx.llm.queue(
        "route", {"intents": [{"intent": intent, "text": text, "items": [], "option": ""}]}
    )


def step(action: str = "call", **fields) -> dict:
    return {"action": action, **fields}


async def delivered(tmp_path, cv_fixtures, monkeypatch, *, agent: bool = True):
    """A session that reached DELIVERED with one Kafka answer approved (a Company B bullet and
    the Kafka skill). Terraform (item 12) is still unanswered."""
    engine = make_engine(tmp_path)
    engine.ctx.settings = engine.ctx.settings.model_copy(update={"agent": agent})
    jobs = record_builds(monkeypatch)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    await say(engine, jd, [str(cv_fixtures.path("cv_reference"))])
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(9, "no"), KAFKA_ANSWER, answer(11, "no"))
    )
    await say(engine, "9 no, 10 yes order events at Company B about 50k a day, 11 no")
    await say(engine, "go ahead")
    assert state_of(engine).conv_state == State.PROPOSE_ADDITIONS
    await say(engine, "approve")
    assert state_of(engine).conv_state == State.DELIVERED, state_of(engine).conv_state
    return engine, jobs


def bullet_item(engine: Engine):
    return next(i for i in state_of(engine).approved if i.kind == "bullet")


def skill_item(engine: Engine):
    return next(i for i in state_of(engine).approved if i.kind == "skill")
