"""S5-T14, T15, T22 (needs_lo) and S5-L01, L02 (live): full sessions through the engine."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from conversation.states import State
from core.writer.validate import validate_docx
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import make_engine, replies, say, state_of

BULK = (
    "10 yes, at company B for order events, about 50k a day. 12 no. "
    "9 i led 4 devs on the payments project. and yes count the degree"
)
PROFILE = (
    "Roles from your CV:\n- Senior Backend Engineer at Company B\n- Backend Engineer at "
    "Company A\nSkills listed: Python, SQL, Docker, Git, AWS"
)


def _jd(cv_fixtures) -> str:
    return (cv_fixtures.dir / "jd_reference.txt").read_text()


async def _reference_session(engine, cv_fixtures) -> list:
    """PLAN 7.5 scripted: results, bulk answers with a follow-up, additions, approval, PDF."""
    shape = []
    events = await say(engine, _jd(cv_fixtures), [str(cv_fixtures.path("cv_reference"))])
    shape.append(("results", events))
    view = state_of(engine).view
    degree = next(i.number for i in view.items if i.text.startswith("BSc"))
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
            count=[degree],
        ),
    )
    events = await say(
        engine,
        BULK,
    )
    shape.append(("followup", events))
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(9, where="company B")))
    events = await say(engine, "company B")
    shape.append(("followup2", events))
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(11, kind="skill", level="used", text="only locally"))
    )
    events = await say(engine, "only locally")
    shape.append(("additions", events))
    events = await say(engine, "approve, give me pdf")
    shape.append(("delivery", events))
    return shape


@pytest.mark.needs_lo
async def test_s5_t14_reference_session(cv_fixtures, tmp_path) -> None:
    """S5-T14: the reference session reaches DELIVERED with a valid PDF, and the replies follow
    the expected shape: progress, results, follow-up, additions, delivery."""
    engine = make_engine(tmp_path)
    shape = await _reference_session(engine, cv_fixtures)
    results = shape[0][1]
    assert results[0].type == "progress" and results[1].kind == "results"
    assert results[1].text.startswith("Your match is 6.7/10")
    assert "8/10" in " ".join(replies(shape[1][1])) and "Where did you use" in " ".join(
        replies(shape[1][1])
    )
    assert "8.5/10" in " ".join(replies(shape[2][1]))
    adds = [e for e in shape[3][1] if e.kind == "additions"]
    assert adds and "Here's what I'll add" in adds[0].text and "Kubernetes" in adds[0].text
    delivery = shape[4][1]
    files = [e.path for e in delivery if e.type == "file"]
    assert state_of(engine).conv_state == State.DELIVERED
    assert len(files) == 1 and files[0].endswith(".pdf") and Path(files[0]).stat().st_size > 1000
    assert any(e.type == "preview" for e in delivery)
    assert "Done. Still 1 page" in replies(delivery)[-1]
    changes = await say(engine, "what did you change?")
    listed = [e for e in changes if e.kind == "changes"]
    assert listed and "Added:" in listed[0].text and "Kafka" in listed[0].text


@pytest.mark.needs_lo
async def test_s5_t15_drop_bullet_after_delivery(cv_fixtures, tmp_path) -> None:
    """S5-T15: after delivery, "drop bullet 4" goes through edit, checks and re-delivery."""
    engine = make_engine(tmp_path)
    await _reference_session(engine, cv_fixtures)
    state = state_of(engine)
    state.format = "docx"
    engine.ctx.sessions.save(state)
    bank = engine.ctx.profile.load_fact_bank()
    fourth = [f for f in bank.by_kind("bullet") if f.source == "cv"][3]
    events = await say(engine, "drop bullet 4")
    files = [e.path for e in events if e.type == "file"]
    assert state_of(engine).conv_state == State.DELIVERED and files
    validate_docx(Path(files[0]))
    from core.docx_package import DocxPackage
    from core.ingest.region_map import build_region_map

    texts = [
        r.text for r in build_region_map(DocxPackage.open(Path(files[0]), tmp_path / "c")).regions
    ]
    assert fourth.text not in texts


@pytest.mark.needs_lo
async def test_s5_t22_page_budget_question(cv_fixtures, tmp_path, monkeypatch) -> None:
    """S5-T22: the page-budget question comes with quick replies; both choices deliver."""
    import core.build as build

    real_render = build._render

    async def render(docx, folder, settings):
        pdf, pages = await real_render(docx, folder, settings)
        return pdf, pages + (
            1 if docx.name.startswith("trial") and "order events" in _text(docx, folder) else 0
        )

    def _text(docx, folder):
        from core.docx_package import DocxPackage
        from core.ingest.region_map import build_region_map

        return " ".join(
            r.text for r in build_region_map(DocxPackage.open(docx, folder / "t")).regions
        )

    monkeypatch.setattr(build, "_render", render)
    monkeypatch.setattr(build, "drop_candidates", lambda *a, **k: [])
    for choice, expect in (
        ("keep the extra page", "2 pages, up from 1"),
        ("remove 1", "Still 1 page"),
    ):
        engine = make_engine(tmp_path / choice.replace(" ", "_"))
        await say(engine, _jd(cv_fixtures), [str(cv_fixtures.path("cv_reference"))])
        engine.ctx.llm.queue(
            "parse_answers",
            parse_reply(
                answer(
                    10,
                    where="company B",
                    what="order events",
                    scale="about 50k a day",
                    level="production",
                )
            ),
        )
        await say(engine, "10 yes at company B for order events, about 50k a day")
        await say(engine, "go ahead")
        events = await say(engine, "approve")
        quick = [e for e in events if e.type == "quick_replies"]
        assert quick and quick[-1].options[0] == "Keep the extra page"
        events = await say(engine, choice)
        assert state_of(engine).conv_state == State.DELIVERED
        assert f"Done. {expect}." in replies(events)[-1]


@pytest.mark.live
@pytest.mark.needs_lo
async def test_s5_l01_reference_session_live(cv_fixtures, tmp_path) -> None:
    """S5-L01: the reference session against the real model reaches DELIVERED; total and
    per-step times are printed for PROGRESS.md."""
    from conversation.engine import Engine
    from core.app_context import build_app_context
    from core.store.profile import Profile
    from core.store.session import FileSessionStore
    from core.tools import ToolContext

    app = build_app_context()
    ctx = ToolContext(
        app.llm,
        app.settings,
        Profile(app.settings, home=tmp_path / "home"),
        FileSessionStore(tmp_path / "sessions"),
    )
    engine = Engine(ctx)
    timings = {}
    steps = [
        ("results", _jd(cv_fixtures), [str(cv_fixtures.path("cv_reference"))]),
        (
            "answers",
            BULK,
            [],
        ),
        ("followup", "company B", []),
        ("kubernetes", "11: only locally", []),
        ("approve", "go ahead", []),
        ("deliver", "approve, give me pdf", []),
    ]
    for name, message, files in steps:
        started = time.monotonic()
        events = await say(engine, message, files)
        timings[name] = round(time.monotonic() - started, 1)
        print(name, timings[name], replies(events)[-1][:120] if replies(events) else "")
        if state_of(engine).conv_state == State.DELIVERED:
            break
    print("timings", timings, "total", round(sum(timings.values()), 1))
    assert state_of(engine).conv_state == State.DELIVERED
    await app.aclose()


@pytest.mark.live
async def test_s5_l02_career_answers_live(cv_fixtures, tmp_path) -> None:
    """S5-L02: five career questions answered by the real model contain no claims about the
    user beyond the profile, checked by the verifier on every sentence that makes one."""
    import re

    from core.app_context import build_app_context
    from core.tools import _USER_CLAIM, answer_career, load_configured_nli
    from core.verify import verify_line

    app = build_app_context()
    jd = _jd(cv_fixtures)
    questions = [
        "How should I prepare for this interview?",
        "What does 'Kubernetes in production' mean in this job post?",
        "Should I apply even though I don't have Kafka?",
        "How do I explain my move from Company A to Company B?",
        "What salary should I ask for?",
    ]
    nli = load_configured_nli(app.settings)
    bad, removed = [], 0
    for question in questions:
        out = await answer_career(app.llm, question, PROFILE, jd, app.settings)
        removed += out.removed
        assert out.text.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", out.text):
            if _USER_CLAIM.search(sentence):
                verdict = await verify_line(sentence, [PROFILE], app.llm, nli=nli)
                if not verdict.ok:
                    bad.append(sentence)
    print(f"unsupported sentences removed by the career tool: {removed}")
    await app.aclose()
    assert bad == [], bad
