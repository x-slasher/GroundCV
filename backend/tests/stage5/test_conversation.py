"""Stage 5 conversation tests (fast, FakeLLM)."""

from __future__ import annotations

import ast
import asyncio
import time
from pathlib import Path

import pytest

from conversation.context import resolve_numbers, rewrite_references
from conversation.reply import WORD_LIMIT, compose, problems
from conversation.states import BadTransition, State, check_transition
from core.llm import LLMUnavailable
from core.store.cleanup import cleanup
from core.store.session import SessionState
from tests.stage5.helpers import make_engine, replies, say, state_of
from tests.stage18.helpers import grouped

JD_NAME = "jd_reference.txt"


def _jd(cv_fixtures) -> str:
    return (cv_fixtures.dir / JD_NAME).read_text()


def _cv(cv_fixtures, name="cv_reference") -> str:
    return str(cv_fixtures.path(name))


async def test_s5_t01_any_input_order(cv_fixtures, tmp_path) -> None:
    """S5-T01: CV then JD, JD then CV, and both in one message reach SHOW_RESULT (GAP_QA when
    there are gaps to ask about)."""
    after = (State.SHOW_RESULT, State.GAP_QA)
    a = make_engine(tmp_path / "a")
    first = await say(a, "", [_cv(cv_fixtures)])
    assert "paste the job post" in replies(first)[0] and state_of(a).conv_state == State.WAIT_INPUT
    events = await say(a, _jd(cv_fixtures))
    assert state_of(a).conv_state in after and any(e.kind == "results" for e in events)

    b = make_engine(tmp_path / "b")
    first = await say(b, _jd(cv_fixtures))
    assert "upload your CV" in replies(first)[0]
    await say(b, "", [_cv(cv_fixtures)])
    assert state_of(b).conv_state in after

    c = make_engine(tmp_path / "c")
    events = await say(c, _jd(cv_fixtures), [_cv(cv_fixtures)])
    assert state_of(c).conv_state in after
    assert any(e.type == "progress" for e in events)
    assert events[[e.type for e in events].index("reply")].text.startswith("Your match is 6.7/10")


async def test_s5_t02_returning_user_needs_only_a_jd(cv_fixtures, tmp_path) -> None:
    """S5-T02 (R1): with a stored profile and base CV a JD alone reaches the results; the build
    uses the stored base CV."""
    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    assert engine.ctx.profile.load_base_cv() is not None
    fresh = make_engine(tmp_path)  # a new session, same profile folder
    fresh.ctx.sessions.clear()
    events = await say(fresh, _jd(cv_fixtures))
    assert any(e.kind == "results" for e in events)
    assert state_of(fresh).conv_state in (State.SHOW_RESULT, State.GAP_QA)
    assert state_of(fresh).cv_path is None  # nothing uploaded in this session


async def test_s5_t03_answers_plus_correction(cv_fixtures, tmp_path) -> None:
    """S5-T03: one message with answers to three items plus a correction gives four intents,
    all applied."""
    from tests.stage3.helpers import answer, parse_reply

    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    engine.ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(
                10,
                where="Company B",
                what="order events",
                scale="about 50k a day",
                level="production",
            ),
            answer(12, "no"),
            answer(11, kind="skill", level="used"),
        ),
    )
    engine.ctx.llm.queue(
        "parse_correction",
        {"is_correction": True, "role": "Company B", "field": "end", "value": "2024"},
    )
    events = await say(
        engine, "10 yes at Company B, 11 only locally, 12 no. I left Company B in 2024"
    )
    state = state_of(engine)
    keys = {a.key: a.status for a in state.answers}
    assert keys == {"kafka": "yes", "terraform": "no", "kubernetes": "yes"}
    assert state.corrections and state.corrections[0].new == "2024"
    assert any("Change" in r for r in replies(events))


def test_s5_t04_references() -> None:
    """S5-T04: "the second one" and "item 4" resolve to the right numbers."""
    shown = [9, 10, 11, 12]
    assert resolve_numbers("yes to the second one", shown) == [10]
    assert resolve_numbers("item 4 and the last one", shown) == [4, 12]
    assert rewrite_references("the first one: yes", shown) == "item 9: yes"
    assert resolve_numbers("the fifth one", shown) == []


async def test_s5_t05_t06_url_and_pdf(cv_fixtures, tmp_path) -> None:
    """S5-T05: a bare URL gets a request to paste the text, state stays WAIT_INPUT.
    S5-T06: a PDF upload gets a polite request for the DOCX."""
    engine = make_engine(tmp_path)
    events = await say(engine, "https://jobs.example.com/view/123")
    assert (
        "paste the text" in replies(events)[0] and state_of(engine).conv_state == State.WAIT_INPUT
    )
    pdf = tmp_path / "cv.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    events = await say(engine, "", [str(pdf)])
    assert ".docx" in replies(events)[0]


async def test_s5_t07_career_question_and_redirect(cv_fixtures, tmp_path) -> None:
    """S5-T07 (R27, R55): a career question goes to the career prompt with the profile summary,
    the current JD in delimiters and the no-new-facts rule; an unrelated one gets the redirect."""
    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    engine.ctx.llm.queue("career", {"text": "Prepare stories about your backend work."})
    events = await say(engine, "How should I prepare for this interview?")
    assert replies(events)[-1] == "Prepare stories about your backend work."
    (call,) = engine.ctx.llm.calls_for("career")
    system, user = call.messages[0]["content"], call.messages[1]["content"]
    assert "Never state anything about the person beyond" in system
    assert "<profile>" in user and "<job_description>" in user and "Kafka" in user
    assert "Mentored two junior developers" not in user  # bullets are not in the summary
    weather = await say(engine, "what's the weather?")
    assert replies(weather) == [
        "I can only help with your CV and job applications. Want to work on one?"
    ]


async def test_s5_t08_t10_pushback_and_title(cv_fixtures, tmp_path) -> None:
    """S5-T08: pushback cases (conflict question, unsupported edit, title change, career,
    redirect). S5-T10: a title change, even as a correction, is declined and nothing changes."""
    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    before = engine.ctx.profile.load_fact_bank()
    events = await say(engine, "Please change my job title at Company B to CTO")
    assert "job titles exactly" in replies(events)[0]
    engine.ctx.llm.queue(
        "parse_correction",
        {"is_correction": True, "role": "Company B", "field": "title", "value": "CTO"},
    )
    from tests.stage5.helpers import keyword_route

    engine.ctx.llm.queue(
        "route",
        {
            "intents": [
                {
                    "intent": "correct_fact",
                    "text": "my role at Company B was CTO",
                    "items": [],
                    "option": "",
                }
            ]
        },
    )
    events = await say(engine, "my role at Company B was CTO")
    assert "job titles exactly" in replies(events)[0]
    assert engine.ctx.profile.load_fact_bank() == before
    del keyword_route
    state = state_of(engine)
    state.conv_state = State.DELIVERED.value
    engine.ctx.sessions.save(state)
    events = await say(engine, "change it to say I know Rust")
    assert "Where and when" in replies(events)[0]


async def test_s5_t09_reply_rules() -> None:
    """S5-T09: replies stay under 80 words except exempt types; a too-long or banned-term reply
    is regenerated once, then trimmed and cleaned."""
    from core.llm_fake import FakeLLM

    long = " ".join(["word"] * 120) + ". The fact bank and pipeline are ready."
    fake = FakeLLM().queue("reply", {"text": long}).queue("reply", {"text": long})
    text = await compose(fake, "answers", "facts", "fallback")
    assert len(fake.calls_for("reply")) == 2
    assert "<problems>" in fake.calls_for("reply")[1].messages[1]["content"]
    assert len(text.split()) <= WORD_LIMIT and problems(text, "answers") == []
    good = FakeLLM().queue("reply", {"text": "Got it. Your score is now 8/10."})
    assert await compose(good, "answers", "x", "y") == "Got it. Your score is now 8/10."
    assert problems(" ".join(["w"] * 200), "results") == []


async def test_s5_t11_letters(cv_fixtures, tmp_path) -> None:
    """S5-T11: the cover letter asks for the company when missing; the DOCX opens; every claim
    passes the verifier. The email has subject and body and no send action exists."""
    import docx

    engine = make_engine(tmp_path)
    jd = _jd(cv_fixtures).split("\n", 1)[1]  # no company on the first line
    await say(engine, jd, [_cv(cv_fixtures)])
    events = await say(engine, "Can you write a cover letter?")
    assert "Which company" in replies(events)[-1]
    bank = engine.ctx.profile.load_fact_bank()
    pid = next(f.id for f in bank.facts if "REST APIs" in f.text)
    letter = {
        "subject": "",
        "paragraphs": [
            {
                "sentences": [
                    {
                        "text": "Acme Commerce needs strong Python skills.",
                        "about": "employer",
                        "fact_ids": [],
                    },
                    {
                        "text": "I built REST APIs in Python and PostgreSQL for payments.",
                        "about": "user",
                        "fact_ids": [pid],
                    },
                    {
                        "text": "I have led teams of fifty engineers.",
                        "about": "user",
                        "fact_ids": [],
                    },
                ]
            }
        ],
    }
    engine.ctx.llm.queue("cover_letter", letter).queue("cover_letter", letter)
    events = await say(engine, "Acme Commerce")
    files = [e.path for e in events if e.type == "file"]
    assert files and Path(files[0]).is_file()
    text = " ".join(p.text for p in docx.Document(files[0]).paragraphs)
    assert (
        "I built REST APIs" in text
        and "fifty engineers" not in text
        and "Dear Hiring Manager" in text
    )

    mail = {"subject": "Application: Senior Backend Engineer", "paragraphs": letter["paragraphs"]}
    engine.ctx.llm.queue("email", mail).queue("email", mail)
    events = await say(engine, "and an email please")
    body = [e for e in events if e.kind == "email"][0].text
    assert body.startswith("Subject: Application") and "fifty" not in body
    import core.tools as tools

    assert not any("send" in name for name in tools.REGISTRY)


async def test_s5_t12_t13_expiry_and_new_jd(cv_fixtures, tmp_path) -> None:
    """S5-T12: expiry after 24 h 1 min deletes every session artifact, profile untouched.
    S5-T13: a new JD replaces the previous job's data immediately."""
    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    state = state_of(engine)
    first_requirements = [r.text for r in state.requirements]
    from tests.stage3.helpers import jd_reply

    engine.ctx.llm.respond(
        "extract_jd", lambda m: jd_reply([("Go", "must", "skill"), ("Rust", "nice", "skill")])
    )
    await say(engine, "Platform Engineer, Example Two\n\n" + _jd(cv_fixtures).split("\n", 1)[1])
    state = state_of(engine)
    assert [r.text for r in state.requirements] == ["Go", "Rust"] != first_requirements
    assert state.answers == [] and state.proposals == []

    session = engine.ctx.settings.home_dir / "sessions" / "default"
    (session / "output").mkdir(exist_ok=True)
    (session / "output" / "cv.pdf").write_bytes(b"x")
    assert cleanup(engine.ctx.settings, now=time.time() + 23 * 3600) == []
    assert cleanup(engine.ctx.settings, now=time.time() + 24 * 3600 + 61) == ["default"]
    assert not session.exists()
    assert (
        engine.ctx.profile.load_fact_bank() is not None
        and engine.ctx.profile.load_base_cv() is not None
    )


async def test_s5_t16_profile_commands(cv_fixtures, tmp_path) -> None:
    """S5-T16: "what do you know about me?" lists facts and answers; "forget Kafka" and
    "delete my profile" work after confirmation."""
    from core.schemas import Answer

    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    engine.ctx.profile.save_answer(
        Answer(key="kafka", requirement_text="Kafka", level="used", where="Company B")
    )
    events = await say(engine, "what do you know about me?")
    text = [e for e in events if e.kind == "profile"][0].text
    assert "Company B" in text and "Kafka" in text
    events = await say(engine, "forget Kafka")
    assert "Forget everything" in replies(events)[0] and engine.ctx.profile.get_answer("kafka")
    await say(engine, "yes")
    assert engine.ctx.profile.get_answer("kafka") is None
    await say(engine, "delete my profile")
    assert engine.ctx.profile.load_fact_bank() is not None
    events = await say(engine, "yes")
    assert "deleted" in replies(events)[0]
    assert engine.ctx.profile.load_fact_bank() is None and engine.ctx.profile.load_base_cv() is None


async def test_s5_t17_tracked_changes(cv_fixtures, tmp_path) -> None:
    """S5-T17 (R10): results arrive with no question first and note that changes were read as
    accepted; a "no" leaves analysis only and no file."""
    engine = make_engine(tmp_path)
    events = await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures, "cv_tracked_changes")])
    first_reply = next(e for e in events if e.type == "reply")
    assert first_reply.kind == "results" and "tracked changes" in first_reply.text
    events = await say(engine, "Please don't accept the tracked changes")
    assert "won't accept the tracked changes" in replies(events)[0]
    events = await say(engine, "approve")
    events += await say(engine, "approve")
    assert not any(e.type == "file" for e in events)
    assert state_of(engine).analysis_only


async def test_s5_t18_uneditable_cv(cv_fixtures, tmp_path) -> None:
    """S5-T18: a CV made of grouped shapes gives results and gap questions, then explains that
    a tailored file is not possible, and still offers the cover letter and email."""
    engine = make_engine(tmp_path)
    cv = grouped(cv_fixtures.path("cv_canva_style"), tmp_path / "grouped.docx")
    events = await say(engine, _jd(cv_fixtures), [str(cv)])
    texts = replies(events)
    assert texts[0].startswith("Your match is")
    assert any("can't make a tailored file" in t and "cover letter" in t for t in texts)
    events = await say(engine, "approve")
    events += await say(engine, "approve")
    assert not any(e.type == "file" for e in events)


async def test_s5_t19_stop_during_analysis(cv_fixtures, tmp_path) -> None:
    """S5-T19 (R30): a stop during ANALYZING cancels the call, leaves no partial results and
    enters PAUSED with both inputs kept; "try again" completes the analysis."""
    engine = make_engine(tmp_path)
    started = asyncio.Event()

    async def slow(messages):
        started.set()
        await asyncio.sleep(30)

    real_chat = engine.ctx.llm.chat
    calls = {"n": 0}

    async def chat(name, *args, **kwargs):
        if name == "extract_jd" and calls["n"] == 0:
            calls["n"] += 1
            started.set()
            await asyncio.sleep(30)
        return await real_chat(name, *args, **kwargs)

    engine.ctx.llm.chat = chat  # type: ignore[method-assign]
    events = []

    async def run():
        async for e in engine.handle("default", _jd(cv_fixtures), [_cv(cv_fixtures)]):
            events.append(e)

    task = asyncio.create_task(run())
    await asyncio.wait_for(started.wait(), 10)
    assert engine.stop()
    await asyncio.wait_for(task, 10)
    state = state_of(engine)
    assert state.conv_state == State.PAUSED and state.view is None and state.requirements == []
    assert "Stopped" in replies(events)[-1] and state.interrupted["step"] == "analyze"
    del slow
    events = await say(engine, "try again")
    assert state_of(engine).conv_state in (State.SHOW_RESULT, State.GAP_QA)
    assert any(e.kind == "results" for e in events)


async def test_s5_t20_ollama_failures(cv_fixtures, tmp_path) -> None:
    """S5-T20: one failure is retried silently; two failures give a plain reply with the state
    unchanged, and "try again" completes the step."""
    engine = make_engine(tmp_path)
    engine.ctx.llm.queue("extract_jd", LLMUnavailable("down"))
    events = await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    assert any(e.kind == "results" for e in events)

    engine2 = make_engine(tmp_path / "two")
    engine2.ctx.sessions.clear()
    engine2.ctx.llm.queue("extract_jd", LLMUnavailable("down")).queue(
        "extract_jd", LLMUnavailable("down")
    )
    events = await say(engine2, _jd(cv_fixtures), [_cv(cv_fixtures)])
    assert "couldn't reach the language model" in replies(events)[-1]
    assert state_of(engine2).view is None
    events = await say(engine2, "try again")
    assert any(e.kind == "results" for e in events)


async def test_s5_t21_jd_checks(cv_fixtures, tmp_path) -> None:
    """S5-T21: short, non-English and multi-job JDs each get their reply; no analysis runs."""
    from tests.stage2.test_jd import SPANISH

    engine = make_engine(tmp_path)
    await say(engine, "", [_cv(cv_fixtures)])
    short = (
        "Backend engineer needed. Requirements: Python, Go, and Kafka experience. Apply now please."
    )
    engine.ctx.llm.queue(
        "route", {"intents": [{"intent": "new_jd", "text": short, "items": [], "option": ""}]}
    )
    events = await say(engine, short)
    assert "looks short" in replies(events)[-1]
    events = await say(engine, SPANISH + " " + SPANISH)
    assert "English only" in replies(events)[-1]
    engine.ctx.llm.queue(
        "jd_check", {"multiple": True, "titles": ["Backend Engineer", "Data Analyst"]}
    )
    events = await say(engine, _jd(cv_fixtures))
    assert "several jobs" in replies(events)[-1] and "Data Analyst" in replies(events)[-1]
    assert engine.ctx.llm.calls_for("extract_jd") == [] and state_of(engine).view is None


def test_s5_t23_conversation_imports() -> None:
    """S5-T23 (R29): conversation/ imports from core only the allowed modules."""
    allowed = {
        "core.tools",
        "core.llm",
        "core.schemas",
        "core.budget",
        "core.config",
        "core.logging",
        "core.store.session",
        "core.tracing",
    }
    for path in Path("conversation").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if name.startswith("core"):
                    assert name in allowed, f"{path}: {name}"


async def test_s5_t24_busy_reply(cv_fixtures, tmp_path) -> None:
    """S5-T24 (R41): a second message while a step runs gets the busy reply and is not
    processed."""
    engine = make_engine(tmp_path)
    gate = asyncio.Event()
    real_chat = engine.ctx.llm.chat

    async def chat(name, *args, **kwargs):
        if name == "extract_jd":
            await gate.wait()
        return await real_chat(name, *args, **kwargs)

    engine.ctx.llm.chat = chat  # type: ignore[method-assign]
    first = asyncio.create_task(say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)]))
    while not engine.is_busy():
        await asyncio.sleep(0.01)
    second = await say(engine, "what do you know about me?")
    assert replies(second) == ["I'm still working on the last step."]
    gate.set()
    events = await first
    assert any(e.kind == "results" for e in events)
    assert not engine.ctx.llm.calls_for("route") or all(
        "what do you know" not in c.messages[-1]["content"]
        for c in engine.ctx.llm.calls_for("route")
    )


async def test_s5_t25_t26_paused_and_intents(cv_fixtures, tmp_path) -> None:
    """S5-T25: retry, confirm, stop and choose_option are handled where they apply.
    S5-T26 (R54): after a stop in GAP_QA a gap answer is handled as in GAP_QA; "try again"
    still reruns the stopped step."""
    from tests.stage3.helpers import answer, parse_reply

    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    state = state_of(engine)
    state.paused_from, state.conv_state = State.GAP_QA.value, State.PAUSED.value
    state.interrupted = {"step": "answer", "text": "12 no"}
    engine.ctx.sessions.save(state)
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(10, "no")))
    events = await say(engine, "10 no")
    assert state_of(engine).conv_state == State.GAP_QA
    assert any("noted" in r for r in replies(events))
    state = state_of(engine)
    state.paused_from, state.conv_state = State.GAP_QA.value, State.PAUSED.value
    state.interrupted = {"step": "answer", "text": "12 no"}  # the step that was stopped
    engine.ctx.sessions.save(state)
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(12, "no")))
    events = await say(engine, "try again")
    assert any("noted" in r for r in replies(events))
    assert {a.key for a in state_of(engine).answers} >= {"kafka", "terraform"}
    assert replies(await say(engine, "stop")) == ["Nothing is running right now."]


def test_state_transitions() -> None:
    assert check_transition("WAIT_INPUT", "ANALYZING") == State.ANALYZING
    with pytest.raises(BadTransition):
        check_transition("WAIT_INPUT", "DELIVERED")
    assert check_transition("PAUSED", "GAP_QA") == State.GAP_QA
    assert SessionState().conv_state == "WAIT_INPUT"


def test_chat_cli(tmp_path, monkeypatch) -> None:
    """`groundcv chat` drives the engine: replies print, quick replies are numbered."""
    import yaml
    from typer.testing import CliRunner

    from core.cli import app

    script = {
        "defaults": {
            "route": {"intents": [{"intent": "off_topic", "text": "", "items": [], "option": ""}]}
        }
    }
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(script))
    monkeypatch.setenv("GROUNDCV_TESTING", "1")
    monkeypatch.setenv("GROUNDCV_LLM", f"fake:{tmp_path / 's.yaml'}")
    out = CliRunner().invoke(app, ["chat"], input="what's the weather?\n/quit\n")
    assert out.exit_code == 0, out.output
    assert "I can only help with your CV" in out.output


async def test_skipped_items_offered_once_more(cv_fixtures, tmp_path) -> None:
    """PLAN 4.5: skipped items are offered once more before building."""
    from tests.stage3.helpers import answer, parse_reply

    engine = make_engine(tmp_path)
    await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(10, "skip"), answer(11, "no"), answer(12, "no"))
    )
    await say(engine, "skip 10, 11 no, 12 no")
    events = await say(engine, "go ahead")
    assert "You skipped 10" in replies(events)[0]
    events = await say(engine, "go ahead")
    assert not any("You skipped" in r for r in replies(events))
