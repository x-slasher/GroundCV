"""S11-T01 to S11-T10: concurrent model calls, no second read of an unchanged CV, keep_alive.

Stage 11 changes timing only: every test here also checks that the outputs stay the same.
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import date

import pytest
from pydantic import ValidationError

import core.extract
from core.analyze import analyze
from core.config import Settings
from core.llm import LLMError, OllamaClient, build_messages
from core.match import MatchConfig, judge
from core.schemas import Fact, FactBank, Requirement
from core.tools import CV_EXTRACT_SETTING
from tests.stage0.helpers import Ping, Recorder, chat_reply
from tests.stage2.helpers import extract_responder
from tests.stage3.helpers import TODAY, analyze_reference, jd_reply, judge_responder, make_ctx
from tests.stage11.helpers import OllamaMock, SlowFake, overlap

MULTIPLE = {"multiple": True, "titles": ["Backend Engineer", "Data Engineer"]}


def responders() -> dict:
    """The reference session's scripted model (tests/stage3/helpers.py `scripted`)."""
    return {
        "extract_cv": extract_responder,
        "jd_check": lambda m: {"multiple": False, "titles": ["Senior Backend Engineer"]},
        "extract_jd": lambda m: jd_reply(),
        "match_judge": judge_responder,
        "score_reason": lambda m: {"reason": "Strong backend match, missing streaming."},
    }


def slow_scripted(delay: float = 0.05, **delays: float) -> SlowFake:
    fake = SlowFake(delay=delay, delays=delays)
    for name, responder in responders().items():
        fake.respond(name, responder)
    return fake


def jd_text(fixtures) -> str:
    return (fixtures.dir / "jd_reference.txt").read_text()


# ---------------------------------------------------------------------------
# S11-T01


async def test_s11_t01_llm_parallel_caps_requests_in_flight() -> None:
    """S11-T01: never more than `llm_parallel` chat requests in flight; each call gets its own
    reply; values below 1 are refused."""

    def ping(messages: list[dict]) -> dict:
        word = re.search(r"<word>\n(.*)\n</word>", messages[-1]["content"]).group(1)  # type: ignore[union-attr]
        return {"ok": True, "word": word}

    words = [f"w{i}" for i in range(6)]
    for limit in (1, 2):
        mock = OllamaMock({"ping": ping}, max_wait=0.03)
        client = OllamaClient(Settings(llm_parallel=limit), transport=mock.transport())
        replies = await asyncio.gather(
            *(client.chat("ping", build_messages("ping", {"word": w}), Ping) for w in words)
        )
        await client.aclose()
        assert [r.word for r in replies] == words  # type: ignore[union-attr]
        assert mock.peak == limit
    with pytest.raises(ValidationError):
        Settings(llm_parallel=0)


# ---------------------------------------------------------------------------
# S11-T02, S11-T04


async def test_s11_t02_tool_reads_cv_and_jd_at_the_same_time(tmp_path, cv_fixtures) -> None:
    """S11-T02: with a new CV, the JD check and CV extraction overlap, and the analysis takes
    less time than the model calls one after another."""
    # The overlap saves up to the shorter of the two waits; make it far larger than the
    # tool's own work (DOCX reading, matching), which is slower on Windows runners.
    fake = slow_scripted(delay=0.05, jd_check=0.9, extract_cv=0.3)
    ctx = make_ctx(tmp_path, fake)
    started = time.monotonic()
    out = await analyze_reference(ctx, cv_fixtures)
    elapsed = time.monotonic() - started

    assert out.ok
    assert overlap(fake.of("jd_check"), fake.of("extract_cv"))
    assert elapsed < sum(i.end - i.start for i in fake.intervals)


async def test_s11_t04_failed_jd_check_still_stores_the_cv(tmp_path, cv_fixtures) -> None:
    """S11-T04: a new CV with a JD that fails the check: the CV is stored, the reply is the
    check message, and the JD is never parsed."""
    fake = slow_scripted()
    fake.queue("jd_check", MULTIPLE)
    ctx = make_ctx(tmp_path, fake)
    out = await analyze_reference(ctx, cv_fixtures)

    assert not out.ok and out.status == "multiple_jobs"
    assert out.message.startswith("This paste holds several jobs")
    assert ctx.profile.load_base_cv() is not None
    bank = ctx.profile.load_fact_bank()
    assert bank is not None and bank.facts
    assert not fake.of("extract_jd")


# ---------------------------------------------------------------------------
# S11-T03


async def test_s11_t03_analyze_checks_first_then_extracts_and_parses_together(
    tmp_path, cv_fixtures
) -> None:
    """S11-T03: `analyze()` runs the JD check first, then extraction and parsing overlap. A JD
    that fails the check causes no extraction and no parsing."""
    fake = slow_scripted(delay=0.05, extract_jd=0.2)
    result = await analyze(
        cv_fixtures.path("cv_reference"),
        jd_text(cv_fixtures),
        fake,
        work_dir=tmp_path / "w",
        settings=Settings(),
        config=MatchConfig(),
        today=TODAY,
    )
    assert result.ok and result.view is not None
    check_end = max(i.end for i in fake.of("jd_check"))
    assert all(i.start >= check_end for i in fake.of("extract_cv") + fake.of("extract_jd"))
    assert overlap(fake.of("extract_cv"), fake.of("extract_jd"))

    failing = slow_scripted()
    failing.queue("jd_check", MULTIPLE)
    result = await analyze(
        cv_fixtures.path("cv_reference"),
        jd_text(cv_fixtures),
        failing,
        work_dir=tmp_path / "w2",
        settings=Settings(),
        config=MatchConfig(),
        today=TODAY,
    )
    assert result.check.status == "multiple_jobs"
    assert not failing.of("extract_cv") and not failing.of("extract_jd")


# ---------------------------------------------------------------------------
# S11-T05


async def test_s11_t05_judge_batches_out_of_order_give_the_same_matches() -> None:
    """S11-T05: three judge batches whose replies arrive out of order give the same matches,
    in requirement order, as one batch after another."""
    bank = FactBank(
        facts=[
            Fact(id="F001", kind="bullet", text="Built REST services in Python"),
            Fact(id="F002", kind="bullet", text="Mentored two junior developers"),
            Fact(id="F003", kind="bullet", text="Ran nightly PostgreSQL backups"),
        ]
    )
    requirements = [
        Requirement(id="R1", text="Python", type="must", category="skill"),
        Requirement(id="R2", text="Team leadership", type="must", category="soft"),
        Requirement(id="R3", text="Kafka", type="nice", category="skill"),
    ]
    items = [(r, ["F001", "F002", "F003"]) for r in requirements]
    statuses = {"R1": "matched", "R2": "partial", "R3": "missing"}

    def reply(messages: list[dict]) -> dict:
        content = messages[-1]["content"]
        rid = re.search(r"<requirements>\n(R\d+)", content).group(1)  # type: ignore[union-attr]
        status = statuses[rid]
        ids = [] if status == "missing" else ["F001" if rid == "R1" else "F002"]
        return {
            "results": [{"requirement_id": rid, "status": status, "fact_ids": ids, "note": "n"}]
        }

    runs = []
    for limit in (1, 3):
        mock = OllamaMock({"match_judge": reply}, seed=3, max_wait=0.05)
        settings = Settings(llm_parallel=limit)
        client = OllamaClient(settings, transport=mock.transport())
        matches, calls = await judge(items, bank, client, settings, batch_max=1)
        await client.aclose()
        assert calls == 3
        assert list(matches) == ["R1", "R2", "R3"]
        runs.append(({k: v.model_dump() for k, v in matches.items()}, mock.peak))
    assert runs[0][0] == runs[1][0]
    assert [m["status"] for m in runs[1][0].values()] == ["matched", "partial", "missing"]
    assert runs[0][1] == 1 and runs[1][1] > 1


# ---------------------------------------------------------------------------
# S11-T06, S11-T07


async def test_s11_t06_stop_cancels_both_branches_and_saves_nothing(tmp_path, cv_fixtures) -> None:
    """S11-T06: a stop during the concurrent analysis leaves no model call running and the
    stored base CV and fact bank unchanged."""
    fake = slow_scripted(delay=0.0)
    ctx = make_ctx(tmp_path, fake)
    assert (await analyze_reference(ctx, cv_fixtures)).ok
    bank_before = ctx.profile.load_fact_bank().model_dump_json()  # type: ignore[union-attr]
    base_before = ctx.profile.load_base_cv()[0].read_bytes()  # type: ignore[index]
    cache_before = ctx.profile.get_setting(CV_EXTRACT_SETTING)

    fake.delay = 0.5
    from core.tools import call_tool

    task = asyncio.create_task(
        call_tool(
            "analyze",
            ctx,
            # another post: the same one again would not be read a second time (DECISIONS 45)
            {
                "jd_text": jd_text(cv_fixtures) + "\nThis is the second post.\n",
                "cv_path": str(cv_fixtures.path("cv_long")),
            },
        )
    )
    await asyncio.sleep(0.15)
    assert fake.running == 2  # the CV branch and the JD branch are both waiting on the model
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake.running == 0
    assert ctx.profile.load_fact_bank().model_dump_json() == bank_before  # type: ignore[union-attr]
    assert ctx.profile.load_base_cv()[0].read_bytes() == base_before  # type: ignore[index]
    assert ctx.profile.get_setting(CV_EXTRACT_SETTING) == cache_before


async def test_s11_t07_a_failing_branch_cancels_the_other(tmp_path, cv_fixtures) -> None:
    """S11-T07: extraction fails: the JD branch is cancelled, the same error type reaches the
    caller, and nothing is saved."""
    fake = slow_scripted(delay=0.01, jd_check=1.0)
    fake.queue("extract_cv", LLMError("The model is not available."))
    ctx = make_ctx(tmp_path, fake)
    started = time.monotonic()
    with pytest.raises(LLMError):
        await analyze_reference(ctx, cv_fixtures)

    assert time.monotonic() - started < 0.9  # the 1 s JD check did not run to the end
    assert fake.running == 0
    assert ctx.profile.load_fact_bank() is None
    assert ctx.profile.load_base_cv() is None
    assert ctx.profile.get_setting(CV_EXTRACT_SETTING) is None


# ---------------------------------------------------------------------------
# S11-T08


async def test_s11_t08_unchanged_cv_is_not_read_again(tmp_path, cv_fixtures, monkeypatch) -> None:
    """S11-T08: the same file twice runs extraction once and gives the same results; another
    file, model, prompt, extraction version or month extracts again; deleting the profile
    removes the stored result."""
    fake = slow_scripted(delay=0.0)
    ctx = make_ctx(tmp_path, fake)

    def extract_calls() -> int:
        return len(fake.of("extract_cv"))

    first = await analyze_reference(ctx, cv_fixtures)
    once = extract_calls()
    assert once > 0
    second = await analyze_reference(ctx, cv_fixtures)
    assert extract_calls() == once
    assert second.text == first.text
    assert second.view.model_dump() == first.view.model_dump()  # type: ignore[union-attr]

    count = extract_calls()
    jd = jd_text(cv_fixtures)
    from core.tools import call_tool

    await call_tool(
        "analyze", ctx, {"jd_text": jd, "cv_path": str(cv_fixtures.path("cv_single_column"))}
    )
    assert extract_calls() > count  # another file

    for step in (
        lambda: setattr(ctx, "settings", Settings(model="other-model:1b")),
        lambda: monkeypatch.setattr(
            core.extract,
            "load_prompt",
            lambda name, _orig=core.extract.load_prompt: _orig(name) + "\n",
        ),
        lambda: monkeypatch.setattr(core.extract, "EXTRACT_VERSION", 99),
        lambda: setattr(ctx, "today", date(2026, 12, 1)),
    ):
        await analyze_reference(ctx, cv_fixtures)  # stored result now matches this setup
        before = extract_calls()
        await analyze_reference(ctx, cv_fixtures)
        assert extract_calls() == before  # same setup: reused
        step()
        await analyze_reference(ctx, cv_fixtures)
        assert extract_calls() > before  # changed setup: extracted again

    assert ctx.profile.get_setting(CV_EXTRACT_SETTING) is not None
    ctx.profile.delete_profile()
    assert ctx.profile.get_setting(CV_EXTRACT_SETTING) is None


# ---------------------------------------------------------------------------
# S11-T09


async def test_s11_t09_keep_alive_on_every_chat_request() -> None:
    """S11-T09: chat requests carry `keep_alive` (default 30m); empty sends none; `options`
    is unchanged."""
    messages = build_messages("ping", {"word": "hello"})
    for value, expected in (("30m", "30m"), ("1h", "1h"), ("", None)):
        recorder = Recorder([chat_reply('{"ok": true, "word": "hello"}')])
        overrides = {} if value == "30m" else {"keep_alive": value}
        client = OllamaClient(Settings(num_thread=6, **overrides), transport=recorder.transport())  # type: ignore[arg-type]
        await client.chat("ping", messages, Ping, temperature=0.2)
        await client.aclose()
        body = recorder.requests[0]
        assert body.get("keep_alive") == expected
        assert ("keep_alive" in body) is (expected is not None)
        assert body["options"] == {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_thread": 6,
            "num_predict": 2048,
        }
    assert Settings().keep_alive == "30m"


# ---------------------------------------------------------------------------
# S11-T10


async def test_s11_t10_same_outputs_one_at_a_time_and_in_parallel(tmp_path, cv_fixtures) -> None:
    """S11-T10: the reference analysis through `OllamaClient` gives identical requirements,
    fact bank, matches, score and results text with `llm_parallel` 1 and 2."""
    runs = []
    for limit in (1, 2):
        mock = OllamaMock(responders(), seed=11, max_wait=0.02)
        client = OllamaClient(Settings(llm_parallel=limit), transport=mock.transport())
        ctx = make_ctx(tmp_path / f"p{limit}", None)
        ctx.llm = client
        out = await analyze_reference(ctx, cv_fixtures)
        await client.aclose()
        assert out.ok
        state = ctx.sessions.get("default")
        runs.append(
            {
                "text": out.text,
                "view": out.view.model_dump(),  # type: ignore[union-attr]
                "bank": ctx.profile.load_fact_bank().model_dump(),  # type: ignore[union-attr]
                "requirements": [r.model_dump() for r in state.requirements],
                "matches": [m.model_dump() for m in state.matches],
                "score": state.score.model_dump(),  # type: ignore[union-attr]
                "peak": mock.peak,
            }
        )
    one, two = runs
    assert one.pop("peak") == 1
    assert two.pop("peak") == 2
    assert one == two
