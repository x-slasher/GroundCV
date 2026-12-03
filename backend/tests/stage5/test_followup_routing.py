"""Follow-up answers (regressions from the Stage 7 traced live session, S7-L01).

Live run: after the bulk answer the assistant asked a follow-up about item 9. The reply
"company B" was routed by the model as a correction, and "11: only locally" was then read
against the pending item only, so item 11 could not be answered. Code now decides both.
"""

from __future__ import annotations

from conversation.router import route
from core.llm_fake import FakeLLM
from core.store.session import SessionState
from core.tools import call_tool
from tests.stage3.helpers import analyze_reference, answer, make_ctx, parse_reply
from tests.stage3.test_gaps_flow import BULK


def _bulk_reply() -> dict:
    return parse_reply(
        answer(
            10, where="company B", what="order events", scale="about 50k a day", level="production"
        ),  # fmt: skip
        answer(12, "no"),
        answer(9, what="led 4 devs on the payments project", level="led"),
    )


async def _after_bulk(tmp_path, cv_fixtures):
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.llm.queue("parse_answers", _bulk_reply())
    first = await call_tool("record_answers", ctx, {"message": BULK})
    assert "Where" in first.followup
    assert ctx.sessions.get().pending_followup == "team leadership"
    return ctx


async def test_short_reply_to_followup_is_an_answer_in_code() -> None:
    """A short reply while a follow-up is open routes to `answer` without a model call."""
    state = SessionState(session_id="s", analyzed=True, pending_followup="team leadership")
    fake = FakeLLM()
    for text in ("company B", "at Company B", "in production, at the bank"):
        intents = await route(text, [], state, fake)
        assert [i.intent for i in intents] == ["answer"], text
    assert fake.calls_for("route") == []


async def test_other_messages_still_go_to_the_model() -> None:
    """Approval, questions, corrections and long messages are not forced into answers."""
    state = SessionState(session_id="s", analyzed=True, pending_followup="team leadership")
    texts = [
        "go ahead",
        "what does Kafka mean?",
        "I left Company B in 2024",
        "write me a cover letter",
        "it was the payments project at company B where I led four developers for two years",
    ]
    fake = FakeLLM()
    for _ in range(len(texts) + 1):
        fake.queue("route", {"intents": [{"intent": "question", "text": "x"}]})
    for text in texts:
        await route(text, [], state, fake)
    assert len(fake.calls_for("route")) == len(texts)
    # Nothing pending: the model routes as before.
    await route("company B", [], SessionState(session_id="s", analyzed=True), fake)
    assert len(fake.calls_for("route")) == len(texts) + 1


async def test_other_item_answered_while_followup_open(tmp_path, cv_fixtures) -> None:
    """ "11 only locally" while the item-9 follow-up is open answers item 11 (the live bug: it
    was read against item 9 only and got a clarification)."""
    ctx = await _after_bulk(tmp_path, cv_fixtures)
    ctx.llm.queue(
        "parse_answers", parse_reply(answer(11, kind="skill", level="used", text="only locally"))
    )
    out = await call_tool("record_answers", ctx, {"message": "11: only locally"})
    prompt = ctx.llm.calls_for("parse_answers")[-1].messages[-1]["content"]
    assert "11: Kubernetes in production" in prompt
    assert out.clarification == "" and "kubernetes" in out.saved
    state = ctx.sessions.get()
    assert state.pending_followup == "team leadership"  # still open, asked again
    assert "Where" in out.followup


async def test_followup_and_other_item_in_one_message(tmp_path, cv_fixtures) -> None:
    """ "company B, and 11 only locally": the unnamed part answers the pending follow-up."""
    ctx = await _after_bulk(tmp_path, cv_fixtures)
    ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(9, where="company B"),
            answer(11, kind="skill", level="used", text="only locally"),
        ),
    )
    out = await call_tool("record_answers", ctx, {"message": "company B, and 11 only locally"})
    assert set(out.saved) == {"team leadership", "kubernetes"}
    assert out.followup == "" and ctx.sessions.get().pending_followup is None
    stored = {a.key: a for a in ctx.profile.answers()}
    assert stored["team leadership"].where == "company B"


async def test_unnamed_items_still_never_guessed(tmp_path, cv_fixtures) -> None:
    """The exemption covers the pending item only: an item nobody named is still dropped."""
    ctx = await _after_bulk(tmp_path, cv_fixtures)
    ctx.llm.queue(
        "parse_answers",
        parse_reply(answer(11, kind="skill", level="used"), answer(13, "no")),
    )
    out = await call_tool("record_answers", ctx, {"message": "11 only locally"})
    assert "kubernetes" in out.saved and all("terraform" not in k for k in out.saved)


async def test_split_bulk_answer_is_one_answer_with_the_users_words() -> None:
    """Live regression (2026-11-27): the routing model split the bulk answer into three answer
    parts in its own words; each was parsed alone, the turn gave three replies with three
    scores, and "i led" was lost. Code merges them into one answer with the full message."""
    state = SessionState(session_id="s", analyzed=True)
    fake = FakeLLM()
    fake.queue(
        "route",
        {
            "intents": [
                {"intent": "answer", "text": "10 yes at company B", "items": [10]},
                {"intent": "skip", "text": "12 no", "items": [12]},
                {"intent": "answer", "text": "9 led devs", "items": [9]},
                {"intent": "question", "text": "what is Kafka?"},
            ]
        },
    )
    message = "10 yes, at company B. 12 no. 9 i led 4 devs. what is Kafka?"
    intents = await route(message, [], state, fake)
    assert [i.intent for i in intents] == ["answer", "question"]
    assert intents[0].text == message
    assert intents[1].text == "what is Kafka?"


async def test_single_answer_part_and_mixed_intents_unchanged() -> None:
    """One answer part keeps its text; an answer next to a correction is not merged."""
    state = SessionState(session_id="s", analyzed=True)
    fake = FakeLLM()
    fake.queue(
        "route",
        {
            "intents": [
                {"intent": "answer", "text": "12 no"},
                {"intent": "correct_fact", "text": "I left Company B in 2024"},
            ]
        },
    )
    intents = await route("12 no. I left Company B in 2024", [], state, fake)
    assert [(i.intent, i.text) for i in intents] == [
        ("answer", "12 no"),
        ("correct_fact", "I left Company B in 2024"),
    ]


async def test_split_bulk_answer_gives_one_reply(tmp_path, cv_fixtures) -> None:
    """Through the engine: a bulk answer the model splits into parts gives one reply, one
    score and one record_answers call."""
    from tests.stage5.helpers import make_engine, replies, say

    engine = make_engine(tmp_path)
    fake = engine.ctx.llm
    await say(engine, (cv_fixtures.dir / "jd_reference.txt").read_text(),
              [str(cv_fixtures.path("cv_reference"))])  # fmt: skip
    fake.queue(
        "route",
        {
            "intents": [
                {"intent": "answer", "text": "10 yes at company B"},
                {"intent": "skip", "text": "12 no"},
                {"intent": "answer", "text": "9 led devs"},
            ]
        },
    )
    fake.queue("parse_answers", _bulk_reply())
    events = await say(engine, BULK)
    assert len(fake.calls_for("parse_answers")) == 1
    assert BULK in fake.calls_for("parse_answers")[0].messages[-1]["content"]
    texts = replies(events)
    assert sum("Your score is now" in t for t in texts) <= 1
    assert "Where" in " ".join(texts)


def test_level_from_the_users_own_words() -> None:
    """An empty model level is filled only from the item's part as written in the message."""
    from core.gaps import level_from_words

    message = "10 yes, at company B, in production. 9 i led 4 devs. 11 team leadership, yes"
    assert level_from_words("9 i led 4 devs", message) == "led"
    assert level_from_words("10 yes, at company B, in production", message) == "production"
    assert level_from_words("11 team leadership, yes", message) == ""  # repeats the item name
    assert level_from_words("9: the user led a team", message) == ""  # model's words, not theirs
    assert level_from_words("", message) == ""


async def test_led_answer_without_model_level_asks_where(tmp_path, cv_fixtures) -> None:
    """Live regression: the model returned item 9 ("i led 4 devs on the payments project")
    with no level, so the follow-up asked how instead of where, and "company B" then answered
    nothing. The level now comes from the user's words and the follow-up asks where."""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(10, where="company B", what="order events", level="production"),
            answer(12, "no"),
            answer(
                9,
                what="led 4 devs on the payments project",
                level="",
                text="9 i led 4 devs on the payments project",
            ),
        ),  # fmt: skip
    )
    out = await call_tool("record_answers", ctx, {"message": BULK})
    assert "Where" in out.followup and "How did you use" not in out.followup


async def test_swapped_item_numbers_follow_the_users_numbers(tmp_path, cv_fixtures) -> None:
    """Guard: if the model files "10 yes, at company B ..." under item 9 and "9 i led 4 devs ..."
    under item 10, the number the user wrote at the start of each part wins. (Not a live
    failure after all: live, the items were numbered differently and the model was right.)"""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(
                9,
                where="company B",
                what="order events",
                text="10 yes, at company B for order events, about 50k a day",
            ),
            answer(12, "no", text="12 no"),
            answer(
                10,
                where="payments project",
                level="led",
                text="9 i led 4 devs on the payments project",
            ),
        ),
    )
    await call_tool("record_answers", ctx, {"message": BULK})
    stored = {a.key: a for a in ctx.sessions.get().answers}
    assert stored["kafka"].where == "company B"
    assert stored["team leadership"].level == "led"
    assert stored["team leadership"].text.startswith("9 i led")


def test_number_written_ignores_quantities() -> None:
    """A leading quantity is never read as an item number."""
    from core.gaps import number_written

    message = "3 years at company A. 50k a day. 4 devs on it. 12: no"
    assert number_written("3 years at company A", message) is None
    assert number_written("50k a day", message) is None
    assert number_written("4 devs on it", message) is None
    assert number_written("12: no", message) == 12
