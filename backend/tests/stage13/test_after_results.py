"""S13-T50 to T55 (owner's report, 2026-12-26): the turn failed after the score card, "try again"
had nothing to rerun, and three lines of the list were wrong. All text here is invented."""

from __future__ import annotations

import logging

import pytest

from conversation import wording
from conversation.states import State
from core.jd import ParsedRequirement, merge_requirements
from core.jd_lines import _STATEMENT, settle
from core.match import describes_something, exact_match, kind_match
from core.questions import build_questions
from core.schemas import ResultItem, ResultsView
from tests.stage2.helpers import bank, fact, req
from tests.stage5.helpers import make_engine, replies, say, state_of
from tests.stage5.test_conversation import _cv, _jd


def _item(number: int, group: str, text: str, **more) -> ResultItem:
    return ResultItem(
        number=number, group=group, requirement_id=f"R{number}", text=text, type="nice",
        category="skill", status=group, **more,
    )  # fmt: skip


def test_s13_t50_items_after_a_duty_are_asked_too() -> None:
    """S13-T50: a duty is followed by more open items; every one gets its question."""
    items = [
        _item(1, "missing", "Draw planting plans for schools", duty=True),
        _item(2, "missing", "Plan daily routes with depot managers", duty=True),
        _item(3, "partial", "Soil testing", evidence="Tested soil samples"),
    ]
    questions = build_questions(ResultsView(score=8, reason="", items=items))
    assert [q.items for q in questions] == [[1], [2], [3]]
    assert "draw planting plans" in questions[0].text


async def test_s13_t51_try_again_after_a_failure_behind_the_card(
    cv_fixtures, tmp_path, monkeypatch, caplog
) -> None:
    """S13-T51: a fault after the analysis itself keeps the step, so "try again" finishes it.
    The log says where it failed, never the message, which may hold CV text."""
    engine = make_engine(tmp_path)
    real = wording.opening

    def broken(*args, **kwargs):
        raise TypeError("private words")

    monkeypatch.setattr(wording, "opening", broken)
    with caplog.at_level(logging.ERROR):
        events = await say(engine, _jd(cv_fixtures), [_cv(cv_fixtures)])
    assert "try again" in replies(events)[-1]
    assert "kind=TypeError" in caplog.text and "at=test_after_results.py:" in caplog.text
    assert "private words" not in caplog.text
    monkeypatch.setattr(wording, "opening", real)
    events = await say(engine, "try again")
    assert any(e.kind == "results" for e in events)
    state = state_of(engine)
    assert state.conv_state in (State.SHOW_RESULT, State.GAP_QA) and state.interrupted is None


async def test_s13_t52_no_try_again_when_nothing_can_be_rerun(tmp_path, monkeypatch) -> None:
    """S13-T52: "try again" is only offered when there is a step to run again."""
    engine = make_engine(tmp_path)

    async def broken(*args, **kwargs):
        raise TypeError

    monkeypatch.setattr(engine, "_on_off_topic", broken)
    events = await say(engine, "how is the weather")
    assert "went wrong" in replies(events)[-1] and "try again" not in replies(events)[-1]


POST = """About the job
Fernhill is building the next generation of garden planning and plant care. We are hiring a planner.

What you will do

Draw planting plans for schools and small parks.
Lead weekend workshops about composting.

Requirements

Botany
Driving licence
Customer service
"""


def test_s13_t53_duties_that_only_contain_is_or_has() -> None:
    """S13-T53: a sentence that starts with something to do is a duty, whatever follows."""
    for duty in (
        "Make sure the team has seeds",
        "Check what is planted",
        "Plan what We are selling",
    ):
        assert _STATEMENT.match(duty) is None
    for other in ("Fernhill is growing", "We are looking for you", "Our team has ten gardens"):
        assert _STATEMENT.match(other)


async def test_s13_t53_a_sentence_about_the_company_is_no_duty() -> None:
    """S13-T53: "About the job" may open with what the company does. Real duties stay."""
    names = ("Botany", "Driving licence", "Customer service")
    parsed = [ParsedRequirement(text=t, type="must", category="skill") for t in names]
    got = settle(await merge_requirements(parsed), POST)
    assert [r.text for r in got if r.duty] == [
        "Draw planting plans for schools and small parks",
        "Lead weekend workshops about composting",
    ]


@pytest.mark.parametrize("shown", ["Role-Based Access Control", "RBAC", "OAuth 2.0"])
def test_s13_t54_authorization_is_shown_by_its_methods(shown: str) -> None:
    """S13-T54: access control by role and OAuth are authorization. A login alone is not."""
    asked = req("R1", "authorization")
    found = kind_match(asked, bank(fact("F1", "skill", shown)))
    assert found is not None and found.status == "matched" and found.evidence == shown
    assert kind_match(asked, bank(fact("F1", "skill", "Single sign-on"))) is None


def test_s13_t55_redis_alone_does_not_decide_caching() -> None:
    """S13-T55 (owner, 2026-12-26): Redis is also used for queues, so its name alone is no full
    match for caching. The model reads the lines and decides."""
    asked, cv = req("R1", "caching systems", "nice"), bank(fact("F1", "skill", "Redis"))
    assert exact_match(asked, cv) is None and kind_match(asked, cv) is None
    assert describes_something(asked)
