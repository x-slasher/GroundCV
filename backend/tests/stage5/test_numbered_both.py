"""CHAT-T85 to T87: "2. yes to both" is about question 2 only (hard rule 1). Invented text."""

from __future__ import annotations

import pytest

from core.questions import claims_all
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import say, state_of
from tests.stage5.test_answer_context import QUESTIONS, _parse
from tests.stage5.test_reply_about_question import _two_open


@pytest.mark.parametrize(
    ("part", "yes"),
    [
        ("yes to both, at Company A", True),
        ("both, at Company A", True),
        ("used them all the time at Company A", True),
        ("worked with both at Company A", True),
        ("no to both", False),
        ("never used them", False),
        ("a colleague used both", False),
        ("used Jira at Company A", False),
        ("would have used them", False),
    ],
)
def test_chat_t85_a_yes_to_all_of_one_question(part, yes) -> None:
    assert claims_all(QUESTIONS[1], part) is yes


async def test_chat_t85_the_model_can_not_move_it_to_another_question(
    cv_fixtures, tmp_path
) -> None:
    """The model answers question 1 for a reply that starts with 2: nothing is stored for it."""
    engine = await _two_open(tmp_path, cv_fixtures)
    state = state_of(engine)
    list_question = state.questions[0]
    other = next(i.number for i in state.view.items if i.number not in list_question.items)
    first = list_question.model_copy(
        update={"text": "Have you used it?", "items": [other], "kind": "tool", "names": []}
    )
    state.questions = [first, list_question]
    engine.ctx.sessions.save(state)
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(other, text="mostly for reports")))
    await say(engine, "2. mostly for reports at Company A")
    assert all(a.item_number != other for a in state_of(engine).answers)
    shown = engine.ctx.llm.calls_for("parse_answers")[-1].messages[-1]["content"]
    assert "Have you used it?" not in shown and list_question.text in shown


async def test_chat_t86_the_other_two_is_no_skill() -> None:
    got = [answer(5, text="the other two yes"), answer(6, text="the other two yes")]
    batch, _ = await _parse("the other two yes", *got, unmapped=["the other two"])
    assert len(batch.answers) == 2 and batch.clarification() == ""
    batch, _ = await _parse("the other two yes, and Rust", *got, unmapped=["Rust"])
    assert "Rust" in batch.clarification()


async def test_chat_t87_only_the_users_words_are_quoted_back() -> None:
    said = "nope, haven't done any of that"
    batch, _ = await _parse(
        said, answer(4, status="no", text=said), unmapped=["6: PGCE (count in score?)"]
    )
    assert len(batch.answers) == 1 and batch.clarification() == ""
