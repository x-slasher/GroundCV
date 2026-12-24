"""CHAT-T55 to T60 (docs/TASKS.md, task 2): the model reads a reply together with the questions
on screen, and can say that the reply is no clear yes or no. All text here is invented."""

from __future__ import annotations

import pytest

from core.gaps import GapItem, parse_answers
from core.llm_fake import FakeLLM
from core.questions import ask_about
from core.schemas import GapQuestion, Requirement
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import replies, say, state_of
from tests.stage5.test_reply_about_question import _two_open

NAMES = {4: "Docker", 5: "Jira", 6: "Confluence"}
ITEMS = [
    GapItem(n, Requirement(id=f"R{n}", text=t, type="must", category="skill"), "missing")
    for n, t in NAMES.items()
]
QUESTIONS = [
    GapQuestion(text="Have you used Docker at work?", items=[4], kind="tool"),
    GapQuestion(
        text="Which of these: Jira or Confluence?", items=[5, 6], kind="list",
        names=["Jira", "Confluence"],
    ),
]  # fmt: skip


async def _parse(message: str, *answers, unmapped=(), followup: str = "", questions=QUESTIONS):
    fake = FakeLLM()
    fake.queue("parse_answers", parse_reply(*answers, unmapped=list(unmapped)))
    batch = await parse_answers(message, ITEMS, fake, questions=questions, followup=followup)
    return batch, fake.calls_for("parse_answers")[0].messages


async def test_chat_t55_the_model_sees_the_questions() -> None:
    """CHAT-T55: the questions, their items and an open follow-up are in the variable part of
    the prompt, after the fixed part, and never in it."""
    _, messages = await _parse("no", answer(4, status="no"), followup="Where did you use Jira?")
    last = messages[-1]["content"]
    assert "1. (item 4) Have you used Docker at work?" in last
    assert "2. (items 5, 6) Which of these: Jira or Confluence?" in last
    assert "Just asked: Where did you use Jira?" in last
    assert last.index("<questions>") < last.index("<user_message>")
    _, bare = await _parse("Docker no", answer(4, status="no"), questions=[])
    assert "(none)" in bare[-1]["content"]
    assert [m["content"] for m in messages[:-1]] == [m["content"] for m in bare[:-1]]


async def test_chat_t56_unclear_stores_nothing() -> None:
    """CHAT-T56: "unclear" is neither an answer nor something missing from the list."""
    batch, _ = await _parse(
        "the other two are standard", answer(5, status="unclear"), answer(6, status="unclear")
    )
    assert batch.answers == [] and batch.unclear == [5, 6] and batch.clarification() == ""


@pytest.mark.parametrize(
    ("message", "item", "kept"),
    [
        ("never did that", 4, True),  # names nothing: about what was asked
        ("Jira yes, and no to the first one", 4, True),  # a question by its place
        ("Jira at Company A", 4, False),  # names another item: Docker is a guess
        ("Jira at Company A", 5, True),
    ],
)
async def test_chat_t57_an_unnamed_item_needs_a_question(message, item, kept) -> None:
    """CHAT-T57: an item the message doesn't name counts only when a question on screen asked
    about it and the message names nothing else, or points at a question by its place."""
    batch, _ = await _parse(message, answer(item, status="no", text=message))
    assert [a.item_number for a in batch.answers] == ([item] if kept else [])
    alone, _ = await _parse(message, answer(item, status="no", text=message), questions=[])
    assert [a.item_number for a in alone.answers] == ([5] if item == 5 else [])


def test_chat_t58_only_what_is_unclear_is_asked_again() -> None:
    """CHAT-T58: the whole question when all of it is unclear, else only the unclear names."""
    both = ask_about([5, 6], QUESTIONS, ITEMS)
    assert both.items == [5, 6] and "Have you used Jira and Confluence yourself?" in both.text
    one = ask_about([6], QUESTIONS, ITEMS)
    assert one.items == [6] and "Have you used Confluence yourself?" in one.text
    assert "Jira" not in one.text


async def test_chat_t59_a_hint_is_asked_about_not_stored(cv_fixtures, tmp_path) -> None:
    """CHAT-T59: in the chat, an unclear reply changes no score, asks once more by name, and a
    yes after that counts (hard rule 1)."""
    engine = await _two_open(tmp_path, cv_fixtures)
    before = state_of(engine).score.score
    numbers = state_of(engine).questions[0].items
    said = "every site I see is built with Sass and Terraform"
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(*(answer(n, status="unclear", text=said) for n in numbers))
    )
    (text,) = replies(await say(engine, said))
    state = state_of(engine)
    assert "Have you used Sass and Terraform yourself?" in text and "job's list" not in text
    assert not state.answers and state.score.score == before
    await say(engine, "yes, both at Company A")
    assert {a.key: a.where for a in state_of(engine).answers} == {
        "key2": "Company A",
        "key3": "Company A",
    }
