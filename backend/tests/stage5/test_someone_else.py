"""CHAT-T84: work a colleague did is a no, not a question asked again. Invented text."""

from __future__ import annotations

import pytest

from tests.stage3.helpers import answer
from tests.stage5.test_answer_context import QUESTIONS, _parse


@pytest.mark.parametrize(
    "said",
    [
        "a colleague did all the docker stuff, I only read the results",
        "another team handled Docker",
        "someone else set up Docker, not me",
        "Docker was my manager's thing, he ran all of it",
        "someone else did all of that",  # names nothing: about what was asked
    ],
)
async def test_chat_t84_a_colleagues_work_is_a_no(said) -> None:
    batch, _ = await _parse(said, answer(4, "unclear", text=said), questions=QUESTIONS[:1])
    assert [(a.item_number, a.status) for a in batch.answers] == [(4, "no")]
    assert batch.unclear == []


@pytest.mark.parametrize(
    "said",
    [
        "my colleague did most of the Docker work, I helped with the tests",
        "a colleague and I set up Docker",
        "a colleague set up Docker with me",
        "my manager ran Docker and we used it daily",
        "a colleague did the Docker setup, my part was the images",
        "a colleague built the Docker images. I maintain them now",
        "a teammate built the Docker images and I've run them every day since",
        "does it count if a colleague did the Docker work?",
        "Docker at Company A",
    ],
)
async def test_chat_t84_an_own_part_stays_a_question(said) -> None:
    batch, _ = await _parse(said, answer(4, "unclear", text=said))
    assert batch.answers == [] and batch.unclear == [4]


async def test_chat_t84_only_the_item_the_colleague_did() -> None:
    """The other item in the message is not turned into a no with it."""
    said = "Docker, sort of. A colleague did all the Jira stuff"
    batch, _ = await _parse(said, answer(4, "unclear"), answer(5, "unclear"))
    assert [(a.item_number, a.status) for a in batch.answers] == [(5, "no")]
    assert batch.unclear == [4]


async def test_chat_t84_two_items_in_one_sentence_stay_a_question() -> None:
    said = "Docker sort of but a colleague did all the Jira stuff"
    batch, _ = await _parse(said, answer(4, "unclear"), answer(5, "unclear"))
    assert batch.answers == [] and batch.unclear == [4, 5]
