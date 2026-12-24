"""CHAT-T61 to T63 (docs/TASKS.md, task 4): the model may word what is said back to an answer.
Code checks it against the facts and keeps the fixed sentence when anything differs."""

from __future__ import annotations

import pytest

from conversation.reply import acknowledge
from core.config import Settings
from core.llm import LLMError
from core.llm_fake import FakeLLM
from core.same_facts import keeps_the_facts

FACTS = (
    "Got it, I've noted Sass at Company A. I won't claim Terraform. "
    "Your score is now 6.1/10, up from 5.4."
)
SAID = "sass at company a for the shop pages, terraform no"
GOOD = (
    "Sass on the shop pages at Company A is worth showing, so I've noted it. Terraform stays out. "
    "That takes your score from 5.4 to 6.1/10."
)


def test_chat_t61_the_same_facts_in_other_words_pass() -> None:
    assert keeps_the_facts(GOOD, FACTS, ["Sass"], ["Terraform"], SAID)
    assert Settings().natural_replies is False  # until the owner prefers it


@pytest.mark.parametrize(
    "text",
    [
        "",
        GOOD.replace("6.1", "7.1"),  # another number
        GOOD.replace(" That takes your score from 5.4 to 6.1/10.", ""),  # the score left out
        GOOD.replace("Terraform stays out.", "Terraform is great too."),  # a no became a yes
        GOOD.replace("Terraform stays out. ", ""),  # the no left out
        GOOD.replace("Sass on", "Styles on"),  # the yes left out
        GOOD.replace("Sass on", "Not having Sass on"),  # a yes became a no
        GOOD.replace("Terraform stays out.", "Terraform stays out. Kafka helps."),  # invented
        GOOD.replace("Company A", "Company Bravo"),  # another place
        GOOD + " Shall I go on?",
    ],
)
def test_chat_t62_anything_else_is_refused(text: str) -> None:
    assert not keeps_the_facts(text, FACTS, ["Sass"], ["Terraform"], SAID)


async def test_chat_t63_the_fixed_sentence_is_the_way_back() -> None:
    good = FakeLLM().queue("acknowledge", {"text": GOOD})
    assert await acknowledge(good, FACTS, ["Sass"], ["Terraform"], SAID) == GOOD
    bad = FakeLLM().queue("acknowledge", {"text": "Wonderful, you know Kafka."})
    assert await acknowledge(bad, FACTS, ["Sass"], ["Terraform"], SAID) == FACTS

    class Down(FakeLLM):
        async def chat(self, *args, **kwargs):
            raise LLMError("down")

    assert await acknowledge(Down(), FACTS, ["Sass"], ["Terraform"], SAID) == FACTS
