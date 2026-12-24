"""Replies (PLAN 7.3, R5, R45): acknowledge, result, one next step; under about 80 words except
the exempt types; never an internal term. A reply that breaks a rule is regenerated once with
the problem stated, then trimmed at a sentence boundary and cleaned. The turn never fails.
Quick replies travel as structured data, not as text."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from pydantic import BaseModel

from core.llm import LLMClient, LLMError, build_messages
from core.tools import keeps_the_facts

log = logging.getLogger(__name__)

WORD_LIMIT = 80
# R5: long messages allowed for these.
EXEMPT = {"results", "additions", "email", "cover_letter", "career", "profile", "changes"}
BANNED = {
    "fact bank": "your CV details",
    "edit list": "list of changes",
    "embedding": "matching",
    "embeddings": "matching",
    "pipeline": "process",
    "router": "assistant",
    "json": "data",
    "state": "step",
}
_BANNED = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, BANNED), key=len, reverse=True)) + r")\b", re.I
)


class ReplyText(BaseModel):
    text: str


def problems(text: str, kind: str) -> list[str]:
    found = []
    if kind not in EXEMPT and len(text.split()) > WORD_LIMIT:
        found.append(f"the reply has {len(text.split())} words; the limit is {WORD_LIMIT}")
    terms = sorted({m.group(1).lower() for m in _BANNED.finditer(text)})
    if terms:
        found.append("it uses internal terms: " + ", ".join(terms))
    return found


def clean(text: str, kind: str) -> str:
    """Replace banned terms and trim at a sentence boundary under the limit."""
    text = _BANNED.sub(lambda m: BANNED[m.group(1).lower()], text)
    if kind in EXEMPT or len(text.split()) <= WORD_LIMIT:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    for sentence in sentences:
        if len(" ".join([*out, sentence]).split()) > WORD_LIMIT:
            break
        out.append(sentence)
    if not out:
        return " ".join(text.split()[:WORD_LIMIT]).rstrip(",;:") + "."
    return " ".join(out)


async def compose(llm: LLMClient, kind: str, facts: str, fallback: str) -> str:
    """A short reply written by the model from `facts`; regenerated once if it breaks a rule,
    then cleaned. Falls back to `fallback` when the model fails."""
    variables = {"reply_kind": kind, "facts": facts}
    text = ""
    for _ in range(2):
        try:
            reply = await llm.chat(
                "reply", build_messages("reply", variables), ReplyText, 0.4, max_output_tokens=220
            )
        except LLMError:
            return enforce(fallback, kind)
        assert isinstance(reply, ReplyText)
        text = " ".join(reply.text.split())
        found = problems(text, kind)
        if not found:
            return text
        log.info("reply broke a rule; regenerating problems=%d", len(found))
        variables["problems"] = "; ".join(found)
    return clean(text or fallback, kind)


async def acknowledge(
    llm: LLMClient, facts: str, yes: Sequence[str], no: Sequence[str], message: str
) -> str:
    """`facts` in the model's words when they say the same, else `facts` itself."""
    try:
        reply = await llm.chat(
            "acknowledge",
            build_messages("acknowledge", {"facts": facts, "user_message": message}),
            ReplyText,
            0.4,
            max_output_tokens=160,
        )
    except LLMError:
        return facts
    assert isinstance(reply, ReplyText)
    text = " ".join(reply.text.split())
    kept = not problems(text, "short") and keeps_the_facts(text, facts, yes, no, message)
    log.info("acknowledgement reworded kept=%s", kept)
    return text if kept else facts


def enforce(text: str, kind: str) -> str:
    """Code-built replies go through the same rules (no regeneration needed)."""
    return clean(text, kind) if problems(text, kind) else text
