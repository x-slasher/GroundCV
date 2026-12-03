"""Routing (PLAN 7.2, R51): one message -> a list of intents.

Attachments are classified in code (DOCX, PDF, other) before the model sees the message. A few
unambiguous cases are decided in code too: stop, retry, a bare link, a long pasted job post.
Everything else goes to the model (`route.md`), which may return several intents.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from conversation.context import recent_turns, summary
from core.llm import LLMClient, LLMError, build_messages
from core.store.session import SessionState

IntentName = Literal[
    "answer",
    "edit_request",
    "question",
    "new_jd",
    "new_cv",
    "export",
    "cover_letter",
    "email",
    "profile_view",
    "profile_edit",
    "forget",
    "skip",
    "off_topic",
    "correct_fact",
    "approve",
    "choose_format",
    "retry",
    "confirm",
    "stop",
    "choose_option",
    # decided in code only
    "pdf_upload",
    "unsupported_file",
    "url_only",
    "title_change",
    "delete_profile",
    "list_changes",
]
ROUTED = (
    "answer",
    "edit_request",
    "question",
    "new_jd",
    "export",
    "cover_letter",
    "email",
    "profile_view",
    "profile_edit",
    "forget",
    "skip",
    "off_topic",
    "correct_fact",
    "approve",
    "choose_format",
    "retry",
    "confirm",
    "stop",
    "choose_option",
    "delete_profile",
    "title_change",
)


class Intent(BaseModel):
    intent: IntentName
    text: str = ""  # the part of the message for this intent
    path: str = ""  # attachments
    items: list[int] = []
    option: str = ""  # choose_option, choose_format, confirm (yes/no)


class RoutedIntent(BaseModel):
    intent: Literal[
        "answer",
        "edit_request",
        "question",
        "new_jd",
        "export",
        "cover_letter",
        "email",
        "profile_view",
        "profile_edit",
        "forget",
        "skip",
        "off_topic",
        "correct_fact",
        "approve",
        "choose_format",
        "retry",
        "confirm",
        "stop",
        "choose_option",
        "delete_profile",
        "title_change",
    ]
    text: str = ""
    items: list[int] = []
    option: str = ""


class RouteReply(BaseModel):
    intents: list[RoutedIntent]


_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_STOP = re.compile(r"^\s*(stop|cancel|abort)[.!]*\s*$", re.I)
_CHANGES = re.compile(
    r"\bwhat (did|have) you (change|changed)\b|\blist (the|all|your) changes\b", re.I
)
# A short reply to an open follow-up question ("company B", "in production") is its answer;
# code decides, not the model (rule 9). Not when it reads as approval, skipping, a question or a
# correction (dates or correction words).
_NOT_FOLLOWUP = re.compile(
    r"\?|\b(approve|go ahead|looks good|skip|that'?s enough|done|stop|cancel|left|joined|"
    r"started|actually|wrong|correct|should be|title|cover letter|email|pdf|docx|forget|delete)\b"
    r"|\b(19|20)\d{2}\b",
    re.I,
)
FOLLOWUP_MAX_WORDS = 12
_RETRY = re.compile(r"^\s*(try again|retry|go|go on|again)[.!]*\s*$", re.I)
JD_WORDS = (
    "requirements",
    "responsibilities",
    "qualifications",
    "we are looking",
    "you will",
    "about the role",
    "nice to have",
    "what you'll do",
    "the role",
    "apply",
)


def strip_invisible(text: str) -> str:
    """Zero-width, bidi, tag and control characters out (hard rule 2)."""
    return "".join(
        ch
        for ch in text
        if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Co", "Cn")
    )


def classify_attachment(path: str) -> Intent:
    suffix = Path(path).suffix.lower()
    if suffix == ".docx":
        return Intent(intent="new_cv", path=path)
    if suffix == ".pdf":
        return Intent(intent="pdf_upload", path=path)
    return Intent(intent="unsupported_file", path=path)


def looks_like_jd(text: str) -> bool:
    words = text.split()
    lowered = text.lower()
    return len(words) >= 60 and sum(w in lowered for w in JD_WORDS) >= 2


def is_followup_answer(text: str, state: SessionState) -> bool:
    """A short message while a follow-up question is open, and nothing else is pending."""
    return (
        bool(state.pending_followup)
        and not state.pending
        and len(text.split()) <= FOLLOWUP_MAX_WORDS
        and not _NOT_FOLLOWUP.search(text)
    )


async def route(
    message: str, attachments: Sequence[str], state: SessionState, llm: LLMClient
) -> list[Intent]:
    intents = [classify_attachment(a) for a in attachments]
    text = strip_invisible(message).strip()
    if not text:
        return intents
    if _STOP.match(text):
        return [*intents, Intent(intent="stop", text=text)]
    if _RETRY.match(text):
        return [*intents, Intent(intent="retry", text=text)]
    if _CHANGES.search(text):
        return [*intents, Intent(intent="list_changes", text=text)]
    urls = _URL.findall(text)
    if urls and len(_URL.sub(" ", text).split()) <= 8:
        return [*intents, Intent(intent="url_only", text=text)]
    if looks_like_jd(text) or (not state.analyzed and len(text.split()) >= 30):
        return [*intents, Intent(intent="new_jd", text=text)]
    if is_followup_answer(text, state):
        return [*intents, Intent(intent="answer", text=text)]
    variables = {
        "session": summary(state),
        "recent": recent_turns(state) or "(none)",
        "user_message": text,
    }
    try:
        reply = await llm.chat(
            "route", build_messages("route", variables), RouteReply, 0.0, max_output_tokens=400
        )
    except LLMError:
        return [*intents, Intent(intent="answer" if state.view else "question", text=text)]
    assert isinstance(reply, RouteReply)
    routed = [Intent(**r.model_dump()) for r in reply.intents] or [
        Intent(intent="off_topic", text=text)
    ]
    return [*intents, *merge_answers(routed, text)]


ANSWER_INTENTS = ("answer", "skip")


def merge_answers(routed: list[Intent], text: str) -> list[Intent]:
    """Several answer or skip parts of one message become one answer with the user's own
    words, at the first part's place. The bulk parser reads all items at once, so the turn
    gives one reply and one score, and no answer is lost in the model's rewording of a part
    (rule 9: code decides). Other intents keep their order."""
    if sum(i.intent in ANSWER_INTENTS for i in routed) < 2:
        return routed
    numbers = sorted({n for i in routed if i.intent in ANSWER_INTENTS for n in i.items})
    merged: list[Intent] = []
    for intent in routed:
        if intent.intent not in ANSWER_INTENTS:
            merged.append(intent)
        elif not any(m.intent == "answer" and m.text == text for m in merged):
            merged.append(Intent(intent="answer", text=text, items=numbers))
    return merged
