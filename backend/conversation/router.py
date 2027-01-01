"""Routing (PLAN 7.2, R51): one message -> a list of intents.

Attachments are classified in code (DOCX, PDF, other) before the model sees the message. A few
unambiguous cases are decided in code too: stop, retry, a short yes or no to an open forget or
delete question, "what did you change", "forget everything about me", "drop what I told you
about X", a bare "make the CV now" after the analysis, a bare greeting, a bare link, a long
pasted job post. Everything else goes to the model (`route.md`), which may return several
intents; code then settles an open page choice, a short question taken for a job post, and a
"no, but ..." to an open forget or delete question (Stage 11 accuracy work, rule 9).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from conversation.context import ORDINALS, recent_turns, summary
from conversation.wording import asks_score
from core.llm import LLMClient, LLMError, build_messages
from core.store.session import SessionState
from core.tools import (
    answers_questions,
    bare_reply,
    count_choice,
    names_open_item,
    none_of_them,
    reply_to_open,
    strip_invisible,
)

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
    "thanks",
]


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
    r"\b(?:what|which)(?:\s+\w+){0,2}\s+(?:did|have)\s+you(?:\s+\w+)?\s+"
    r"(?:chang(?:e|ed)|edit(?:ed)?|modif(?:y|ied)|alter(?:ed)?|updat(?:e|ed))\b"
    r"|\bwhat changes (?:did|have) you\b|\blist (?:the|all|your) changes\b",
    re.I,
)
# "Forget everything about me" is the whole profile, not one skill (code decides, rule 9).
_WHOLLY = r"(?:completely|entirely|totally|fully|for good|forever)"
_DELETE_PROFILE = re.compile(
    rf"^\W*(?:please\s+)?(?:{_WHOLLY}\s+)?(?:forget|erase|wipe)\s+"
    rf"(?:(?:everything|all)(?:\s+(?:about|of)\s+me)?|(?:about\s+)?me)(?:\s+{_WHOLLY})?\W*$",
    re.I,
)
# "Drop what I told you about kafka" is forgetting an answer, not editing the CV.
_FORGET_SAID = re.compile(
    r"^\W*(?:please\s+)?(?:forget|drop|remove|delete|erase|discard|ignore|scrap)\s+"
    r"(?:what|everything|anything)\s+I\s+(?:told\s+you|said|answered|wrote|mentioned)\s+"
    r"about\s++(?P<skill>[^\n]+)$",
    re.I,
)
# A bare "make the CV now" after the analysis is going ahead with the build.
_BUILD = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|so|just|please|now|then|alright|yes)\W+)*(?:go\s+ahead"
    r"|(?:make|build|create|generate)\s+(?:(?:the|my|me\s+the|me\s+my)\s+)?"
    r"(?:tailored\s+|new\s+|updated\s+)?(?:cv|resume))(?:\W+(?:now|please|then))*\W*$",
    re.I,
)
BUILD_STATES = ("SHOW_RESULT", "GAP_QA", "PROPOSE_ADDITIONS")
_GREETING = re.compile(
    r"^\W*(?:hi|hello|hey|hiya|good\s+(?:morning|afternoon|evening))(?:\s+there)?\W*$", re.I
)
# Only a thank-you, no request with it.
_THANKS = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|great|cool|nice|perfect|awesome|lovely|good|got it)\W+)*"
    r"(?:thanks|thank\s+you|thx|cheers)(?:\s+(?:a\s+lot|so\s+much|very\s+much|again))?\W*$",
    re.I,
)
# A short reply to "Which company is this for?" names it, unless it asks for something else.
LETTER_REPLY_MAX_WORDS = 20
_NOT_LETTER_REPLY = re.compile(
    r"\?|\b(?:forget|delete|stop|cancel|never\s*mind|cv|resume|score|letter|email|change|remove)\b",
    re.I,
)
# A short yes or no while a forget or delete question is open is its answer. Longer replies,
# or a "but" ("no, but write me a cover letter"), carry a second request: the model routes them.
_CONFIRM_NO = re.compile(r"^\W*(?:no|nope|nah|wait|don'?t|do not|keep)\b", re.I)
_CONFIRM_YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|sure|ok|okay|do it|go ahead)\b", re.I)
CONFIRM_MAX_WORDS = 5
_CONFIRM_MORE = re.compile(r"\bbut\b", re.I)
CONFIRM_KINDS = ("forget", "delete", "drop_bullets")
# While the page choice is open (keep the extra page or remove a new line).
_REMOVE = re.compile(r"\b(?:remove|drop|delete|cut|take out|get rid of|lose)\b", re.I)
_KEEP = re.compile(r"\b(?:keep|fine|ok|okay)\b", re.I)
_ORDINAL_WORD = re.compile(rf"\b({'|'.join(ORDINALS)})\b", re.I)
PAGE_CHOICE_INTENTS = ("approve", "edit_request", "confirm", "skip")
# A short question is not a job post, whatever the model says.
QUESTION_MAX_WORDS = 20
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
        and not _open_question(state)
        and len(text.split()) <= FOLLOWUP_MAX_WORDS
        and not _NOT_FOLLOWUP.search(text)
    )


def confirm_reply(text: str, state: SessionState) -> str | None:
    """ "yes" or "no" when a forget, delete or remove question is open and the message is a short
    reply that starts with a yes or no word; otherwise None."""
    if (state.pending or {}).get("kind") not in CONFIRM_KINDS:
        return None
    if len(text.split()) > CONFIRM_MAX_WORDS or _CONFIRM_MORE.search(text):
        return None
    if _CONFIRM_NO.match(text):
        return "no"
    if _CONFIRM_YES.match(text):
        return "yes"
    return None


# A longer yes to "Delete everything?" says so: it starts with yes and names the deletion.
_YES = re.compile(
    r"^\W*(?:please\W+)?(?:yes|yeah|yep|yup|sure|ok|okay|(?:i\s+)?confirm|do\s+it|go\s+ahead)\b",
    re.I,
)
_ERASE = re.compile(r"\b(?:delete|erase|forget|remove|wipe)\b", re.I)
_ERASE_FIRST = re.compile(r"^\W*(?:please\W+)?(?:delete|erase|forget|remove|wipe)\b", re.I)
_NOT = re.compile(r"\b(?:don['\u2019]?t|not|never|no|but|wait|keep)\b|\?", re.I)


def says_yes(text: str) -> bool:
    """The user's own words agree to a deletion. The model's reading alone never does."""
    if _NOT.search(text):
        return False
    if _ERASE_FIRST.match(text):
        return True
    short = len(text.split()) <= CONFIRM_MAX_WORDS
    return bool(_YES.match(text)) and (short or bool(_ERASE.search(text)))


def known_reply(text: str, state: SessionState) -> Intent | None:
    """Short replies to what the assistant just asked, whose meaning code knows: "count them",
    "none of them", a plain yes or no, and the company for a letter. The tool that records
    answers reads them the same way (`core/tools.py`)."""
    if (state.pending or {}).get("kind") == "letter":
        if _THANKS.match(text):
            return None
        if len(text.split()) <= LETTER_REPLY_MAX_WORDS and not _NOT_LETTER_REPLY.search(text):
            return Intent(intent="answer", text=text)
        return None
    if state.view is not None and not _open_question(state) and asks_score(text):
        return Intent(intent="question", text=text)
    if (
        _open_question(state)
        or state.view is None
        or state.conv_state not in ("SHOW_RESULT", "GAP_QA")
    ):
        return None
    if count_choice(text, asked=state.asked == "count"):
        return Intent(intent="answer", text=text, items=_numbers(state, "other"))
    if answers_questions(text, state.questions):
        asked = sorted({n for q in state.questions for n in q.items})
        return Intent(intent="answer", text=text, items=asked)
    if state.pending_followup:
        return None
    if about := reply_to_open(text, state.questions, state.focus):
        return Intent(intent="answer", text=text, items=about.items)
    if none_of_them(text):
        return Intent(intent="answer", text=text, items=_numbers(state, "partial", "missing"))
    if state.asked and bare_reply(text):
        return Intent(intent="answer", text=text, items=state.asked_items)
    return None


# The question about the Word copy of a PDF (Stage 19). It stays open when the user talks about
# something else, so its rules differ from CONFIRM_KINDS. Every word of a yes must belong to a yes:
# "yes but the phone number is wrong" has words that don't.
COPY_KIND = "pdf_copy"
COPY_MAX_WORDS = 30  # from here on a first message counts as a job post
_COPY_YES = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|ok|okay|correct|right|good|fine|perfect|great|go ahead|do it"
    r"|use (?:it|this|that|the (?:word )?(?:copy|version|file|one)|the pdf))\b"
)
_COPY_YES_WORDS = frozenset(
    re.findall(
        r"\S+",
        """
        yes yeah yep yup sure ok okay correct right good fine perfect great go ahead do it its it's
        that that's thats this is are all everything every thing looks look seems to me please
        thanks thank you very i think so and the word copy version file one pdf cv resume my as
        exactly now use
        """,
    )
)
_COPY_NO = re.compile(
    r"^\W*(?:no(?!\s+(?:problems?|issues?|mistakes?|errors?|changes?|worries)\b)|nope|nah"
    r"|(?:don'?t|do not)\s+use|not\s+(?:right|correct|good|quite|really|ok(?:ay)?))\b",
    re.I,
)
_COPY_WRONG = re.compile(
    r"\b(?:wrong|incorrect|missing|mistakes?|errors?|misspel\w+|typos?|lost|gone|garbled)\b", re.I
)
_COPY_NAMED = re.compile(r"\b(?:copy|pdf|use it)\b", re.I)
# What these would do with words about the copy is change the stored CV.
_ABOUT_COPY = ("answer", "skip", "correct_fact", "profile_edit", "edit_request", "approve")


def _open_question(state: SessionState) -> dict | None:
    """The open question that other replies must wait for. The one about a Word copy is no such
    question: the job's own questions go on meanwhile."""
    pending = state.pending
    return None if (pending or {}).get("kind") == COPY_KIND else pending


def _plain(text: str) -> str:
    return strip_invisible(text).replace("\u2019", "'").strip()


def copy_reply(text: str, state: SessionState) -> str | None:
    """The user's own answer to "is everything right?" about the Word copy: "yes", "no",
    "unsure" (about the copy, but no clear yes), or None for anything else. When the copy was not
    the last thing asked about, only a reply that names it counts."""
    pending = state.pending or {}
    text = _plain(text)
    if pending.get("kind") != COPY_KIND or not text or len(text.split()) >= COPY_MAX_WORDS:
        return None
    if not pending.get("fresh") and not _COPY_NAMED.search(text):
        return None
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower())
    asks = "?" in text or words[:1] in (["is"], ["are"])
    if not asks and _COPY_YES.search(" ".join(words)) and _COPY_YES_WORDS.issuperset(words):
        return "yes"
    wrong = bool(_COPY_WRONG.search(text))
    if _COPY_NO.match(text):
        short = len(words) <= CONFIRM_MAX_WORDS and not _CONFIRM_MORE.search(text)
        return "no" if short or wrong else None  # the rest may hold a second request
    starts_yes = bool(_CONFIRM_YES.match(text))
    if state.view is None:
        return "unsure" if starts_yes or wrong else None
    return "unsure" if wrong and (starts_yes or _COPY_NAMED.search(text)) else None


def refuses_copy(text: str, state: SessionState) -> bool:
    """The message starts with a no to the Word copy, whatever follows."""
    pending = state.pending or {}
    text = _plain(text)
    asked = pending.get("fresh") or _COPY_NAMED.search(text)
    return pending.get("kind") == COPY_KIND and bool(asked and _COPY_NO.match(text))


def _numbers(state: SessionState, *groups: str) -> list[int]:
    assert state.view is not None
    return sorted(i.number for g in groups for i in state.view.group(g))


def keep_confirm_no(routed: list[Intent], text: str, state: SessionState) -> list[Intent]:
    """A reply to an open forget or delete question that starts with a no word is a no, even
    when it goes on to ask for something else ("no, but write me a cover letter"): the model
    may drop the confirm or read it as yes. Code keeps it (rule 9); a no is always the safe
    side, so a yes with more words is left to the model."""
    if refuses_copy(text, state):
        about = _ABOUT_COPY if state.view is None else ()
        rest = [i for i in routed if i.intent not in ("confirm", *about)]
        return [Intent(intent="confirm", text=text, option="no"), *rest]
    if (state.pending or {}).get("kind") not in CONFIRM_KINDS or not _CONFIRM_NO.match(text):
        return routed
    rest = [i for i in routed if i.intent != "confirm"]
    return [Intent(intent="confirm", text=text, option="no"), *rest]


def page_choice_numbers(text: str, options: Sequence[str]) -> list[int]:
    """New-line numbers in a page-choice reply: digits as written, and "first", "second" or
    "last" counted along the numbers offered in the options."""
    numbers = [int(n) for n in re.findall(r"\d+", text)]
    offered = [int(m.group()) for o in options if (m := re.search(r"\d+", o))]
    for match in _ORDINAL_WORD.finditer(text):
        index = ORDINALS[match.group(1).lower()]
        if offered and (index == -1 or index <= len(offered)):
            numbers.append(offered[index if index == -1 else index - 1])
    return list(dict.fromkeys(numbers))


def as_page_choice(routed: list[Intent], text: str, state: SessionState) -> list[Intent]:
    """While the page choice is open, one approval, edit, yes/no or skip is that choice: keep
    the extra page, or remove the numbered new lines. Code picks the option (rule 9); with
    neither, the option is empty and the engine asks the question again."""
    pending = state.pending or {}
    if pending.get("kind") != "page_budget" or len(routed) != 1:
        return routed
    only = routed[0]
    if only.intent not in PAGE_CHOICE_INTENTS:
        return routed
    numbers = page_choice_numbers(text, pending.get("options", []))
    keep = bool(_KEEP.search(text))
    if numbers and (_REMOVE.search(text) or (only.intent in ("edit_request", "skip") and not keep)):
        option = "remove " + " ".join(str(n) for n in numbers)
    elif keep or only.intent == "approve" or only.option.lower().startswith("y"):
        option = "keep"
    else:
        option = ""
    return [Intent(intent="choose_option", text=text, items=numbers, option=option)]


def short_question_not_jd(routed: list[Intent], text: str) -> list[Intent]:
    """A short message with a question mark is a question, not a pasted job post."""
    if "?" not in text or len(text.split()) >= QUESTION_MAX_WORDS:
        return routed
    return [
        Intent(intent="question", text=i.text or text) if i.intent == "new_jd" else i
        for i in routed
    ]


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
    if (answer := confirm_reply(text, state)) is not None:
        return [*intents, Intent(intent="confirm", text=text, option=answer)]
    if (answer := copy_reply(text, state)) is not None:
        return [*intents, Intent(intent="confirm", text=text, option=answer)]
    if _CHANGES.search(text):
        return [*intents, Intent(intent="list_changes", text=text)]
    if _DELETE_PROFILE.match(text):
        return [*intents, Intent(intent="delete_profile", text=text)]
    if said := _FORGET_SAID.match(text):
        skill = _bare(said.group("skill"))
        return [*intents, Intent(intent="forget", text=text, option=skill)]
    if state.analyzed and state.conv_state in BUILD_STATES and _BUILD.match(text):
        return [*intents, Intent(intent="approve", text=text)]
    if (known := known_reply(text, state)) is not None:
        return [*intents, known]
    if _THANKS.match(text):
        return [*intents, Intent(intent="thanks", text=text)]
    if _GREETING.match(text):
        return [*intents, Intent(intent="question", text=text)]
    urls = _URL.findall(text)
    if urls and len(_URL.sub(" ", text).split()) <= 8:
        return [*intents, Intent(intent="url_only", text=text)]
    if looks_like_jd(text) or (not state.analyzed and len(text.split()) >= 30):
        return [*intents, Intent(intent="new_jd", text=text)]
    if is_followup_answer(text, state):
        return [*intents, Intent(intent="answer", text=text)]
    variables = {
        "session": strip_invisible(summary(state)),
        "recent": strip_invisible(recent_turns(state)) or "(none)",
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
    routed = own_words(routed, text)
    routed = as_page_choice(short_question_not_jd(routed, text), text, state)
    routed = keep_confirm_no(routed, text, state)
    routed = about_a_gap(routed, text, state)
    return [*intents, *merge_answers(routed, text)]


ANSWER_INTENTS = ("answer", "skip")
# These store or change what is known about the user, so their text keeps its whole clause.
_KEPT_INTENTS = (*ANSWER_INTENTS, "correct_fact", "profile_edit")
_CLAUSE_START = re.compile(r"[.,;:!?]\s|\s(?:and|but)\s", re.I)


def _bare(skill: str) -> str:
    """The name without punctuation after it; a name that is all punctuation stays."""
    end = len(skill)
    while end and not (skill[end - 1].isalnum() or skill[end - 1] == "_"):
        end -= 1
    return skill[:end] or skill


def own_part(part: str, message: str) -> str:
    """The part of the user's message that the model points to, as the user wrote it and from
    the start of its clause, so "never" is not cut off. The whole message when the user did not
    write the part."""
    whole = " ".join(message.split())
    wanted = " ".join(part.split()).strip(" .,;:!?\"'")
    at = whole.lower().find(wanted.lower()) if wanted else -1
    if at < 0:
        return message
    start = max((m.end() for m in _CLAUSE_START.finditer(whole, 0, at)), default=0)
    return whole[start : at + len(wanted)]


def own_words(routed: list[Intent], text: str) -> list[Intent]:
    """The model picks what is asked, never the words: its text and names count only when the
    user wrote them (hard rule 1, rule 9)."""
    out = []
    for intent in routed:
        part = intent.text
        if intent.intent in _KEPT_INTENTS:
            part = own_part(part, text)
        elif not part or " ".join(part.split()).lower() not in " ".join(text.split()).lower():
            part = text
        option = intent.option
        if intent.intent in ("forget", "cover_letter", "email") and (
            " ".join(option.split()).lower() not in " ".join(text.split()).lower()
        ):
            option = ""
        out.append(intent.model_copy(update={"text": part, "option": option}))
    return out


_CHANGE = re.compile(r"\b(?:change|remove|drop|delete|replace|reword|rewrite|edit)\b|\?", re.I)


_MISREAD = ("edit_request", "off_topic", "correct_fact")
# What a real correction of a job says. "I moved our checks from Selenium to Playwright" is none.
_CORRECTS = re.compile(
    r"\b(?:left|joined|started|wrong|incorrect|correct|mistake|should|not|title|dates?)\b"
    r"|\b(?:19|20)\d{2}\b",
    re.I,
)


def about_a_gap(routed: list[Intent], text: str, state: SessionState) -> list[Intent]:
    """While the questions are open and nothing is written yet, there is nothing to edit: a
    message that names an open item ("WordPress is so common I left it off") is about it."""
    if len(routed) != 1 or routed[0].intent not in _MISREAD:
        return routed
    if routed[0].intent == "correct_fact" and _CORRECTS.search(text):
        return routed
    if state.conv_state not in ("SHOW_RESULT", "GAP_QA") or state.proposals or state.delivered:
        return routed
    if _CHANGE.search(text) or not names_open_item(text, state):
        return routed
    return [Intent(intent="answer", text=text, items=routed[0].items)]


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
