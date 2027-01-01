"""Gap answers (PLAN 4.5): gap list, bulk answer parsing, follow-ups, conflicts, corrections,
and rescoring from answers (R34).

The model only maps the user's words to item numbers and answer fields (`parse_answers.md`)
and reads corrections (`parse_correction.md`). Code decides which items are open, which
follow-up to ask (one at a time), what conflicts, and how answers change the score.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel

from core.jd import sanitise
from core.keys import requirement_key, skill_key
from core.llm import LLMClient, build_messages
from core.match import alternatives
from core.placement import find_role
from core.schemas import (
    Answer,
    Fact,
    FactBank,
    GapQuestion,
    Match,
    Requirement,
    ResultItem,
    ResultsView,
)
from core.synonyms import find_terms, is_known, mentions, normalise, tokens
from core.verify import unstated
from core.years import MONTHS, PRESENT, parse_month

log = logging.getLogger(__name__)

PARSE_OUTPUT_TOKENS = 1024
LEVEL_ORDER = {"familiar": 0, "used": 1, "production": 2, "led": 3}


# ---------------------------------------------------------------------------
# Gap items


_WORDING = re.compile(
    r"^(?:(?:strong|solid|good|excellent|proven|deep|basic|working|practical|hands-on)\s+)*"
    r"(?:ability to|(?:understanding|knowledge|grasp) of|familiarity with|proficiency (?:in|with)|"
    r"experience (?:working )?(?:with|in|of|on))\s+(?:basic\s+)?",
    re.I,
)


def short_name(text: str) -> str:
    """A requirement as it reads inside a question: "Solid knowledge of X concepts" -> "X"."""
    name = re.sub(r"\s+concepts$", "", _WORDING.sub("", text)).strip()
    return name or text


# "Exposure to cloud platforms" asks for cloud platforms. Only whole phrases: "Work ethic" and
# "Knowledge sharing" are names themselves.
_LEAD_IN = re.compile(
    r"^(?:(?:you\s+)?(?:have|has)\s+(?:an?\s+)?)?(?:(?:strong|solid|good|proven|demonstrated)\s+)*"
    r"(?:exposure to|background in|familiarity with|familiar with|"
    r"(?:proficiency|proficient|knowledge|experience|experienced) (?:in|with|of)|"
    r"work(?:ed|ing)? with|worked in|using|(?:(?<=have )|(?<=has ))used|"
    # "Used Salesforce" and "Experience SQL", but not "Used car sales" or "Experience required"
    r"used(?=\s+(?-i:[A-Z]))|experience(?=\s+(?:\w+ing\b|(?-i:[A-Z]))))\s+(?=\S)",
    re.I,
)
_DETAIL = re.compile(
    r"\s*\([^)]*\)|,?\s+(?:such as|for example|e\.g\.|including)\s.*$|,\s+with (?:a|an|the)\s.*$",
    re.I | re.S,
)
_BARE_KIND = re.compile(
    r"^(?:the\s+)?(?:tools?|technolog(?:y|ies)|frameworks?|languages?|platforms?|databases?|"
    r"skills?|solutions?|standards?|systems?)$",
    re.I,
)
# Ordinary words that start a requirement with a capital letter; names keep theirs.
_ORDINARY = frozenset(
    {"ability", "academic", "basic", "bachelor's", "clear", "communication", "degree", "experience"}
    | {"familiarity", "good", "knowledge", "leading", "managing", "mentoring", "people"}
    | {"proficiency", "project", "relevant", "strong", "team", "technical", "understanding"}
    | {"bug", "codebase", "feature", "performance", "algorithms", "debugging", "refactoring"}
    | {"working", "written", "data", "cloud", "database", "integration", "software", "system"}
)


_ONE_WORD = frozenset({"algorithms", "debugging", "refactoring"})


def plain_name(text: str) -> str:
    """A requirement as it reads inside a sentence: "Strong proficiency in Java or Kotlin" ->
    "Java or Kotlin"; "iPaaS (...) solutions such as N8N and Zapier" -> "iPaaS solutions"."""
    name = short_name(" ".join(text.split()).rstrip(" ."))
    name = _LEAD_IN.sub("", name)
    cut = _DETAIL.sub("", name).strip(" ,;:")
    if cut and not _BARE_KIND.match(cut):
        name = cut
    first, _, rest = name.partition(" ")
    lower = first.lower() in (_ORDINARY if rest else _ONE_WORD)
    return f"{first.lower()} {rest}".strip() if lower else name


# What a job post adds to a skill: how deep, and how much ("500 nodes", "5+ years of").
_DEPTH = re.compile(
    r"\b(?:strong|solid|proven|deep|extensive|advanced|expert(?:ise)?(?:\s+(?:in|with|of))?|"
    r"proficien(?:t|cy)(?:\s+(?:in|with|of))?|mastery(?:\s+of)?|specialist|seasoned|senior)\b\s*",
    re.I,
)
_AMOUNT = re.compile(
    r"(?<![\w.])[$\u20ac\u00a3]?\d[\d.,]*+\s?(?:\+|%|[km]\b|(?:thousand|million|billion)\b)?"
    r"\s*(?:(?=[a-z])\w+s\b|(?<=[+%]))(?:\s+of\b)?",
    re.I,
)
# A number that is part of a name: "ISO 27001 audits", "Microsoft 365 tools".
_NUMBERED = re.compile(
    r"\b(?:ISO|IEC|IEEE|EN|DIN|PCI|SOC|IFRS|Microsoft|Office|Windows|Dynamics|Section|Level|Type)"
    r"\s+$"
)
# Left hanging once the amount after it is gone: "running clusters of", "at least".
_HANGING = frozenset(
    {"of", "with", "for", "to", "in", "over", "and", "at", "least", "most", "more", "than", "up"}
)
MAX_ASKED = 300  # characters of a requirement that its name is read from


def _without_hanging(text: str) -> str:
    words = text.strip(" ,;:-").split()
    while words and words[-1].lower().strip(",") in _HANGING:
        words.pop()
    for size in (1, 2):  # "handling", "running clusters", but never the whole name
        if len(words) > size and words[-size].lower().endswith("ing"):
            words = words[:-size]
            break
    return " ".join(words).strip(" ,;:-")


def answer_name(answer: Answer) -> str:
    """What a "yes" was about, for the stored fact. A tool the user named, or the requirement's
    plain name without the depth and the amounts that only the job post states: the user said
    yes to the skill, not to the post's sentence (hard rule 1)."""
    if answer.named and answer.about:
        return answer.about
    asked = (answer.about or answer.requirement_text or answer.key)[:MAX_ASKED]
    name = plain_name(asked)
    said = normalise(f"{answer.text} {answer.what} {answer.scale} {answer.when}")
    at = 0
    while amount := _AMOUNT.search(name, at):
        number = re.sub(r"\D+$", "", amount.group()).strip()
        if re.search(rf"(?<![\d.,]){re.escape(number)}(?!\d)", said) or _NUMBERED.search(
            name[: amount.start()]
        ):
            at = amount.end()
            continue
        head = _without_hanging(name[: amount.start()])
        if head:
            name = head
            break
        name, at = re.sub(r"^\W*(?:of|in|with)\s+", "", name[amount.end() :].strip()), 0
    name = _DEPTH.sub(
        lambda m: m.group() if normalise(m.group()).split()[0] in said.split() else "", name
    ).strip(" ,;:-")
    name = plain_name(name) if name else ""
    return name or plain_name(asked)


_AT_SCALE = re.compile(r"\s*\b(?:in\s+(?:a\s+)?production|at\s+scale)\b", re.I)
_TAIL_OF_NAME = re.compile(r"\s(?:with|using|including|via)\s", re.I)


def confirmed_name(answer: Answer) -> str:
    """The part of a job post's line that the user's yes covers, as evidence for a CV line. When
    the user named some of its tools, only those; "in production" only at that level (hard
    rule 1)."""
    if answer.named:
        return ", ".join(answer.named)
    name = answer_name(answer)
    if answer.level not in ("production", "led"):
        name = _AT_SCALE.sub("", name).strip(" ,") or name
    said = f"{answer.text}\n{answer.what}"
    asked = find_terms(name, in_list=True)
    told = {t for t in asked if mentions(said, t, in_list=True)}
    if told and told != asked:
        return ", ".join(sorted(told))
    if told and (tail := _TAIL_OF_NAME.search(name)) and unstated(name[tail.end() :], said):
        head = name[: tail.start()]
        if find_terms(head, in_list=True):
            return head
    return name


@dataclass
class GapItem:
    number: int
    requirement: Requirement
    status: str  # partial or missing
    evidence: str = ""
    note: str = ""

    @property
    def confirm(self) -> bool:
        """Partial items get a confirmation question, not a gap question (S3-T14)."""
        return self.status == "partial"

    def question(self) -> str:
        if self.confirm:
            shown = f'"{self.evidence}"' if self.evidence else "something close"
            name = short_name(self.requirement.text)
            return f"{self.number}. Your CV shows {shown}. Does that cover {name}?"
        return f"{self.number}. {self.requirement.text}: have you used it? Where and how?"


def gap_items(
    view: ResultsView,
    requirements: Sequence[Requirement],
    stored: Mapping[str, Answer] | None = None,
) -> tuple[list[GapItem], list[ResultItem]]:
    """Open gap items, and items skipped because the profile already holds a "no" for them
    (reported as "not in your profile")."""
    by_id = {r.id: r for r in requirements}
    stored = stored or {}
    open_items: list[GapItem] = []
    not_in_profile: list[ResultItem] = []
    for item in view.items:
        if item.group not in ("partial", "missing"):
            continue
        requirement = by_id[item.requirement_id]
        key = requirement.key or requirement_key(requirement)
        answer = stored.get(key)
        if answer is not None and answer.status == "no":
            not_in_profile.append(item)
            continue
        open_items.append(GapItem(item.number, requirement, item.group, item.evidence, item.note))
    return open_items, not_in_profile


# ---------------------------------------------------------------------------
# Which of the named tools the user means

_SEGMENT = re.compile(r"[.;\n]+(?=\s|$)|\bbut\b", re.I)


_OPTION = re.compile(r"\s*,\s*(?:or\s+)?|\s+or\s+")
_PROPER = re.compile(r"[A-Z][\w+#.-]*(?: [A-Z][\w+#.-]*){0,2}")


# "Power BI, or have worked with Docker": the second option is Docker.
_OPTION_LEAD_IN = re.compile(
    r"^(?:(?:you\s+)?(?:have\s+|has\s+)?(?:worked|work|working|used|using|experience|"
    r"familiar(?:ity)?|knowledge)\s+(?:with\s+|of\s+|in\s+)?)",
    re.I,
)


def options(requirement: Requirement) -> list[str]:
    """The names a requirement lets you choose from: "Java or Kotlin", "tools such as A and B"."""
    if requirement.listed:
        return list(requirement.listed)
    if requirement.category != "skill":
        return []
    name = plain_name(requirement.text)
    parts = alternatives(name)
    if len(parts) > 1 and all(is_known(p) for p in parts):
        return parts
    # Names no word list has ("HubSpot, Klaviyo or Marketo") are told by how they are written.
    parts = [_OPTION_LEAD_IN.sub("", p.strip()) for p in _OPTION.split(name) if p.strip()]
    named = re.search(r"\bor\b", name) and all(_PROPER.fullmatch(p) for p in parts)
    return parts if len(parts) > 1 and named else []


_CLAUSE = re.compile(r",|(?<=\byes)\s+(?=\w)", re.I)
_YES_WORD = re.compile(r"\b(?:yes|yeah|yep)\b", re.I)
_NOT_THIS = re.compile(
    r"\b(?:no|nope|nah|none|never|not|neither|nor|without|except|excluding|apart\s+from"
    r"|other\s+than|cannot|(?:do|does|have|has|did|had|ca|is|was)n['’]?t)\b",
    re.I,
)
# After a no: words that say nothing new, so the no is about what came before ("SOAP not yet").
_AFTER_NO = re.compile(
    r"(?:\W|\b(?:i|have|had|used?|tried|touched|done|worked|with|really|yet|ever|at\s+all|it|that"
    r"|one|them|sorry|experience|any)\b)*",
    re.I,
)


def names_said(names: Sequence[str], text: str) -> list[str]:
    """The names the text claims. A no covers what follows it ("SOAP at Company A, not SFTP") or,
    at the end of a clause, what stands before it ("REST yes, SOAP no"). When a list ends in a
    no ("REST, SOAP no"), it is unclear which ones it is about, so none is claimed."""
    claimed: list[str] = []

    def named(part: str) -> list[str]:
        said = [n for n in names if mentions(part, n, in_list=True)]
        return said or [n for n in names if misspelt(n, part)]

    for segment in _SEGMENT.split(text):
        refusing = False
        bare: list[str] = []  # names only listed so far, with nothing said about them
        for clause in _CLAUSE.split(segment):
            no = _NOT_THIS.search(clause)
            if no is None:
                if _YES_WORD.search(clause):
                    refusing = False
                if refusing:
                    continue
                found = named(clause)
                rest = normalise(clause)
                for name in found:
                    rest = rest.replace(normalise(name), " ")
                if re.search(r"\w", re.sub(r"\b(?:and|or)\b", " ", rest)):
                    claimed += bare + found
                    bare = []
                else:
                    bare += found
                continue
            before = named(clause[: no.start()])
            if before and _AFTER_NO.fullmatch(clause[no.end() :]):
                bare = []  # "SOAP no": about the names before it, and only those
                refusing = False
                continue
            if not _YES_WORD.search(clause[no.end() :]) and not refusing:
                claimed += bare + before
            bare = []
            refusing = True
        claimed += bare
    return [n for n in names if n in claimed]


def with_names(answer: Answer, requirement: Requirement) -> Answer:
    """The answer with the tools the user named, so a yes to one name of a list is never taken
    as a yes to the others."""
    names = options(requirement)
    if not names or answer.status != "yes":
        return answer
    named = names_said(names, f"{answer.text}\n{answer.what}")
    if named:
        return answer.model_copy(update={"named": named, "about": ", ".join(named), "choices": []})
    if not requirement.listed:  # "Java or Kotlin": which one is not known yet
        return answer.model_copy(update={"choices": names})
    kind = plain_name(requirement.text)  # "tools such as A and B": a similar tool is fine
    if names_said(names, kind):
        return answer.model_copy(update={"choices": names})
    return answer.model_copy(update={"about": kind})


# ---------------------------------------------------------------------------
# Parsing answers


class ParsedAnswer(BaseModel):
    item: int
    status: Literal["yes", "no", "skip", "unclear"]
    kind: Literal["work", "project", "certification", "skill"] = "work"
    where: str = ""
    what: str = ""
    scale: str = ""
    when: str = ""
    level: Literal["familiar", "used", "production", "led", ""] = ""
    text: str = ""


class ParseReply(BaseModel):
    answers: list[ParsedAnswer]
    unmapped: list[str] = []
    count: list[int] = []  # other items the user wants counted
    count_all: bool = False


# Whole messages (or whole clauses) that code reads itself, so a plain reply such as "count
# them" is never handed back as an answer nobody understood.
_POLITE = r"(?:(?:ok(?:ay)?|yes|yeah|yep|sure|please|and|just|then|no|nope)\W+)*"
_THEM = (
    r"(?:them|those|these|everything|both|all|(?:(?:all|both|any|either)\s+)?(?:of\s+)?"
    r"(?:them|those|these|the\s+(?:others?|rest)))(?:\s+(?:all|both|two|three|four|five))?"
)
_ONE = r"(?:it|that|this)"
_TAIL = r"(?:\s+(?:as\s+well|too|also|please|now|then))*"
_SCORE = r"(?:\s+(?:in|into|to|towards?|for)\s+(?:my|the)\s+score)"
_COUNT_ALL = re.compile(
    rf"^\W*{_POLITE}(?:you\s+(?:can|should)\s+)?(?:count\s+{_THEM}{_SCORE}?"
    rf"|(?:include|add)\s+{_THEM}{_SCORE}){_TAIL}\W*$",
    re.I,
)
_COUNT_NONE = re.compile(
    rf"^\W*{_POLITE}(?:(?:don'?t|do\s+not)\s+count\s+(?:{_THEM}|any(?:\s+of\s+(?:them|those|these))?)"
    rf"{_SCORE}?|leave\s+{_THEM}\s+out\s+of\s+(?:my|the)\s+score"
    rf"|count\s+none(?:\s+of\s+(?:them|those|these))?){_TAIL}\W*$",
    re.I,
)
# Shorter forms that only mean the score right after "Should I count them?".
_ASKED_ALL = re.compile(
    rf"^\W*{_POLITE}(?:count|include|add)\s+(?:{_THEM}|{_ONE}){_SCORE}?{_TAIL}\W*$", re.I
)
_ASKED_NONE = re.compile(
    rf"^\W*{_POLITE}(?:(?:don'?t|do\s+not)(?:\s+(?:count|include|add)\s+(?:{_THEM}|{_ONE}|any))?"
    rf"|(?:leave|keep)\s+(?:{_THEM}|{_ONE})\s+out){_SCORE}?{_TAIL}\W*$",
    re.I,
)
_NONE_OF_THEM = re.compile(
    r"^\W*(?:(?:no|nope|sorry|ok(?:ay)?)\W+)*(?:"
    r"(?:i\s+(?:have|know|did|do|(?:have\s+)?used?)\s+|i'?ve\s+(?:used|got|done)\s+)?none(?:\s+of\s+"
    r"(?:them|these|those|the\s+missing\s+(?:ones|items)|the\s+(?:others|rest)))?"
    r"|i\s+(?:don'?t|do\s+not)\s+(?:have|know)\s+any(?:\s+of\s+(?:them|these|those|the\s+missing\s+"
    r"(?:ones|items)|the\s+(?:others|rest)))?"
    r"|no\s+to\s+(?:all|the\s+rest|everything)(?:\s+of\s+(?:them|these|those))?)\W*$",
    re.I,
)
_YES = re.compile(
    r"^\W*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please(?:\s+do)?|yes\W+please|of\s+course|"
    r"yes,?\s+i'?ll\s+explain)\W*$",
    re.I,
)
_NO = re.compile(r"^\W*(?:no|nope|nah|not\s+really|no\W+(?:thanks|thank\s+you|sorry))\W*$", re.I)


def count_choice(text: str, asked: bool = False) -> Literal["all", "none"] | None:
    """ "count them" -> all; "don't count them" -> none; anything else (also "count 13") -> None.
    `asked`: the last message asked whether to count them, so "include it" is an answer too."""
    if _COUNT_NONE.match(text) or (asked and _ASKED_NONE.match(text)):
        return "none"
    return "all" if _COUNT_ALL.match(text) or (asked and _ASKED_ALL.match(text)) else None


def none_of_them(text: str) -> bool:
    """ "none of them", "no to all": a no to every missing item."""
    return bool(_NONE_OF_THEM.match(text))


def bare_reply(text: str) -> Literal["yes", "no"] | None:
    """A message that is only a yes or a no."""
    if _YES.match(text):
        return "yes"
    return "no" if _NO.match(text) else None


_DECLINED = re.compile(
    r"^\W*(?:no|nope|nah|no\W+(?:thanks|thank\s+you)|not\s+(?:right\s+)?now|(?:maybe\s+)?later)\W*$",
    re.I,
)


def declines(text: str) -> bool:
    """ "no thanks", "not now": no letter after all, not the name of a company."""
    return bool(_DECLINED.match(text))


@dataclass
class ParsedBatch:
    answers: list[Answer] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    unclear: list[int] = field(default_factory=list)  # talked about, but no yes or no
    unmapped: list[str] = field(default_factory=list)
    count_ids: list[str] = field(default_factory=list)
    count_all: bool = False
    count_none: bool = False

    def clarification(self) -> str:
        if not self.unmapped:
            return ""
        quoted = " and ".join(f'"{u}"' for u in self.unmapped)
        return (
            f"{quoted} {'is' if len(self.unmapped) == 1 else 'are'}n't on this job's list, so it "
            "won't change your score. Which number is it about, if you meant something on the list?"
        )


def _render_items(items: Sequence[GapItem], others: Sequence[ResultItem]) -> str:
    lines = [f"{i.number}: {i.requirement.text}" for i in items]
    lines += [f"{o.number}: {o.text} (count in score?)" for o in others]
    return "\n".join(lines)


def without_names(text: str) -> str:
    """The text without company names, so "at Orchid Learning" says nothing about learning."""
    return _NAME_AFTER.sub(" ", text)


def _render_questions(questions: Sequence[GapQuestion], followup: str) -> str:
    lines = [
        f"{n}. (item{'' if len(q.items) == 1 else 's'} {', '.join(map(str, q.items))}) {q.text}"
        for n, q in enumerate(questions, 1)
    ]
    if followup:
        lines.append(f"Just asked: {followup}")
    return "\n".join(lines) or "(none)"


# "The first one", "your second question": a question by its place, not by a skill.
_BY_PLACE = re.compile(
    r"\b(?:first|second|third|fourth|last|other|others|rest|former|latter)\b", re.I
)


# "the other two": a pointer to what was asked, never the name of a skill.
_ONLY_A_POINTER = re.compile(
    r"^\W*(?:the\s+)?(?:first|second|third|fourth|last|other|others|rest|former|latter|both)"
    r"(?:\s+(?:one|ones|two|three|\d))?\W*$",
    re.I,
)


def _said_by_user(part: str, message: str) -> bool:
    """At least one word of it is the user's: the model sometimes returns a line of the item
    list as a part of the message."""
    return bool(set(_tokens(part)) & set(_tokens(message)))


async def parse_answers(
    message: str,
    open_items: Sequence[GapItem],
    llm: LLMClient,
    other_items: Sequence[ResultItem] = (),
    exempt: Collection[int] = (),
    questions: Sequence[GapQuestion] = (),
    followup: str = "",
    bank: FactBank | None = None,
) -> ParsedBatch:
    """Map one message to item numbers. Text that maps to no open item is returned as
    `unmapped` and nothing is stored for it (S3-T02). Items in `exempt` (a pending follow-up)
    may be answered without being named, and so may items the `questions` on screen asked about
    when the message names no item or points at a question by its place. The details of an
    answer are kept only as far as the message says them; `bank`: the jobs a place may name."""
    messages = build_messages(
        "parse_answers",
        {
            "items": _render_items(open_items, other_items),
            "questions": _render_questions(questions, followup),
            "user_message": sanitise(message),
        },
    )
    reply = await llm.chat(
        "parse_answers", messages, ParseReply, 0.1, max_output_tokens=PARSE_OUTPUT_TOKENS
    )
    assert isinstance(reply, ParseReply)
    by_number = {i.number: i for i in open_items}
    single = len(open_items) == 1  # a follow-up answers the one pending item
    others = {o.number: o for o in other_items}
    batch = ParsedBatch(
        unmapped=[u for u in reply.unmapped if _said_by_user(u, message)],
        count_all=reply.count_all,
    )
    seen: set[int] = set()
    if _BY_PLACE.search(message) or not any(mentioned(i, message) for i in open_items):
        exempt = {*exempt, *(n for q in questions for n in q.items)}
    for parsed in reply.answers:
        written = number_written(parsed.text, message)
        if (
            written is not None
            and written != parsed.item
            and written in by_number
            and not re.search(rf"(?<!\d){parsed.item}(?!\d)", parsed.text)
        ):
            log.info("parsed answer renumbered from=%d to=%d", parsed.item, written)
            parsed = parsed.model_copy(update={"item": written})  # the user's number wins
        item = by_number.get(parsed.item)
        guarded = not single and parsed.item not in exempt
        if item is not None and guarded and not mentioned(item, message):
            log.info("parsed answer for an item the message does not mention item=%d", parsed.item)
            continue  # never guessed (S3-T02): the model filled in an item nobody mentioned
        if item is None or parsed.item in seen:
            if parsed.text.strip():
                batch.unmapped.append(parsed.text.strip())
            continue
        seen.add(parsed.item)
        if parsed.status == "skip":
            batch.skipped.append(parsed.item)
            continue
        if parsed.status == "unclear" and still_learning(parsed.text, message):
            parsed = parsed.model_copy(update={"status": "yes", "level": "familiar"})
        if parsed.status == "unclear" and someone_else_did(item, message, open_items):
            parsed = parsed.model_copy(update={"status": "no", "level": ""})
        if parsed.status == "unclear":
            batch.unclear.append(parsed.item)
            continue
        if parsed.status == "yes" and (clause := plainly_refused(item, message, open_items)):
            log.info("yes for a refused item read as no item=%d", parsed.item)
            parsed = ParsedAnswer(item=parsed.item, status="no", kind="skill", text=clause)
        requirement = item.requirement
        level = level_said(parsed, item, message, open_items)
        asked_at = [q.where for q in questions if parsed.item in q.items and q.where]
        parsed = only_said(parsed, message, asked_at, bank)
        batch.answers.append(
            with_names(
                Answer(
                    key=requirement.key or requirement_key(requirement),
                    requirement_text=requirement.text,
                    item_number=parsed.item,
                    status=status_for(parsed.status, level, parsed.text, message),
                    kind=parsed.kind,
                    where=parsed.where.strip(),
                    what=parsed.what.strip(),
                    scale=parsed.scale.strip(),
                    when=parsed.when.strip(),
                    level=level,
                    text=parsed.text.strip(),
                ),
                requirement,
            )
        )
    if batch.answers:
        batch.unmapped = [u for u in batch.unmapped if not _ONLY_A_POINTER.match(u)]
    for item in open_items:  # a bare "6 no" or "GraphQL no" the model left out
        if item.number in seen:
            continue
        clause = bare_negative(item, message, open_items)
        if not clause:
            continue
        log.info("bare negative answer added in code item=%d", item.number)
        seen.add(item.number)
        batch.unmapped = [u for u in batch.unmapped if u.strip().lower() != clause.lower()]
        requirement = item.requirement
        batch.answers.append(
            Answer(
                key=requirement.key or requirement_key(requirement),
                requirement_text=requirement.text,
                item_number=item.number,
                status="no",
                kind="skill",
                text=clause,
            )
        )
    if _ABOUT_COUNTING.search(message):  # never counted because the model thought it helps
        chosen = [others[n] for n in reply.count if n in others]
        batch.count_ids = [o.requirement_id for o in _counted(chosen, message)]
    else:
        batch.count_all = False
    # "count them" in the message is a choice about the score, never an unclear answer.
    choices = {count_choice(part) for part in _CLAUSE_END.split(sanitise(message))} - {None}
    if choices:
        batch.unmapped = [
            u for u in batch.unmapped if count_choice(u) is None and bare_reply(u) is None
        ]
        batch.count_none = choices == {"none"}
        batch.count_all = not batch.count_none
        if batch.count_none:
            batch.count_ids = []
    return batch


def only_said(
    parsed: ParsedAnswer, message: str, asked_at: Sequence[str], bank: FactBank | None
) -> ParsedAnswer:
    """The parsed answer without the details the user did not give: the model also reads the job
    post's lines, and an invented detail would later be its own evidence (hard rule 1)."""
    empty = {
        name: ""
        for name in ("what", "scale", "when", "text")
        if (value := getattr(parsed, name).strip()) and unstated(value, message)
    }
    where = parsed.where.strip()
    if where and where not in asked_at and unstated(where, message):
        role = find_role(where, bank) if bank else None
        if role is None or not (_place_words(role) & set(tokens(message))):
            empty["where"] = ""
    if empty:
        log.info("details the message does not hold left out item=%d n=%d", parsed.item, len(empty))
    return parsed.model_copy(update=empty)


# Parts of company names that point at no company in particular.
_ANY_COMPANY = frozenset(
    {"company", "co", "inc", "ltd", "llc", "gmbh", "plc", "corp", "group", "limited", "the"}
    | {"and", "of", "for", "in", "at", "a", "an", "my", "i"}
)


def _place_words(role: Fact) -> set[str]:
    return set(tokens(role.company or "")) - _ANY_COMPANY


_RATE = re.compile(
    r"\b(?:\d[\d,.]{2,12}|\d{1,3}(?:\.\d{1,3})?\s?[km])\b[\w ]{0,30}?"
    r"(?:/|\b(?:a|an|per|each|every)\s)\s?(?:s|sec|seconds?|min|minutes?|hours?|days?)\b",
    re.I,
)
_SAID_PRODUCTION = re.compile(
    r"\bprod(?:uction)?\b|\bat\s+scale\b|\blive\b|\b(?:customers|users|clients)\b", re.I
)
_SAID_LED = re.compile(
    r"\b(?:led|lead|leads|leading|leader|manag(?:e|ed|es|er|ing)|head(?:ed|ing)?|"
    r"supervis(?:e|ed|or|ing)|direct(?:ed|ing)|oversaw|spearheaded|in\s+charge|"
    r"(?:responsible\s+for|ran|run|running|had)\s+(?:a|the|my|our|\d+)\s+(?:\w+\s+)?"
    r"(?:team|group|squad|people|devs|developers|engineers)|report(?:ed|ing)?\s+to\s+me|"
    r"under\s+me|my\s+team)\b",
    re.I,
)


def _about_item(item: GapItem, message: str, open_items: Sequence[GapItem]) -> list[str]:
    """The clauses of the message about this item: those that name it, the ones after them until
    another item is named, and those before any is named."""
    out: list[str] = []
    owners: set[int] = set()
    for clause in _CLAUSE_END.split(sanitise(message)):
        number = _ITEM_NUMBER.match(clause)
        written = int(number.group(1)) if number else 0
        named = {i.number for i in open_items if i.number == written or names_skill(i, clause)}
        owners = named or owners
        if clause.strip() and (not owners or item.number in owners):
            out.append(clause)
    return out


def level_said(
    parsed: ParsedAnswer, item: GapItem, message: str, open_items: Sequence[GapItem]
) -> str | None:
    """The level, never above "used" without words for it: the user's own part or clauses for
    "led", the message for "production". A clause that says no counts for neither."""
    level = level_for(parsed.level, parsed.text, message)
    if level not in ("production", "led"):
        return level
    clauses = [c for c in _CLAUSE_END.split(sanitise(message)) if not _NEGATION.search(c)]
    mine = _about_item(item, message, open_items)
    part = _own_words(parsed.text, message)
    if not any(names_skill(i, part) or i.number == number_written(part, message)
               for i in open_items if i is not item):  # fmt: skip
        mine += _CLAUSE_END.split(part)
    mine = [c for c in mine if not _NEGATION.search(c)]
    led = any(_SAID_LED.search(c) for c in mine)
    ran = any(p.search(c) for c in clauses for p in (_SAID_PRODUCTION, _RATE, _SAID_LED))
    if led if level == "led" else ran:
        return level
    log.info("level without words for it left out item=%d", parsed.item)
    if any(_PRODUCTION_WORDS.search(c) for c in mine):
        return "production"
    words = level_from_words(parsed.text, message)
    return words if words in ("familiar", "used") else None


def plainly_refused(item: GapItem, message: str, open_items: Sequence[GapItem]) -> str:
    """The clause that says a plain no to this item ("10 no"), when nothing else in the message
    speaks for it; or ""."""
    refusal = bare_negative(item, message, open_items)
    if not refusal:
        return ""
    after = False
    for clause in _CLAUSE_END.split(sanitise(message)):
        clause = clause.strip()
        if clause == refusal:
            after = True
            continue
        number = _ITEM_NUMBER.match(clause)
        written = int(number.group(1)) if number else 0
        if (written == item.number or names_skill(item, clause)) and not _NEGATION.search(clause):
            return ""
        others = any(i.number == written or names_skill(i, clause) for i in open_items)
        if after and _YES_WORD.search(clause) and not others:
            return ""  # "10 no. I mean yes, at Company B"
    return refusal


def no_answers(items: Sequence[GapItem], message: str) -> list[Answer]:
    """A no for each of these items, in the user's own words."""
    return [
        Answer(
            key=i.requirement.key or requirement_key(i.requirement),
            requirement_text=i.requirement.text,
            item_number=i.number,
            status="no",
            kind="skill",
            text=" ".join(message.split()),
        )
        for i in items
    ]


_LED_WORDS = re.compile(r"\b(led|lead|leading|managed|managing)\b", re.I)
_PRODUCTION_WORDS = re.compile(r"\bin production\b|\bat scale\b", re.I)


def _own_words(part: str, message: str) -> str:
    """The part with spaces normalised if it appears in the message as written, else ""."""
    part = " ".join(part.split())
    if not part or part.lower() not in " ".join(sanitise(message).split()).lower():
        return ""
    return part


def number_written(part: str, message: str) -> int | None:
    """The item number the user wrote at the start of this part ("9 i led 4 devs" -> 9).
    If the model files a part under a different number than the user wrote, the user's
    number wins (rule 9: code decides)."""
    match = _ITEM_NUMBER.match(_own_words(part, message))
    return int(match.group(1)) if match else None


# A leading number that is a quantity ("3 years", "50k a day", "4 devs") is not an item number.
_ITEM_NUMBER = re.compile(
    r"\s*#?(\d{1,2})(?![\d.,]\d)(?!\d)(?!\s*(?:years?|yrs?|months?|weeks?|days?|hours?|k\b|%|\+"
    r"|people|devs?|developers?|engineers?|x\b|times\b))",
    re.I,
)


def level_from_words(part: str, message: str) -> str:
    """A level the user stated in their own words for this item, when the model left it
    empty (live: "9 i led 4 devs" came back with no level, so the wrong follow-up was asked).
    Only the item's part as it appears in the message counts, never the model's rewording;
    "leadership" alone is not enough, since it may just repeat the item's name. Learning words
    mean familiar; local use or plain use verbs ("wrote", "set up") mean used (Stage 11).
    A name after "at", "for" or "from" ("at Orchid Learning") is not a learning word."""
    part = _NAME_AFTER.sub(" ", _own_words(part, message))
    if not part.strip():
        return ""
    if _LED_WORDS.search(part):
        return "led"
    if _PRODUCTION_WORDS.search(part):
        return "production"
    if _LEARNING_WORDS.search(part):
        return "familiar"
    if _LOCAL_WORDS.search(part) or _USED_WORDS.search(part):
        return "used"
    return ""


def level_for(model_level: str, part: str, message: str) -> str | None:
    """The model's level, or the user's words when it gave none. Use only on the user's own
    machine ("only locally on my laptop", "minikube at home") is `used`, as the prompt defines
    it, even when the model says familiar; learning words keep familiar (Stage 11 baseline:
    the model read local use as familiar). So is a use verb with no learning or light-use
    words ("I set up our e2e tests"; fresh cases, 2026-12-07)."""
    words = level_from_words(part, message)
    if not model_level:
        return words or None
    own = _own_words(part, message)
    if (
        model_level == "familiar"
        and words == "used"
        and (_LOCAL_WORDS.search(own) or not _LIGHT_WORDS.search(own))
    ):
        return "used"
    return model_level


def status_for(model_status: str, level: str | None, part: str, message: str) -> str:
    """A "no" that comes with a level, from words that hold no negation ("kubernetes: only
    minikube at home"), is the model misreading "only": the user has used it."""
    own = _own_words(part, message)
    if model_status == "no" and level and own and not _NEGATION.search(own):
        return "yes"
    return model_status


_ABOUT_COUNTING = re.compile(r"\b(?:count\w*|includ\w+|score)\b", re.I)
_KIND_WORDS = {
    "education": re.compile(
        r"\b(?:degree|bachelor|master|bsc|msc|phd|diploma|studied|education|university)\w*", re.I
    ),
    "experience_years": re.compile(r"\byears?\b", re.I),
}


def _counted(chosen: Sequence[ResultItem], message: str) -> list[ResultItem]:
    """ "Count the degree" counts the degree only, whatever else the model adds. Without a
    number or a kind in the message ("count both") the model's choice stands."""
    said = {int(n) for n in re.findall(r"\b\d+\b", message)}
    named = [
        o
        for o in chosen
        if o.number in said or (k := _KIND_WORDS.get(o.category)) and k.search(message)
    ]
    return named or list(chosen)


_TAKEN_BACK = re.compile(
    r"\b(?:scratch\s+that|take\s+(?:that|it)\s+back|my\s+mistake|i\s+was\s+wrong|"
    r"(?:never|did(?:n['’]?t|\s+not)|have(?:n['’]?t|\s+not))\s+(?:really\s+|actually\s+)?"
    r"(?:use|used|do|did|done|work|worked))\b",
    re.I,
)


def taken_back(message: str) -> bool:
    """ "Scratch that, I never used it at work": the earlier yes no longer holds."""
    return _TAKEN_BACK.search(message) is not None


_STILL_LEARNING = re.compile(
    r"\b(?:learning|learnt|learned|tutorials?|(?:online|weekend|evening|notebook)\s+course|"
    r"read\s+about|played\s+with|tried\s+it)\b",
    re.I,
)
_WISH = re.compile(
    r"\b(?:want|wish|hope|would|love|like\s+to|plan|planning|could|will)\b|['’]d\b", re.I
)


_SOMEONE_ELSE = re.compile(
    r"\b(?:colleagues?|team|friends?|boss|manager|everyone|everybody|somebody|someone|people|"
    r"they|he|she|we|others?)\b",
    re.I,
)


_OTHERS_WORK = re.compile(
    r"\b(?:colleagues?|teammates?|co-?workers?|someone\s+else|(?:an)?other\s+team|manager|boss)"
    r"\b[^.?!]*\b(?:did|does|handled|handles|ran|runs|built|wrote|owned|set\s+up|took\s+care)\b",
    re.I,
)
# Any part of the user's own keeps it a question, except having only looked at the work.
_OWN_PART = re.compile(
    r"\b(?:I|we)\b(?!\s+(?:only|just)\s+(?:read|saw|watched|looked|heard)\b)|\b(?:me|us|our)\b"
    r"|\bmy\b(?!\s+(?:colleagues?|teammates?|co-?workers?|manager|boss)\b)|\bif\b|\?",
    re.I,
)


def someone_else_did(item: GapItem, message: str, open_items: Sequence[GapItem]) -> bool:
    """ "A colleague did all the JMeter stuff, I only read the results": not the user's own
    work, so a no. Only the sentences about this item count, or the whole message when it names
    no item. "My colleague did most, I helped" stays a question."""
    sentences = [s for s in re.split(r"(?<=[.!?;])\s+|\n+", message) if s.strip()]
    about = [s for s in sentences if mentioned(item, s)]
    if not about:
        if any(mentioned(i, message) for i in open_items):
            return False
        about = sentences
    said = " ".join(about)
    if any(mentioned(i, said) for i in open_items if i is not item):
        return False  # one sentence about two items: whose work is whose is not clear
    own = re.sub(r"\bnot\s+(?:me|I)\b", " ", message, flags=re.I)
    return bool(_OTHERS_WORK.search(said)) and not _OWN_PART.search(own)


def still_learning(part: str, message: str) -> bool:
    """ "I'm still learning Airflow", "SEO I've only read about": a little, but a clear yes at
    the lowest level. Not "I'd love to learn it"."""
    said = without_names(_own_words(part, message))
    if _WISH.search(said) or _NOT_THIS.search(said) or _SOMEONE_ELSE.search(said):
        return False
    return bool(_STILL_LEARNING.search(said) and re.search(r"\bI\b", said, re.I))


_LEARNING_WORDS = re.compile(
    r"\b(learning|learnt|learned|tried|trying|tutorials?|courses?|basics?|basic|read about|"
    r"played with)\b",
    re.I,
)
# Light use keeps familiar even with a use verb ("used it once").
_LIGHT_WORDS = re.compile(
    r"\b(once|a bit|a little|briefly|a few times|small|toy|hello world|side quest)\b", re.I
)
# Company or school names after at/for/from ("at Orchid Learning", "for Acme Courses").
_NAME_AFTER = re.compile(r"\b(?:at|for|from)\s+[A-Z][\w&'.-]*(?:\s+[A-Z][\w&'.-]*)*")
_LOCAL_WORDS = re.compile(
    r"\b(locally|on my (?:own )?(?:laptop|machine|pc|computer)|at home|home ?lab)\b", re.I
)
_USED_WORDS = re.compile(
    r"\b(used|using|wrote|written|built|set up|configured|deployed|maintained)\b", re.I
)
_NEGATION = re.compile(
    r"\b(no|nope|nah|none|never|not|don'?t|doesn'?t|haven'?t|hasn'?t|didn'?t|n/a)\b", re.I
)
# Words that may sit next to an item and a negation in a bare "no" ("no experience with it").
_NEGATIVE_FILLER = frozenset(
    {"i", "i've", "ive", "have", "has", "had", "any", "experience", "with", "in", "it", "at"}
    | {"all", "really", "yet", "sorry", "that", "this", "one", "item", "for"}
)
_CLAUSE_END = re.compile(r"[.!?;]+(?=\s|$)|[,\n]+")
_TOKEN = re.compile(r"[\w'/+#.-]+")


def _tokens(text: str) -> list[str]:
    return [t.strip(".").lower() for t in _TOKEN.findall(text) if t.strip(".")]


def bare_negative(item: GapItem, message: str, open_items: Sequence[GapItem]) -> str:
    """The clause of the message that says a plain no to this item and nothing else ("6 no",
    "GraphQL no", "no terraform"), or "". The clause must name this item and no other open
    item; every other word must be a negation or filler. Anything longer is left to the
    model (Stage 11 baseline: the model dropped short "no" answers in a list)."""
    names = set(_tokens(item.requirement.text)) | set(_tokens(skill_key(item.requirement.text)))
    for clause in _CLAUSE_END.split(sanitise(message)):
        clause = clause.strip()
        if not clause or not _NEGATION.search(clause):
            continue
        if [i.number for i in open_items if mentioned(i, clause)] != [item.number]:
            continue
        rest = [
            t
            for t in _tokens(clause)
            if t not in names
            and t != str(item.number)
            and t not in _NEGATIVE_FILLER
            and not _NEGATION.fullmatch(t)
        ]
        if not rest:
            return clause
    return ""


def mentioned(item: GapItem, message: str) -> bool:
    """True if the message names the item by number or by its skill (synonyms allowed) or a
    distinctive word of the requirement."""
    if re.search(rf"(?<!\d){item.number}(?!\d)", message):
        return True
    text = item.requirement.text
    if mentions(message, skill_key(text)) or mentions(message, text):
        return True
    if any(mentions(message, n, in_list=True) for n in item.requirement.listed):
        return True
    words = [
        w
        for w in re.findall(r"[A-Za-z][A-Za-z+#.-]{3,}", text)
        if w.lower() not in ("experience", "with", "using", "production", "years", "knowledge")
    ]
    if any(re.search(rf"\b{re.escape(w)}", message, re.I) for w in words):
        return True
    names = {skill_key(text), *item.requirement.listed, *find_terms(text, in_list=True)}
    return any(misspelt(n, message) for n in names)


def names_skill(item: GapItem, message: str) -> bool:
    """The message names the item itself, not only its number."""
    return mentioned(item, re.sub(r"\d+", " ", message))


TYPO = 0.8  # "kafak" for Kafka, "powr bi" for Power BI; "java" for JavaScript is far below
MIN_TYPO_CHARS = 5


def misspelt(name: str, message: str) -> bool:
    """The message has this name with a letter or two wrong. Only confirms what the model
    already read; code never finds a skill this way by itself."""
    wanted = _tokens(name)
    if len("".join(wanted)) < MIN_TYPO_CHARS:
        return False
    said = _tokens(message)
    groups = (" ".join(said[i : i + len(wanted)]) for i in range(len(said) - len(wanted) + 1))
    return any(
        SequenceMatcher(None, " ".join(wanted), group).ratio() >= TYPO
        and not is_known(group)  # "MySQL" is no typo of MSSQL
        for group in groups
    )


# ---------------------------------------------------------------------------
# Follow-ups

FOLLOWUP = {
    "which": "Which one have you used: {options}?",
    "where": "Where did you use {skill}? Name the company or the project.",
    "level": (
        "How did you use {skill}: just tried it, used it in your work, ran it in production, "
        "or led work on it?"
    ),
}


def said_together(answer: Answer, answers: Sequence[Answer]) -> list[Answer]:
    """Other answers from the same reply that miss the same thing: "both" is asked "where" once."""
    missing = answer.needs()[:1]
    if not answer.text or missing in ([], ["which"]):
        return []
    return [
        a
        for a in answers
        if a.key != answer.key and a.text == answer.text and a.needs()[:1] == missing
    ]


def next_followup(answers: Sequence[Answer]) -> tuple[Answer, str, str] | None:
    """The single next follow-up (answer, field, question), or None. One at a time."""
    for answer in answers:
        missing = answer.needs()
        if missing:
            name = missing[0]
            group = [answer, *said_together(answer, answers)]
            names = [a.about or plain_name(a.requirement_text) for a in group]
            together = f"{', '.join(names[:-1])} and {names[-1]}"
            return (
                answer,
                name,
                FOLLOWUP[name].format(
                    skill=together if len(group) > 1 else answer.about or answer.requirement_text,
                    options=" or ".join(answer.choices)
                    if len(answer.choices) < 3
                    else f"{', '.join(answer.choices[:-1])} or {answer.choices[-1]}",
                ),
            )
    return None


# ---------------------------------------------------------------------------
# Conflicts


def _years(text: str) -> list[int]:
    return [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]


def check_conflicts(
    answer: Answer, stored: Mapping[str, Answer], bank: FactBank, today: date | None = None
) -> str | None:
    """A question to ask instead of saving, or None. Checks an earlier "no", a different
    company for the same claim, and dates outside the role named."""
    today = today or date.today()
    earlier = stored.get(answer.key)
    if earlier is not None and earlier.status == "no" and answer.status == "yes":
        return (
            f"Earlier you told me you don't have {answer.requirement_text or answer.key}. "
            "Has that changed?"
        )
    if (
        earlier is not None
        and earlier.status == "yes"
        and answer.status == "yes"
        and earlier.where
        and answer.where
        and normalise(earlier.where) != normalise(answer.where)
    ):
        return (
            f"Earlier you said you used {answer.requirement_text or answer.key} at "
            f"{earlier.where}; now you said {answer.where}. Which is right?"
        )
    if answer.status == "yes" and answer.where and answer.when:
        role = find_role(answer.where, bank)
        if role is not None:
            start = parse_month(role.start, end=False, today=today)
            end = parse_month(role.end, end=True, today=today)
            outside = [
                y for y in _years(answer.when) if start and end and not start[0] <= y <= end[0]
            ]
            if outside:
                return (
                    f"Your CV shows {role.company or role.title} from {role.start} to {role.end}, "
                    f"but you mentioned {outside[0]}. Which is right?"
                )
    return None


def answer_conflicts_with_cv(answer: Answer, bank: FactBank) -> str | None:
    """Why a stored answer no longer fits a new CV, or None (DECISIONS 14)."""
    if answer.status == "no":
        skill = answer.requirement_text or answer.key
        if any(mentions(f.text, skill, in_list=f.kind == "skill") for f in bank.facts):
            return f"your new CV lists {skill}, but you told me before that you don't have it"
        return None
    work = answer.status == "yes" and answer.kind == "work" and answer.where
    if work and find_role(answer.where, bank) is None:
        return f"your new CV no longer lists {answer.where}"
    return None


# ---------------------------------------------------------------------------
# Corrections


class CorrectionReply(BaseModel):
    is_correction: bool
    role: str = ""  # company or title the user named
    field: Literal["start", "end", "company", "title", ""] = ""
    value: str = ""


@dataclass
class Correction:
    fact_id: str
    field: str
    old: str
    new: str
    printed: bool  # the old value is printed in the CV line
    declined: str = ""  # reason when the change is not allowed

    def describe(self) -> str:
        return f'Change "{self.old}" to "{self.new}"'


_NOW = re.compile(r"\b(?:still|today|now|present|current|currently|ongoing|to\s+date)\b", re.I)
_MONTH_YEAR = re.compile(
    r"\b([a-z]{3,9})\.?,?\s+(?:of\s+)?((?:19|20)\d{2})\b|"
    r"\b(\d{1,2})\s?[/.-]\s?((?:19|20)?\d{2})\b|\b((?:19|20)\d{2})\s?[/.-]\s?(\d{1,2})\b",
    re.I,
)


def _dates_in(text: str) -> tuple[set[tuple[int, int]], set[int], set[int]]:
    """(year, month) pairs, years and months written in a text."""
    pairs = set()
    for m in _MONTH_YEAR.finditer(text):
        year = m[2] or m[4] or m[5]
        month = MONTHS.get(m[1].lower(), 0) if m[1] else int(m[3] or m[6])
        if 1 <= month <= 12:
            pairs.add((int(year) if len(year) == 4 else 2000 + int(year), month))
    years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", text)} | {y for y, _ in pairs}
    years |= {2000 + int(y) for y in re.findall(r"['\u2019](\d{2})\b", text)}
    months = {MONTHS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in MONTHS}
    return pairs, years, months | {m for _, m in pairs}


def date_said(value: str, message: str) -> bool:
    """The value is a date and nothing more, and the message gives the same date, however it is
    written ("June 2021" for "06/2021")."""
    text = normalise(value)
    if text in PRESENT:
        return bool(_NOW.search(message))
    if re.sub(r"[^\w]|\d|_", "", " ".join(w for w in tokens(text) if w not in MONTHS)):
        return False
    pairs, years, months = _dates_in(value)
    if len(years) != 1 or len(months) > 1:
        return False
    said_pairs, said_years, said_months = _dates_in(message)
    if not years <= said_years:
        return False
    if not months:
        return not re.search(r"\d", re.sub(r"\d{4}|'\d{2}", "", value))
    pair = (*years, *months)
    # "in June, I think 2021": apart, but there is only one year it can belong to.
    return pair in said_pairs or (len(said_years) == 1 and months <= said_months)


def _role_said(role: Fact, message: str, bank: FactBank) -> bool:
    """The message names this job, and no other job better; or it is the only job."""
    said = set(tokens(message))

    def named(r: Fact) -> float:
        best = 0.0
        for name in (r.company or "", r.title or ""):
            words = set(tokens(name)) - _ANY_COMPANY
            hits = sum(w in said or misspelt(w, message) for w in words)
            best = max(best, hits / len(words) if words else 0.0)
        return best

    mine = named(role)
    others = [named(r) for r in bank.roles() if r.id != role.id]
    return not others or (mine > 0 and mine >= max(others))


def correction_said(reply: CorrectionReply, role: Fact, message: str, bank: FactBank) -> bool:
    """The new value and the job are in the user's message, not only in the model's reply: the
    value is saved over a fact of the CV."""
    message, value = sanitise(message), " ".join(reply.value.split())
    if reply.field == "company":
        good = len(value.split()) <= MAX_COMPANY_WORDS and not unstated(value, message)
    else:
        good = date_said(value, message)
    return good and _role_said(role, message, bank)


MAX_COMPANY_WORDS = 8


async def apply_correction(
    message: str, bank: FactBank, llm: LLMClient
) -> tuple[FactBank, Correction | None]:
    """Read a correction ("I left Company B in 2024") and update the fact bank. Job titles
    are never changed (R52): the correction comes back declined and the bank is unchanged."""
    messages = build_messages("parse_correction", {"user_message": sanitise(message)})
    reply = await llm.chat(
        "parse_correction", messages, CorrectionReply, 0.0, max_output_tokens=200
    )
    assert isinstance(reply, CorrectionReply)
    if not reply.is_correction or not reply.field or not reply.value.strip():
        return bank, None
    role = find_role(reply.role, bank)
    if role is None:
        return bank, None
    old = getattr(role, reply.field) or ""
    correction = Correction(
        fact_id=role.id,
        field=reply.field,
        old=old,
        new=reply.value.strip(),
        printed=bool(old) and old in role.text,
    )
    if reply.field == "title":
        correction.declined = "Job titles stay exactly as they are in your CV."
        return bank, correction
    if not correction_said(reply, role, message, bank):
        log.info("correction not in the message fact=%s field=%s", role.id, reply.field)
        return bank, None
    facts = [
        f.model_copy(update={reply.field: correction.new}) if f.id == role.id else f
        for f in bank.facts
    ]
    log.info("correction applied fact=%s field=%s", role.id, reply.field)
    return FactBank(
        facts=facts, uncertain=[u for u in bank.uncertain if u.fact_id != role.id]
    ), correction


# ---------------------------------------------------------------------------
# Answers and score (R34)


def required_level(requirement: Requirement) -> str:
    """The depth a requirement asks for: led, production, or used."""
    text = normalise(requirement.text)
    if re.search(r"\blead(s|ing|ership)?\b|\bled\b|\bmanag", text):
        return "led"
    if re.search(r"\bproduction\b|\bat scale\b", text):
        return "production"
    return "used"


def status_from_answer(
    requirement: Requirement, answer: Answer, shown: Sequence[str] = ()
) -> str | None:
    """matched when the answer's level meets the requirement's depth, partial when weaker,
    missing for "no", None when the answer gives no level yet."""
    if answer.status == "no":
        return "missing"
    if answer.status != "yes" or answer.level is None:
        return None
    needed = LEVEL_ORDER[required_level(requirement)]
    if LEVEL_ORDER[answer.level] < needed or not _years_met(requirement, answer):
        return "partial"
    if answer.named and requirement.listed:  # the same rule as for the CV: half of the names
        have = {*shown, *answer.named}
        return "matched" if len(have) * 2 >= len(requirement.listed) else "partial"
    return "matched"


_YEARS_OF = re.compile(r"\b(\d{1,2})\s*\+?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)\b(?!\s+ago\b)", re.I)


def _years_met(requirement: Requirement, answer: Answer) -> bool:
    """ "5+ years with X" needs more than a yes: the user has to say how long."""
    asked = _YEARS_OF.search(requirement.text)
    if not asked:
        return True
    said = [int(n) for n in _YEARS_OF.findall(f"{answer.text} {answer.when} {answer.scale}")]
    return max(said, default=0) >= int(asked.group(1))


def apply_answers(
    requirements: Sequence[Requirement],
    matches: Sequence[Match],
    answers: Sequence[Answer],
    removed_keys: Sequence[str] = (),
) -> list[Match]:
    """Matches updated by answers. An answer whose addition was removed at approval
    (`removed_keys`) does not count: the item keeps its earlier status."""
    by_key: dict[str, Answer] = {a.key: a for a in answers if a.key not in removed_keys}
    out = []
    for requirement, match in zip(requirements, matches, strict=True):
        key = requirement.key or requirement_key(requirement)
        answer = by_key.get(key) or by_key.get(skill_key(requirement.text))
        status = status_from_answer(requirement, answer, match.shown) if answer else None
        kept = status == "missing" and bool(match.shown)  # a no is about the names not shown
        if status is None or match.status == "matched" or status == match.status or kept:
            out.append(match)  # an answer never lowers what the CV already shows
            continue
        out.append(match.model_copy(update={"status": status, "method": "answer", "note": ""}))
    return out
