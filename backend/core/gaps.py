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
from typing import Literal

from pydantic import BaseModel

from core.jd import sanitise
from core.keys import requirement_key, skill_key
from core.llm import LLMClient, build_messages
from core.placement import find_role
from core.schemas import Answer, FactBank, Match, Requirement, ResultItem, ResultsView
from core.synonyms import mentions, normalise
from core.years import parse_month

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
# Parsing answers


class ParsedAnswer(BaseModel):
    item: int
    status: Literal["yes", "no", "skip"]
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


@dataclass
class ParsedBatch:
    answers: list[Answer] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    unmapped: list[str] = field(default_factory=list)
    count_ids: list[str] = field(default_factory=list)
    count_all: bool = False

    def clarification(self) -> str:
        if not self.unmapped:
            return ""
        quoted = "; ".join(f'"{u}"' for u in self.unmapped)
        return f"I wasn't sure which item this is about: {quoted}. Which number does it answer?"


def _render_items(items: Sequence[GapItem], others: Sequence[ResultItem]) -> str:
    lines = [f"{i.number}: {i.requirement.text}" for i in items]
    lines += [f"{o.number}: {o.text} (count in score?)" for o in others]
    return "\n".join(lines)


async def parse_answers(
    message: str,
    open_items: Sequence[GapItem],
    llm: LLMClient,
    other_items: Sequence[ResultItem] = (),
    exempt: Collection[int] = (),
) -> ParsedBatch:
    """Map one message to item numbers. Text that maps to no open item is returned as
    `unmapped` and nothing is stored for it (S3-T02). Items in `exempt` (a pending follow-up)
    may be answered without being named."""
    messages = build_messages(
        "parse_answers",
        {"items": _render_items(open_items, other_items), "user_message": sanitise(message)},
    )
    reply = await llm.chat(
        "parse_answers", messages, ParseReply, 0.1, max_output_tokens=PARSE_OUTPUT_TOKENS
    )
    assert isinstance(reply, ParseReply)
    by_number = {i.number: i for i in open_items}
    single = len(open_items) == 1  # a follow-up answers the one pending item
    others = {o.number: o for o in other_items}
    batch = ParsedBatch(
        unmapped=[u for u in reply.unmapped if u.strip()], count_all=reply.count_all
    )
    seen: set[int] = set()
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
        requirement = item.requirement
        level = level_for(parsed.level, parsed.text, message)
        batch.answers.append(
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
            )
        )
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
    batch.count_ids = [others[n].requirement_id for n in reply.count if n in others]
    return batch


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
    words = [
        w
        for w in re.findall(r"[A-Za-z][A-Za-z+#.-]{3,}", text)
        if w.lower() not in ("experience", "with", "using", "production", "years", "knowledge")
    ]
    return any(re.search(rf"\b{re.escape(w)}", message, re.I) for w in words)


# ---------------------------------------------------------------------------
# Follow-ups

FOLLOWUP = {
    "where": "Where did you use {skill}? Name the company or the project.",
    "level": (
        "How did you use {skill}: just tried it, used it in your work, ran it in production, "
        "or led work on it?"
    ),
}


def next_followup(answers: Sequence[Answer]) -> tuple[Answer, str, str] | None:
    """The single next follow-up (answer, field, question), or None. One at a time."""
    for answer in answers:
        missing = answer.needs()
        if missing:
            name = missing[0]
            return answer, name, FOLLOWUP[name].format(skill=answer.requirement_text)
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


def status_from_answer(requirement: Requirement, answer: Answer) -> str | None:
    """matched when the answer's level meets the requirement's depth, partial when weaker,
    missing for "no", None when the answer gives no level yet."""
    if answer.status == "no":
        return "missing"
    if answer.status != "yes" or answer.level is None:
        return None
    needed = LEVEL_ORDER[required_level(requirement)]
    return "matched" if LEVEL_ORDER[answer.level] >= needed else "partial"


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
        status = status_from_answer(requirement, answer) if answer else None
        if status is None or match.status == "matched" or status == match.status:
            out.append(match)  # an answer never lowers what the CV already shows
            continue
        out.append(match.model_copy(update={"status": status, "method": "answer", "note": ""}))
    return out
