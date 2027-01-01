"""The few specific questions asked after the results, and replies to them by number.

Code picks what to ask from the open items (rule 9): the must-haves the CV doesn't show, how
many people were led, and which of the named tools were used. A reply such as "1 no, 2 yes, at
Company B" is split back to the items each question was about, so a number in it means the
question, not a line of the score card.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from core.gaps import (
    _ITEM_NUMBER,
    _NOT_THIS,
    GapItem,
    ParsedBatch,
    bare_reply,
    level_from_words,
    mentioned,
    names_said,
    no_answers,
    none_of_them,
    plain_name,
    with_names,
    without_names,
)
from core.keys import requirement_key
from core.match import alternatives
from core.schemas import Answer, FactBank, GapQuestion, ResultItem, ResultsView
from core.score import OTHER_CATEGORIES
from core.skill_signs import areas_asked
from core.synonyms import find_terms, is_known, mentions, normalise

MAX_QUESTIONS = 4
OWN_TOOLS = 2  # missing must-have tools that get their own question; the rest share one
MAX_NAMES = 12  # names in the shared question
MAX_REPLY_WORDS = 40  # longer unnumbered messages are read by the model
MAX_CONFIRM = 2  # more partial items than this are not asked about one by one
_YEARS = re.compile(
    r"^\d[\d+\s-]*(?:years?|yrs?)\b(?:\s+of)?(?:\s+\w+)?\s+experience\s+(?:with|in|of|using)\s+",
    re.I,
)


def listing(names: Sequence[str], word: str) -> str:
    return f"{', '.join(names[:-1])} {word} {names[-1]}" if len(names) > 1 else "".join(names)


def same_ask(a: ResultItem, b: ResultItem) -> bool:
    """Two items that list the same examples ask for one thing: "tools such as X and Y" and
    "5+ years with tools such as X and Y"."""
    x, y = ({n.lower() for n in i.listed} for i in (a, b))
    return bool(x and y) and len(x & y) * 2 >= max(len(x), len(y))


def _leads(item: ResultItem) -> bool:
    return any(a.name == "leadership" for a in areas_asked(item.text))


def _is_tool(item: ResultItem) -> bool:
    """A named tool or an either-or of named tools, not a broad ask that mentions one."""
    parts = alternatives(plain_name(item.text))
    return bool(parts) and all(is_known(p) or bool(find_terms(p, in_list=True)) for p in parts)


def build_questions(
    view: ResultsView, skip: Collection[int] = (), only: Collection[int] | None = None
) -> list[GapQuestion]:
    """At most four questions, the ones that matter most first. `skip`: items not to ask about
    (already asked, or a no from an earlier job). `only`: the items still open."""
    items = [
        i
        for i in view.items
        if i.group in ("missing", "partial")
        and i.number not in skip
        and (only is None or i.number in only)
        and i.category not in OTHER_CATEGORIES
    ]
    items.sort(key=lambda i: (i.group != "missing", i.type != "must", i.number))
    own: list[GapQuestion] = []
    lead: list[ResultItem] = []
    pool: list[ResultItem] = []
    open_ones: list[tuple[ResultItem, GapQuestion]] = []
    confirm: list[ResultItem] = []
    done: set[int] = set()
    for item in items:
        if item.number in done:
            continue
        twins = [i for i in items if i is item or (same_ask(i, item) and i.group == item.group)]
        numbers = [i.number for i in twins]
        name = plain_name(item.text)
        named = bool(item.listed) or _is_tool(item)
        if _leads(item):
            lead.append(item)
        elif named and item.group == "missing" and item.type == "must" and len(own) < OWN_TOOLS:
            done.update(numbers)
            if item.listed:
                asked = f"{', '.join(item.listed[:3])} or anything similar on a real project"
            else:
                asked = f"{name} at work or in a project"
            own.append(GapQuestion(text=f"Have you used {asked}?", items=numbers, kind="tool"))
        elif item.absent or (named and item.group == "missing"):
            done.update(numbers)
            pool += twins
        elif item.group == "partial":
            confirm.append(item)
        elif item.duty:
            work = item.text[:1].lower() + item.text[1:].rstrip(" .")
            text = f"Part of the job is to {work}. Have you done that, and where?"
            open_ones.append((item, GapQuestion(text=text, items=[item.number], kind="open")))
        elif years := _YEARS.match(item.text):
            topic = plain_name(item.text[years.end() :])
            text = f"How long have you worked with {topic}, and where?"
            open_ones.append((item, GapQuestion(text=text, items=[item.number], kind="open")))
        else:
            text = _open_question(item.text, name)
            open_ones.append((item, GapQuestion(text=text, items=[item.number], kind="open")))
    out = list(own)
    out += [q for i, q in open_ones if i.type == "must"]
    if lead:
        line, where = lead[0].led_line, lead[0].led_where
        text = (
            f'Your CV says "{line}". How many people did you lead there, and did you plan or '
            "review their work?"
            if line
            else "How many people have you led, where, and did you plan or review their work?"
        )
        numbers = [i.number for i in lead]
        out.append(GapQuestion(text=text, items=numbers, kind="lead", where=where))
    if pool:
        out.append(_shared(pool))
    out += [q for i, q in open_ones if i.type != "must"]
    if len(confirm) <= MAX_CONFIRM:
        for item in confirm:
            line = item.evidence.rstrip(" .")
            shown = f'has "{line}"' if line else "has something close"
            text = (
                f"Your CV {shown}. Does that cover {plain_name(item.text)}, or is there more you "
                "can tell me?"
            )
            out.append(GapQuestion(text=text, items=[item.number], kind="open"))
    return out[:MAX_QUESTIONS]


_TO_DO = re.compile(r"^(?:[\w-]+\s+){0,3}ability\s+to\s+(.+)$", re.I | re.S)
_RECORD = re.compile(r"^(?:[\w-]+\s+){0,2}track\s+record\s+(?:of|in)\s+(.+)$", re.I | re.S)


_CERTIFICATE = re.compile(r"\b(?:certificate|certification|diploma|licen[cs]e)$", re.I)
_KNOW_HOW = re.compile(r"\bexperience$", re.I)
_DOING = re.compile(
    r"^(?:building|coaching|creating|delivering|designing|developing|leading|maintaining|making"
    r"|managing|organi[sz]ing|planning|preparing|presenting|running|selling|setting|supporting"
    r"|teaching|training|working|writing)\s+\w",
    re.I,
)


def _open_question(asked: str, name: str) -> str:
    """The question in words that fit how the post says it: "ability to debug X" is something
    you had to do, "track record of launching Y" is something you have done."""
    asked = " ".join(asked.split()).rstrip(" .")
    if found := _TO_DO.match(asked):
        return f"Have you had to {found.group(1)} in a job or a project?"
    if found := _RECORD.match(asked):
        what = found.group(1)
        link = "" if what.split()[0].lower().endswith("ing") else "with "
        return f"Do you have experience {link}{what}?"
    if _CERTIFICATE.search(name):
        return f"Do you have {'an' if name[:1].lower() in 'aeiou' else 'a'} {name}?"
    if _KNOW_HOW.search(name):
        return f"Do you have any {name[:1].lower() + name[1:]}?"
    if _DOING.match(name):
        return f"Have you done this before: {name[:1].lower() + name[1:]}?"
    return f"Have you done any work with {name}?"


def _outer(item: ResultItem) -> list[str]:
    """The absent names without the parts of another one: "ELK Stack (Elasticsearch, Logstash,
    Kibana) or Splunk" is asked as ELK Stack and Splunk."""
    inner: set[str] = set()
    for name in item.absent:
        if found := re.search(rf"{re.escape(name)}\s*\(([^()]*)\)", item.text):
            inner |= {n for n in item.absent if n != name and n in found.group(1)}
    return [n for n in item.absent if n not in inner]


def _shared(pool: Sequence[ResultItem]) -> GapQuestion:
    """Must-haves first, then lists of names, then single ones, up to MAX_NAMES names."""
    names: list[str] = []
    items: list[int] = []
    for item in sorted(pool, key=lambda i: (i.type != "must", not i.absent, i.number)):
        new = [n for n in (_outer(item) or [plain_name(item.text)]) if n not in names]
        if len(names) + len(new) > MAX_NAMES and names:
            continue
        names += new
        items.append(item.number)
    if len(names) == 1:
        text = f"Have you worked with {names[0]}, and where?"
    else:
        text = f"Which of these have you worked with, and where: {listing(names, 'or')}?"
    return GapQuestion(text=text, items=items, kind="list", names=names)


# ---------------------------------------------------------------------------
# Replies by number

# Where a part may start; `_ITEM_NUMBER` then looks for the number. A run of line breaks is
# read once, with or without a number after it.
_START = re.compile(r"(?:^|[\n.;,!])\s*+")
_OTHER_REQUEST = re.compile(
    r"\b(?:go ahead|cover letter|e-?mail|count|forget|delete|score|change|remove)\b|\?", re.I
)


def split_reply(
    message: str, questions: Sequence[GapQuestion], open_items: Sequence[GapItem]
) -> list[tuple[GapQuestion, str]]:
    """The parts of a reply that answer the numbered questions: "1 no, 2 yes, at Company B", or
    one line for each question in order. Empty when it isn't such a reply."""
    if not questions:
        return []
    starts: list[tuple[int, int, int]] = []  # question number, where the part starts, its text
    for match in _START.finditer(message):
        number = _ITEM_NUMBER.match(message, match.end())
        if number is None:
            continue
        if starts and not message[starts[-1][2] : match.end()].strip(" .:)-"):
            continue  # "3. 4 at Company B": the 4 is the answer
        value = int(number.group(1))
        if value > (starts[-1][0] if starts else 0):
            starts.append((value, match.start(), number.end()))
    if starts and starts[-1][0] > len(questions):
        return []  # numbers of the list on the card, not of the questions
    if starts and not message[: starts[0][1]].strip(" \n.,;:!"):
        ends = [s[1] for s in starts[1:]] + [len(message)]
        found = [
            (questions[n - 1], message[begin:end].strip(" \n.,;:)-"))
            for (n, _, begin), end in zip(starts, ends, strict=True)
        ]
        return [(q, part) for q, part in found if part]
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if len(lines) < 2 or len(lines) != len(questions):
        return []
    for question, line in zip(questions, lines, strict=True):
        named = {i.number for i in open_items if mentioned(i, line)}
        if named and not named & set(question.items):
            return []  # the line is about something else: not in the order of the questions
    if not any(bare_reply(line) for line in lines):
        return []
    return list(zip(questions, lines, strict=True))


def answers_questions(message: str, questions: Sequence[GapQuestion]) -> bool:
    """The whole message is a numbered or line-by-line reply, with no other request in it."""
    return bool(split_reply(message, questions, [])) and not _OTHER_REQUEST.search(message)


def is_no(part: str) -> bool:
    return bare_reply(part) == "no" or none_of_them(part)


_PEOPLE = (
    r"(?:\w+\s+){0,2}(?:people|persons?|developers?|devs?|engineers?|juniors?|seniors?|interns?"
    r"|testers?|designers?|analysts?|colleagues|members|reports|staff|employees|students|nurses"
    r"|teachers)\b"
)
# The number alone or followed by who or where: "3", "3 at Company B", "3 junior developers".
# Not "2 years at Company B", "3-4" or "10%".
_COUNT = re.compile(
    r"^\W*(?:(?:yes|about|around|only|just)\W+)*(\d{1,3})(?=\s*$|\s*[.,;:!()](?!\d)"
    rf"|\s+(?:at|in|on|there|for|and(?!\s*\d))\b|\s+{_PEOPLE})",
    re.I,
)
_LED_SOME = re.compile(rf"\d\+?\s+{_PEOPLE}", re.I)


def people_led(part: str) -> int | None:
    """ "3 at Company B" in reply to "how many people have you led" -> 3. A zero is a no. None
    when the number counts something else, such as years."""
    match = _COUNT.match(part)
    return int(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# Replies that point back at the question ("I know both", "they are too basic to list")

_CLAIM_VERB = (
    r"(?:used?|using|worked\s+(?:with|on|in)|work\s+(?:with|on|in)|done|built\s+with|wrote"
    r"|written|write)"
)
_ALL_NAMES = r"(?:both|all|them|these|those|this|that|it|each|everything)"
_I_USED = re.compile(
    rf"\bi(?:['’]ve|\s+have|\s+do|\s+am)?(?:\s+(?:also|already|always|often|regularly))*\s+"
    rf"{_CLAIM_VERB}\s+(?:with\s+)?{_ALL_NAMES}\b",
    re.I,
)
# "I know both", not "I know this is common" or "I know these are needed".
_I_KNOW = re.compile(
    r"\bi(?:\s+do)?(?:\s+(?:also|already))?\s+know\s+(?:both|all|them|these|those|it)"
    r"(?:\s+of\s+(?:them|these|those))?(?=\W*$|\s*[,.;!]|\s+(?:well|very|and|but|from|too|already)\b)",
    re.I,
)
_ALL_FIRST = re.compile(
    r"^\W*(?:yes\W+)?(?:to\s+)?(?:both|all)(?:\s+(?:of\s+)?(?:them|these|those))?"
    r"(?=\W*$|\s*,|\s+(?:at|in|on|for|from)\b)",
    re.I,
)
# "2. used them all the time": the "I" is often left out after a question number.
_USED_FIRST = re.compile(
    rf"^\W*(?:yes\W+)?{_CLAIM_VERB}\s+(?:with\s+)?(?:both|all|them|these|those)\b", re.I
)
_STARTS_YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|sure|of\s+course)\b", re.I)
_STARTS_NO = re.compile(r"^\W*(?:no|nope|nah|none)\b", re.I)
_UNSURE = re.compile(
    r"\?|\b(?:if|would|could|might|will|want|plan|learn\w*|someone|team\s*mates?)\b", re.I
)
_LEFT_OUT = re.compile(
    r"\b(?:common|basics?|obvious(?:ly)?|standard|fundamentals?|necessary|essential|trivial"
    r"|every\s?(?:one|body)|goes\s+without\s+saying|for\s+granted|assumed?)\b"
    r"|(?:\b(?:not|never)|n['’]?t)\s+(?:\w+\s+){0,4}?(?:cv|resume|include[d]?|mention(?:ed)?"
    r"|list(?:ed)?|add(?:ed)?|write|put)\b"
    r"|\b(?:left|leave|forgot|skipped)\s+(?:\w+\s+){0,3}?(?:out|off|to\s+(?:add|include|mention|list"
    r"|write|put))\b",
    re.I,
)
_SAYS_USE = re.compile(
    r"\b(?:used?|using|know\w*|work(?:ed|ing)?\s+(?:with|on|at|in)|built|wrote|experience\w*"
    r"|understand\w*|learn\w*|tried|years?)\b",
    re.I,
)
# Not the "that" of "add that I ran the shop".
_POINTS_BACK = re.compile(
    r"\b(?:this|these|those|they|them|it|both|that(?=\W*$|['’]s\b|\s+(?:is|was)\b))\b", re.I
)


def _names(question: GapQuestion, items: Sequence[GapItem]) -> list[str]:
    return question.names or [plain_name(i.requirement.text) for i in items]


def claims_all(question: GapQuestion, part: str) -> bool:
    """The reply says yes to every name of the question without repeating them: "I know both",
    "all of them at Company A", or a yes to "have you used them". Never when it holds a no, or
    names some of them itself."""
    if question.kind not in ("list", "confirm"):
        return False
    part = _LEFT_OUT.sub(" ", part)  # "I used both but didn't list them" is a yes
    if _NOT_THIS.search(part) or _UNSURE.search(without_names(part)):
        return False
    if any(mentions(part, n, in_list=True) for n in question.names):
        return False
    yes = question.kind == "confirm" or len(question.names) == 1
    if yes and _STARTS_YES.match(part):
        return True
    return any(p.search(part) for p in (_I_USED, _I_KNOW, _ALL_FIRST, _USED_FIRST))


def says_left_out(part: str) -> bool:
    """ "They are too common to list", "I forgot to add it": why it isn't in the CV. It suggests
    a yes but doesn't say one, so the user is asked and nothing is recorded (hard rule 1)."""
    return bool(_LEFT_OUT.search(part)) and not _SAYS_USE.search(part)


def ask_again(question: GapQuestion, left_out: bool) -> GapQuestion:
    """The same question once more, after a reply that doesn't say yes or no."""
    if question.kind not in ("list", "confirm"):
        lead = (
            "That makes sense, but this job asks for it, so I need a clear yes before I add it."
            if left_out
            else "I couldn't tell if that's a yes."
        )
        return question.model_copy(update={"text": f"{lead} {question.text}", "answered": False})
    many = len(question.names) > 1
    names = listing(question.names, "and")
    them, they = ("them", "they're") if many else ("it", "it's")
    if left_out:
        lead = (
            f"That makes sense, many people leave out what seems obvious. This job post names "
            f"{them}, though, so it helps if your CV does too."
        )
    else:
        lead = f"I couldn't tell if {they} something you've used."
    ask = f"Have you used {names} yourself? If so, tell me where, such as a job or a project."
    if len(question.names) > 2:
        ask += " If it's only some of them, tell me which."
    return question.model_copy(
        update={"text": f"{lead} {ask}", "kind": "confirm", "answered": False}
    )


def ask_about(
    numbers: Collection[int], questions: Sequence[GapQuestion], items: Sequence[GapItem]
) -> GapQuestion:
    """The question asked again after a reply that was about these items but said neither yes
    nor no (hard rule 1). Only what is still unclear is asked: the names of a shared question,
    or the items by name when they were not part of one."""
    about = [q for q in questions if set(q.items) & set(numbers)]
    if len(about) == 1 and set(about[0].items) <= set(numbers):
        return ask_again(about[0], left_out=False)
    unclear = [i for i in items if i.number in numbers]
    names = [plain_name(i.requirement.text) for i in unclear]
    question = GapQuestion(text="", items=[i.number for i in unclear], kind="confirm", names=names)
    return ask_again(question, left_out=False)


def reply_to_open(
    message: str, questions: Sequence[GapQuestion], focus: GapQuestion | None
) -> GapQuestion | None:
    """The question an unnumbered reply is about: the one just asked again, or the only one still
    open when the reply points back at it. None when that isn't clear."""
    if _OTHER_REQUEST.search(message) or len(message.split()) > MAX_REPLY_WORDS:
        return None
    if focus is not None:
        named = any(mentions(message, n, in_list=True) for n in focus.names)
        starts = _STARTS_YES.match(message) or _STARTS_NO.match(message)
        if starts or named or claims_all(focus, message) or says_left_out(message):
            return focus
        return None
    waiting = [q for q in questions if not q.answered]
    if len(waiting) != 1 or waiting[0].kind == "lead":
        return None
    only = waiting[0]
    return only if claims_all(only, message) or says_left_out(message) else None


def points_back(unmapped: Sequence[str]) -> bool:
    """What the model could not place is about "this" or "them", not a skill by name."""
    return bool(unmapped) and all(_POINTS_BACK.search(u) and not find_terms(u) for u in unmapped)


def _claim(question: GapQuestion, item: GapItem, base: Answer) -> Answer:
    """The same answer for one item of the question, with the names the question asked about."""
    requirement = item.requirement
    answer = base.model_copy(
        update={
            "key": requirement.key or requirement_key(requirement),
            "requirement_text": requirement.text,
            "item_number": item.number,
            "named": [],
            "about": "",
            "choices": [],
        }
    )
    named = [n for n in requirement.listed if n in question.names]
    if named:
        return answer.model_copy(update={"named": named, "about": ", ".join(named)})
    return with_names(answer, requirement)


@dataclass
class Read:
    """What code understood of a reply to the questions, and what the model still has to read."""

    batch: ParsedBatch = field(default_factory=ParsedBatch)
    rest: str = ""  # for the model, with item numbers in place of question numbers
    refused: list[str] = field(default_factory=list)  # names said no to that the CV partly covers
    unclear: str = ""  # a plain yes to "which of these"
    focus: GapQuestion | None = None  # the question asked again


def companies_in(text: str, bank: FactBank) -> list[str]:
    """Companies of the CV that the text names."""
    said = normalise(text)
    found = [
        r.company
        for r in bank.roles()
        if r.company and re.search(rf"(?<!\w){re.escape(normalise(r.company))}(?!\w)", said)
    ]
    return list(dict.fromkeys(found))


def read_reply(
    parts: Sequence[tuple[GapQuestion, str]],
    open_items: Sequence[GapItem],
    view: ResultsView,
    bank: FactBank,
) -> Read:
    """A no, a plain yes and a list of names with one company are read in code. Anything that
    says what was done goes to the model, under the number of the item it is about."""
    by_number = {i.number: i for i in open_items}
    absent = {i.number: i.absent for i in view.items}
    out = Read()
    rest: list[str] = []
    for question, part in parts:
        items = [by_number[n] for n in question.items if n in by_number]
        if not items:
            continue
        if question.kind != "lead" and says_left_out(part) and not claims_all(question, part):
            if out.focus is None:
                out.focus = ask_again(question, left_out=True)
                out.unclear = out.focus.text
            continue
        led = people_led(part) if question.kind == "lead" else None
        if is_no(part) or led == 0:
            # What the CV partly shows stays: the no is about the part it doesn't show.
            out.batch.answers += no_answers([i for i in items if i.status == "missing"], part)
            for item in items:
                if item.status == "partial":
                    out.refused += absent.get(item.number) or [plain_name(item.requirement.text)]
            continue
        if question.kind in ("list", "confirm"):
            if claims_all(question, part):
                where = companies_in(part, bank)
                if _plain_claim(part, where):
                    base = _yes(items[0], part, "used", where[0] if where else "")
                    out.batch.answers += [_claim(question, i, base) for i in items]
                else:  # what was done, or where: read once, then used for each name
                    rest.append(f"{items[0].number}: {part}")
                continue
            answers = _names_only(items, part, bank)
            if answers is not None:
                out.batch.answers += answers
            elif bare_reply(part) == "yes":
                out.unclear = f"Which ones, and where: {listing(question.names, 'or')}?"
                out.focus = question.model_copy(update={"text": out.unclear})
            else:
                rest.append(part)
            continue
        if bare_reply(part) == "yes" and question.kind == "tool":
            out.batch.answers.append(_yes(items[0], part, "used", ""))
            continue
        places = companies_in(part, bank) or ([question.where] if question.where else [])
        if led is not None and len(places) == 1 and len(part.split()) <= 8:
            answer = _yes(items[0], part, "led", places[0])
            out.batch.answers.append(answer.model_copy(update={"what": f"{led} people"}))
            continue
        rest.append(f"{items[0].number}: {part}")
    out.rest = "\n".join(rest)
    return out


def _yes(item: GapItem, text: str, level: str, where: str) -> Answer:
    requirement = item.requirement
    answer = Answer(
        key=requirement.key or requirement_key(requirement),
        requirement_text=requirement.text,
        item_number=item.number,
        level=level,  # type: ignore[arg-type]
        where=where,
        text=text,
    )
    return with_names(answer, requirement)


_FILLER = re.compile(
    r"\b(?:i|i've|have|used|use|worked|with|at|in|on|and|or|both|all|yes|yeah|only|just|too|also|"
    r"the|my|job|work|them|there|no|not|never|but|haven't|didn't)\b",
    re.I,
)


def _plain_claim(part: str, where: Sequence[str]) -> bool:
    """ "Yes, both at Company A": nothing in it but the yes and at most one company."""
    left = normalise(part)
    for name in where:
        left = left.replace(normalise(name), " ")
    left = re.sub(r"\b(?:of|these|those|this|that|it|know|sure|course)\b", " ", left)
    return len(where) < 2 and not re.search(r"\w", _FILLER.sub(" ", left))


def _said(item: GapItem, part: str) -> list[str]:
    names = item.requirement.listed or [plain_name(item.requirement.text)]
    return names_said(names, part)


def _names_only(items: Sequence[GapItem], part: str, bank: FactBank) -> list[Answer] | None:
    """Answers for "SOAP and XML at Company A": names from the question and at most one company,
    nothing else. None when the reply says more than that."""
    said = {i.number: _said(i, part) for i in items}
    where = companies_in(part, bank)
    if not any(said.values()) or len(where) > 1:
        return None
    left = normalise(part)
    options = (n for i in items for n in i.requirement.listed or [plain_name(i.requirement.text)])
    for word in [*where, *options]:
        left = left.replace(normalise(word), " ")
    if re.search(r"\w", _FILLER.sub(" ", left)):
        return None
    place = where[0] if where else ""
    return [_yes(i, part, "used", place) for i in items if said[i.number]]


def complete(
    batch: ParsedBatch,
    parts: Sequence[tuple[GapQuestion, str]],
    open_items: Sequence[GapItem],
    questions: Sequence[GapQuestion],
) -> list[Answer]:
    """After the model read the rest: a reply to "have you used" is at least a use, a name the
    model left out is added, and an answer about one tool counts for every item that asks for
    the same tool. Returns the added copies, which are not reported twice."""
    by_number = {i.number: i for i in open_items}
    for question, part in parts:
        for n, answer in enumerate(batch.answers):
            if answer.item_number not in question.items or answer.status != "yes":
                continue
            text = re.sub(r"^\s*\d+:\s*", "", answer.text)
            level = answer.level
            counts = question.kind == "lead" and (people_led(part) or _LED_SOME.search(part))
            if counts and level in (None, "used"):
                level = "led"
            batch.answers[n] = answer.model_copy(update={"text": text, "level": level or "used"})
        if question.kind not in ("list", "confirm") or is_no(part):
            continue
        items = [by_number[i] for i in question.items if i in by_number]
        if says_left_out(part) and not claims_all(question, part):
            continue
        if items and claims_all(question, part):
            numbers = {i.number for i in items}
            mine = [a for a in batch.answers if a.item_number in numbers and a.status == "yes"]
            level = level_from_words(part, part) or "used"
            base = mine[0] if mine else _yes(items[0], part, level, "")
            batch.answers = [a for a in batch.answers if a.item_number not in numbers]
            batch.answers += [_claim(question, i, base) for i in items]
            batch.unmapped = [u for u in batch.unmapped if not points_back([u])]
            continue
        said = {i.number: _said(i, part) for i in items}
        batch.answers = [
            a
            for a in batch.answers
            if a.item_number not in said or a.status != "yes" or said[a.item_number]
        ]
        given = {a.item_number for a in batch.answers}
        model = next((a for a in batch.answers if a.item_number in said and a.where), None)
        for item in items:
            if said[item.number] and item.number not in given:
                level = level_from_words(part, part) or "used"
                where = model.where if model else ""
                batch.answers.append(_yes(item, part, level, where))
    copies: list[Answer] = []
    given = {a.item_number for a in batch.answers}
    for question in questions:
        if question.kind != "tool":
            continue
        answer = next((a for a in batch.answers if a.item_number in question.items), None)
        for number in question.items:
            if answer is None or number in given or number not in by_number:
                continue
            requirement = by_number[number].requirement
            copies.append(
                answer.model_copy(
                    update={
                        "key": requirement.key or requirement_key(requirement),
                        "requirement_text": requirement.text,
                        "item_number": number,
                    }
                )
            )
    return copies


_PLACE_FIRST = re.compile(r"^\W*(?:(?:it\s+was|mostly|mainly)\s+)?(?:at|in|on|for|with)\s+", re.I)
_FOR_WHAT = re.compile(r"(?:^|[\s,])(?:for|to|on|where\s+i)\s+(.+)$", re.I | re.S)
MAX_PLACE_WORDS = 8


_BOTH = re.compile(
    r"^\W*(?:(?:yes|at|in)\W+)*(both|all)(?:\s+(?:of\s+(?:them|those)|the|my|companies|jobs|places|"
    r"roles|two|three))*\W*$",
    re.I,
)


def _every_company(said: str, bank: FactBank) -> list[str]:
    """ "Both companies": the CV's two employers. With three, "both" is not clear."""
    if not (found := _BOTH.match(said)):
        return []
    names = list(dict.fromkeys(r.company for r in bank.roles() if r.company))
    enough = len(names) == 2 if found[1].lower() == "both" else len(names) > 1
    return names if enough else []


def real_place(where: str, bank: FactBank) -> str:
    """The place as companies when it only says "both companies"; empty, so that it is asked,
    when the CV can't tell which ones."""
    return where if not _BOTH.match(where) else " and ".join(_every_company(where, bank))


def fill_missing(previous: Answer, message: str, bank: FactBank) -> Answer | None:
    """A reply to "where did you use it" or "how did you use it" that names no skill, read as
    the answer to that question in the user's own words. None when it doesn't answer it."""
    said = " ".join(message.split())
    if (
        not said
        or _NOT_THIS.search(said)
        or _UNSURE.search(without_names(said))
        or bare_reply(said)
    ):
        return None
    missing = previous.needs()[:1]
    update: dict[str, str] = {}
    if missing == ["level"]:
        if level := level_from_words(said, said):
            update["level"] = level
    elif missing == ["where"]:
        companies = companies_in(said, bank)
        everywhere = [] if companies else _every_company(said, bank)
        if everywhere:
            update["where"] = " and ".join(everywhere)
        elif len(companies) == 1:
            update["where"] = companies[0]
            after = said[said.lower().find(companies[0].lower()) + len(companies[0]) :]
            if what := _FOR_WHAT.search(after):
                update["what"] = what.group(1).strip(" .,")
        elif not companies and _PLACE_FIRST.match(said):
            place = re.split(r"[,.;]\s", _PLACE_FIRST.sub("", said))[0].strip(" .,")
            if place and len(place.split()) <= MAX_PLACE_WORDS:
                update["where"] = place
    if not update:
        return None
    clear = {"where": "", "what": "", "scale": "", "when": "", "named": [], "about": ""}
    return previous.model_copy(update={**clear, "choices": [], "text": said, **update})
