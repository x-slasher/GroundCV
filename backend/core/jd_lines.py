"""Requirements traced back to their line in the job post (Stage 13), in code (hard rule 9).

The model that reads a job post sometimes splits "A, B, or C" into three requirements, which
costs a candidate three times, turns every tool named in the duties into a must-have, and
sometimes skips a line. All of it shows once every requirement is matched to the sentence it
came from. Only the post's own words are used.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from core.keys import requirement_key
from core.schemas import Requirement
from core.skill_kinds import CONCEPTS, GENERAL_WORDS, core_words
from core.synonyms import STOPWORDS, find_terms, is_known, tokens, unify

log = logging.getLogger(__name__)

SAME_LINE = 0.6  # share of a requirement's words its line must hold
MIN_WORDS = 4
MAX_CHARS = 160
MAX_LINE = 1000  # characters; a longer line or list is not one requirement
MAX_TITLE_WORDS = 10  # a heading on its own between blank lines

_ASKING = re.compile(
    r"\b(?:requirements?|qualifications?|must[\s-]haves?|nice[\s-]to[\s-]haves?|preferred|bonus|"
    r"desirable|essential|skills|you have|you must|you bring|you need|we need|who you are|"
    r"about you|looking for|helps if|good to have|advantage|ideally|ideal candidate|at minimum|"
    r"minimum qualifications|we (?:also )?value)\b|^(?:education|experience)\b",
    re.I,
)
_OPTIONAL = re.compile(
    r"\b(?:nice[\s-]to[\s-]haves?|preferred|bonus|desirable|plus|helps if|"
    r"good to have|advantage|ideally|also value)\b",
    re.I,
)
_DUTIES = re.compile(
    r"\b(?:duties|responsibilit\w+|(?:what )?you(?:'ll| will)|your (?:role|days?|work|tasks)|"
    r"the role|the job|day[\s-]to[\s-]day|tasks)\b",
    re.I,
)
_COMPANY = re.compile(r"\b(?:offer|benefits|perks|about us|who we are|how to apply)\b", re.I)
# How a line that asks for something starts. Benefits and duties start in other ways.
_STARTS = re.compile(
    r"(?:(?:strong|solid|good|excellent|proven|deep|basic|working|practical|hands-on|clear|"
    r"demonstrated|in-depth)\s+)*(?:ability|able|understanding|knowledge|experience|experienced|"
    r"familiarity|familiar|exposure|proficiency|proficient|expertise|background|grasp|command)\s+"
    r"(?:to|of|in|with|on|\w+ing)\b",
    re.I,
)
_EITHER_OR = re.compile(r"\bor\b", re.I)
# "such as A, B and C", "tools like A or B", "(A, B, C)"
_EXAMPLES = re.compile(r"\b(?:such as|like|e\.g\.,?|for example)\s+", re.I)
_BRACKETS = re.compile(r"\(([^(),]*+,[^()]*+)\)")
_BETWEEN = re.compile(r"\s*[,()]\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", re.I)
_LIST_END = re.compile(r"\s+(?:to|for|by|with|in|within|that|which|when|where)\s", re.I)
_HEAD = re.compile(
    r".*(?:,\s*(?:(?:and|or)\s+)?|\b(?:and|using|with|in|various|such\s+as|like)\s+)", re.I
)
_ASKED_HEAD = re.compile(r".*(?:,\s*(?:(?:and|or)\s+)?|\band\s+)", re.I)
# Starts only where a run of name characters starts, and reads each run once.
_SLASH = re.compile(r"(?<![\w+#.])[\w+#.]++(?:\s?/\s?[A-Z][\w+#.]*+)++")
_NAME_START = re.compile(r"\b[A-Z]")
_YEARS_HEAD = re.compile(
    r"^\d[\d+\s-]*(?:years?|yrs?)\b(?:\s+of)?(?:\s+\w+)?\s+experience\s+(?:with|in|of|using)\s+|"
    r"^\d[\d+\s-]*(?:years?|yrs?)\s+(?:with|in|of|using)\s+",
    re.I,
)
MAX_NAME_WORDS = 3
MAX_DUTIES = 2  # duties without a tool that are listed, so the score stays about requirements
MAX_DUTY_WORDS = 14
MIN_ASKING = 3  # lines a requirements section needs before the duties count for less
_YEARS = re.compile(r"\d|\b(?:years?|yrs?)\b", re.I)
# "3+ years of ..." is the years check's; "3rd party systems" is not
# (starts at the last digit of a number, so a long one is read once)
_YEARS_ASKED = re.compile(
    r"\d(?!\d)\s*+(?:(?:\+|-|to|\u2013)\s*+)?\d*+\+?\s*+(?:years?|yrs?)\b", re.I
)
# Duties of nearly every job: with others, or about how the work goes. Nothing a CV line shows.
_ANY_JOB = re.compile(
    r"^(?:work|collaborate|partner|cooperate|liaise|communicate|agree|join|help|support|take\s+part"
    r"|participate|attend|contribute|keep|stay|share|report|ensure|make\s+sure|be|act|assist)\b",
    re.I,
)
# "Acme is building ...", "We are looking for ...": about the employer, not something to do.
_STATEMENT = re.compile(
    r"^(?:(?:The|Our|This) \w+|[A-Z][\w&.-]*(?: [A-Z][\w&.-]*){0,2}) "
    r"(?:is|are|was|were|has|have|believes?|offers?|provides?)\b"
)
_CONTRAST = re.compile(r",?\s+(?:rather than|instead of|as opposed to)\b.*$", re.I)


@dataclass
class _Line:
    text: str
    asking: bool
    optional: bool
    duty: bool
    intro: bool  # before the first section of duties or requirements
    words: frozenset[str]
    members: list[Requirement] = field(default_factory=list)


def _is_heading(line: str, max_words: int = 6) -> bool:
    words = len(line.split())
    return words <= max_words and not line.endswith((".", ",", ";")) and line[:1].isalnum()


def _is_title(line: str, above: str, below: str) -> bool:
    """A section heading. A short line that touches another line is a list item ("Python"
    under "C#", a post pasted without its bullets) unless it says what the section is
    ("Nice to have", "Requirements:"). A line on its own between blank lines may be longer
    ("What Every Applicant Should Bring On Day One")."""
    if not above and not below:
        return _is_heading(line, MAX_TITLE_WORDS)
    if not _is_heading(line) or _STARTS.match(line):
        return False
    return line.endswith(":") or any(p.search(line) for p in (_ASKING, _DUTIES, _COMPANY))


def _lines(post: str) -> list[_Line]:
    out: list[_Line] = []
    asking = optional = duty = False
    intro = True
    raws = [unify(raw).strip() for raw in post.splitlines()]
    for at, line in enumerate(raws):
        above = raws[at - 1] if at else ""
        below = raws[at + 1] if at + 1 < len(raws) else ""
        # "... in the company.Duties and responsibilities:" ends a paragraph with a heading
        tail = re.split(r"[.!?]", line)[-1].strip()
        title = line if _is_title(line, above, below) else tail if tail.endswith(":") else ""
        if not _is_heading(title, MAX_TITLE_WORDS) or (asking and _STARTS.match(title)):
            title = ""
        if line and title != line:
            for sentence in re.split(r"(?<=[.;])\s+(?=[A-Z])", line.lstrip("-*•· ")):
                text = sentence.strip().rstrip(".;")
                out.append(_Line(text, asking, optional, duty, intro, _words(text)))
        if title:
            asking = _ASKING.search(title) is not None
            optional = _OPTIONAL.search(title) is not None
            # a heading inside the duties ("Growth of the team") does not end them
            ends = asking or _COMPANY.search(title) is not None
            duty = not ends and (duty or _DUTIES.search(title) is not None)
            intro = intro and not asking and not duty
    return out


def _words(text: str) -> frozenset[str]:
    """The words that tell lines apart; all words when only general ones are there."""
    words = core_words(text)
    return frozenset(w for w in words if w not in GENERAL_WORDS) or words


# One ability in different words: (words that name it, words that may stand next to them).
_ABILITIES = (
    (
        frozenset(
            [
                "bug",
                "bugs",
                "bugfixing",
                "debug",
                "debugging",
                "troubleshoot",
                "troubleshooting",
            ]
        ),
        frozenset(
            [
                "fix",
                "fixing",
                "fixes",
                "resolve",
                "resolving",
                "resolution",
                "find",
                "finding",
                "track",
                "tracking",
            ]
        ),
    ),
    (
        frozenset(["refactor", "refactoring"]),
        frozenset(["codebase", "codebases", "existing"]),
    ),
    (
        frozenset(
            [
                "optimization",
                "optimizations",
                "optimisation",
                "optimisations",
                "optimize",
                "optimise",
            ]
        ),
        frozenset(["performance", "deliver", "delivering", "effective"]),
    ),
    (
        frozenset(["review", "reviews", "reviewing"]),
        frozenset(["code", "pull", "request", "requests", "peer"]),
    ),
    (
        frozenset(["mentor", "mentoring", "coach", "coaching"]),
        frozenset(
            ["junior", "engineers", "developers", "colleagues", "staff", "members", "others"]
        ),
    ),
    (
        frozenset(["documentation", "documenting"]),
        frozenset(["technical", "write", "writing", "clear", "maintain", "maintaining"]),
    ),
)
_BESIDE = frozenset(
    [
        "ability",
        "proven",
        "complex",
        "difficult",
        "subtle",
        "large",
        "big",
        "code",
        "software",
        "system",
        "systems",
        "application",
        "applications",
        "issue",
        "issues",
        "problem",
        "problems",
        "production",
    ]
)
# "Global, fully remote", "Remote (worldwide)": a place that rules nobody out. Digits and signs
# ("100%") are only in the last part, so there is one way to read any text.
_ANYWHERE = re.compile(
    r"(?:\b(?:fully?|global(?:ly)?|worldwide|world|international|anywhere|remote(?:ly)?"
    r"|fully?remote|location|work(?:ing)?|from|in|the|role|position|or|and|home)\b|[\W\d_])++",
    re.I,
)


def _ability(requirement: Requirement) -> int | None:
    if requirement.category not in ("skill", "soft") or requirement.listed:
        return None
    words = {w for w in tokens(requirement.text) if w not in STOPWORDS and w not in GENERAL_WORDS}
    for number, (names, around) in enumerate(_ABILITIES):
        if words & names and words <= names | around | _BESIDE:
            return number
    return None


def _join_abilities(out: list[Requirement]) -> None:
    """ "Debugging", "troubleshoot applications" and "fixing bugs" are one thing to show, not three
    gaps. A must-have wording is kept before a nice to have, else the first."""
    kept: dict[int, Requirement] = {}
    for requirement in sorted(out, key=lambda r: r.type != "must"):
        number = _ability(requirement)
        if number is None:
            continue
        if number in kept:
            _remove(out, requirement)
        else:
            kept[number] = requirement


def settle(requirements: Sequence[Requirement], post: str) -> list[Requirement]:
    """The requirements with lists joined, skipped lines added and tools that only the duties
    mention marked nice to have, ids in order."""
    lines = _lines(post)
    out = list(requirements)
    for requirement in out:
        if requirement.category == "experience_years" and not _YEARS.search(requirement.text):
            requirement.category = "skill"  # "experience with open source" names no years
            requirement.key = requirement_key(requirement)
        words = _words(requirement.text)
        shares = [len(words & line.words) / len(words) if words else 0.0 for line in lines]
        best = max(shares, default=0.0)
        if best >= SAME_LINE:
            for line, share in zip(lines, shares, strict=True):
                if share == best:
                    line.members.append(requirement)
    ranked = sum(line.asking and not line.optional for line in lines) >= MIN_ASKING
    if ranked:
        _rank(lines, out)
    for requirement in [r for r in out if r.category == "location"]:
        if re.search(r"remote|anywhere|worldwide", requirement.text, re.I) and _ANYWHERE.fullmatch(
            requirement.text
        ):
            _remove(out, requirement)
    before = len(out)
    for line in sorted(lines, key=lambda x: (not x.asking, x.optional)):  # must-haves first
        _join_slash(line, out)
        _join_examples(line, out, ranked)
        _join(line, out)
    added = [r for line in lines if (r := _skipped(line)) is not None]
    out += added
    if ranked:
        duties = _main_duties(lines, out)
        out += duties
        added += duties
    _join_abilities(out)
    joined = before + len(added) - len(out)
    for number, requirement in enumerate(out, start=1):
        requirement.id = f"R{number}"
    if joined or added:
        log.info("jd lines joined=%d added=%d", joined, len(added))
    return out


def _rank(lines: list[_Line], out: list[Requirement]) -> None:
    """What only the duties mention is nice to have; a duty that names no tool is no
    requirement ("Set the standards for ...")."""
    for requirement in list(out):
        sources = [line for line in lines if any(m is requirement for m in line.members)]
        asking = [line for line in sources if line.asking]
        if not sources or requirement.category in ("education", "language", "location"):
            continue
        if all(line.intro for line in sources) and requirement.category in ("skill", "soft"):
            if not find_terms(requirement.text, in_list=True) - CONCEPTS:
                _remove(out, requirement)  # "overseeing the design of ...": what the job is
            continue
        if not asking and not all(line.duty or line.intro for line in sources):
            continue
        if all(line.optional for line in asking):
            requirement.type = "nice"
        first = requirement.text.split()[0].lower()
        is_duty = not asking and any(x.text.lower().startswith(first) for x in sources)
        if is_duty and not find_terms(requirement.text, in_list=True) - CONCEPTS:
            _remove(out, requirement)


def _remove(out: list[Requirement], requirement: Requirement) -> None:
    out[:] = [r for r in out if r is not requirement]


def _open(line: _Line, out: list[Requirement]) -> list[Requirement]:
    """The line's skill items that are still separate requirements."""
    return [
        m for m in line.members
        if any(m is r for r in out) and m.category in ("skill", "soft") and not m.listed
    ]  # fmt: skip


def _replace(
    out: list[Requirement], members: list[Requirement], text: str, listed: list[str], nice: bool
) -> None:
    whole = Requirement(
        id="", text=text, type="nice" if nice else "must", category="skill", listed=listed
    )
    whole.key = requirement_key(whole)
    at = next(i for i, r in enumerate(out) if r is members[0])
    out[at] = whole
    for other in members[1:]:
        _remove(out, other)


def _slash_lists(text: str) -> list[str]:
    """ "Java/Kotlin", "Redis / RabbitMQ / Celery": capitalised names joined by a slash."""
    found = []
    for match in _SLASH.finditer(text):
        start = _NAME_START.search(match.group())
        names = match.group()[start.start() :] if start else ""
        if "/" in names:
            found.append(names)
    return found


def _join_slash(line: _Line, out: list[Requirement]) -> None:
    """ "Java/Kotlin" or "Redis / RabbitMQ / Celery" split into one requirement per name is
    one requirement: any of them is enough."""
    for found in _slash_lists(line.text):
        names = [n.strip() for n in found.split("/")]
        members = [m for m in _open(line, out) if _words(m.text) & _words(" ".join(names))]
        first = next((m for m in members if _words(names[0]) <= _words(m.text)), None)
        if first is None or len(members) != len(names) or names[1] in first.text:
            continue
        ordered = [first, *(m for m in members if m is not first)]
        either = f"{', '.join(names[:-1])} or {names[-1]}"
        text = first.text.replace(names[0], either)
        _replace(out, ordered, text, [], all(m.type == "nice" for m in members))


def _join_examples(line: _Line, out: list[Requirement], ranked: bool) -> None:
    for text, names in _example_lists(line):
        if len(text) > MAX_LINE:
            continue
        inside = _words(text)
        members = [m for m in _open(line, out) if _words(m.text) <= inside]
        if not members:
            continue
        weaker = line.optional or (ranked and line.duty)
        if weaker and any(set(m.listed) & set(names) for m in out):
            for member in members:  # a stronger line already asks for this list
                _remove(out, member)
            continue
        nice = weaker or all(m.type == "nice" for m in members)
        _replace(out, members, text, names, nice)


def _example_lists(line: _Line) -> list[tuple[str, list[str]]]:
    """(the phrase, the names in it) for every list of examples in the line."""
    text = line.text
    head = _ASKED_HEAD if line.asking else _HEAD
    brackets = list(_BRACKETS.finditer(text))
    found: list[tuple[str, list[str]]] = []
    examples = _EXAMPLES.search(text)
    if examples and len(brackets) < 2:
        tail = text[examples.end() :]
        end = _LIST_END.search(tail)
        tail = tail[: end.start()] if end else tail
        names = _names(tail)
        if len(names) >= 2:
            start = head.match(text[: examples.start()].rstrip(", "))
            shown = tail[: tail.rfind(names[-1]) + len(names[-1])]
            found.append((text[start.end() if start else 0 : examples.end()] + shown, names))
            brackets = []
    for bracket in brackets:
        names = _names(bracket.group(1))
        if len(names) >= 2:
            start = head.match(text[: bracket.start()])
            phrase = text[start.end() if start else 0 : bracket.end()]
            found.append((re.sub(r"^such as ", "", phrase), names))
    return [(_YEARS_HEAD.sub("", phrase.strip(" ,")), names) for phrase, names in found]


def _names(text: str) -> list[str]:
    """The named things in a list: a capital letter, a digit or a known skill."""
    names: dict[str, None] = {}
    for part in (p.strip() for p in _BETWEEN.split(text)):
        named = re.search(r"[A-Z0-9]", part) or is_known(part)
        if part and named and len(part.split()) <= MAX_NAME_WORDS:
            names[part] = None
    return list(names)


def _join(line: _Line, out: list[Requirement]) -> None:
    """One requirement for "A, B, or C": meeting any of them is enough."""
    if len(line.text) > MAX_LINE:
        return
    if not _EITHER_OR.search(line.text) or re.search(r"\band\b", line.text, re.I):
        return
    members = _open(line, out)
    if len(members) < 2:
        return
    lowered = line.text.lower()
    starts = [at for r in members if (at := lowered.find(unify(r.text).lower())) >= 0]
    text = line.text[min(starts, default=0) :]
    _replace(out, members, text, [], all(r.type == "nice" for r in members))


def _main_duties(lines: Sequence[_Line], out: Sequence[Requirement]) -> list[Requirement]:
    """The first duties that say what the work is and that nothing in the list covers yet, as
    nice to have (DECISIONS 46): "Write automated checks for the booking flow". A post lists its
    main work first. Duties that name a tool are handled by `_rank`."""
    covered = [_words(r.text) for r in out]
    found: list[Requirement] = []
    for line in lines:
        text = line.text
        if len(found) == MAX_DUTIES:
            break
        if (
            len(text) > MAX_LINE
            or not line.duty
            or not MIN_WORDS <= len(text.split()) <= MAX_DUTY_WORDS
        ):
            continue
        if _STATEMENT.match(text):
            continue
        if _ANY_JOB.match(text) or _YEARS_ASKED.search(text) or not text[:1].isupper():
            continue
        if find_terms(text, in_list=True) - CONCEPTS:
            continue
        if any(words and len(words & line.words) / len(words) >= SAME_LINE for words in covered):
            continue
        duty = Requirement(id="", text=text, type="nice", category="skill", duty=True)
        duty.key = requirement_key(duty)
        found.append(duty)
        covered.append(line.words)
    return found


def _skipped(line: _Line) -> Requirement | None:
    """A line of a requirements section that no requirement came from."""
    if line.members or not line.asking or not _STARTS.match(line.text):
        return None
    text = _CONTRAST.sub("", line.text)
    if len(text.split()) < MIN_WORDS or len(text) > MAX_CHARS or _YEARS_ASKED.search(text):
        return None
    found = Requirement(
        id="", text=text, type="nice" if line.optional else "must", category="skill"
    )
    found.key = requirement_key(found)
    return found
