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
from core.synonyms import find_terms, is_known, unify

log = logging.getLogger(__name__)

SAME_LINE = 0.6  # share of a requirement's words its line must hold
MIN_WORDS = 4
MAX_CHARS = 160

_ASKING = re.compile(
    r"\b(?:requirements?|qualifications?|must[\s-]haves?|nice[\s-]to[\s-]haves?|preferred|bonus|"
    r"desirable|essential|skills|you have|you must|you bring|you need|we need|who you are|"
    r"about you|looking for|helps if|good to have|advantage|ideally)\b|^(?:education|experience)\b",
    re.I,
)
_OPTIONAL = re.compile(
    r"\b(?:nice[\s-]to[\s-]haves?|preferred|bonus|desirable|plus|helps if|"
    r"good to have|advantage|ideally)\b",
    re.I,
)
_DUTIES = re.compile(
    r"\b(?:duties|responsibilit\w+|(?:what )?you(?:'ll| will)|your role|the role|the job|"
    r"day[\s-]to[\s-]day|tasks)\b",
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
_BRACKETS = re.compile(r"\(([^()]*,[^()]*)\)")
_BETWEEN = re.compile(r"\s*[,()]\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", re.I)
_LIST_END = re.compile(r"\s+(?:to|for|by|with|in|within|that|which|when|where)\s", re.I)
_HEAD = re.compile(
    r".*(?:,\s*(?:(?:and|or)\s+)?|\b(?:and|using|with|in|various|such\s+as|like)\s+)", re.I
)
_ASKED_HEAD = re.compile(r".*(?:,\s*(?:(?:and|or)\s+)?|\band\s+)", re.I)
_SLASH = re.compile(r"\b([A-Z][\w+#.]*)/([A-Z][\w+#.]*)")
_YEARS_HEAD = re.compile(
    r"^\d[\d+\s-]*(?:years?|yrs?)\b(?:\s+of)?(?:\s+\w+)?\s+experience\s+(?:with|in|of|using)\s+|"
    r"^\d[\d+\s-]*(?:years?|yrs?)\s+(?:with|in|of|using)\s+",
    re.I,
)
MAX_NAME_WORDS = 3
MIN_ASKING = 3  # lines a requirements section needs before the duties count for less
_YEARS = re.compile(r"\d|\b(?:years?|yrs?)\b", re.I)
_CONTRAST = re.compile(r",?\s+(?:rather than|instead of|as opposed to)\b.*$", re.I)


@dataclass
class _Line:
    text: str
    asking: bool
    optional: bool
    duty: bool
    words: frozenset[str]
    members: list[Requirement] = field(default_factory=list)


def _is_heading(line: str) -> bool:
    return len(line.split()) <= 6 and not line.endswith((".", ",", ";")) and line[:1].isalnum()


def _lines(post: str) -> list[_Line]:
    out: list[_Line] = []
    asking = optional = duty = False
    for raw in post.splitlines():
        line = unify(raw).strip()
        # "... in the company.Duties and responsibilities:" ends a paragraph with a heading
        tail = re.split(r"[.!?]", line)[-1].strip()
        title = line if _is_heading(line) else tail if tail.endswith(":") else ""
        if not _is_heading(title) or (asking and _STARTS.match(title)):
            title = ""
        if line and title != line:
            for sentence in re.split(r"(?<=[.;])\s+(?=[A-Z])", line.lstrip("-*•· ")):
                text = sentence.strip().rstrip(".;")
                out.append(_Line(text, asking, optional, duty, _words(text)))
        if title:
            asking = _ASKING.search(title) is not None
            optional = _OPTIONAL.search(title) is not None
            # a heading inside the duties ("Growth of the team") does not end them
            ends = asking or _COMPANY.search(title) is not None
            duty = not ends and (duty or _DUTIES.search(title) is not None)
    return out


def _words(text: str) -> frozenset[str]:
    """The words that tell lines apart; all words when only general ones are there."""
    words = core_words(text)
    return frozenset(w for w in words if w not in GENERAL_WORDS) or words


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
    before = len(out)
    for line in sorted(lines, key=lambda x: (not x.asking, x.optional)):  # must-haves first
        _join_slash(line, out)
        _join_examples(line, out, ranked)
        _join(line, out)
    joined = before - len(out)
    added = [r for line in lines if (r := _skipped(line)) is not None]
    out += added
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
        if not asking and not all(line.duty for line in sources):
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


def _join_slash(line: _Line, out: list[Requirement]) -> None:
    """ "Java/Kotlin" split into two requirements is "Java or Kotlin"."""
    for a, b in _SLASH.findall(line.text):
        members = [m for m in _open(line, out) if _words(m.text) & _words(f"{a} {b}")]
        first = next((m for m in members if _words(a) <= _words(m.text)), None)
        if first is None or len(members) != 2 or b in first.text:
            continue
        ordered = [first, *(m for m in members if m is not first)]
        text = first.text.replace(a, f"{a} or {b}")
        _replace(out, ordered, text, [], all(m.type == "nice" for m in members))


def _join_examples(line: _Line, out: list[Requirement], ranked: bool) -> None:
    for text, names in _example_lists(line):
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
    names: list[str] = []
    for part in (p.strip() for p in _BETWEEN.split(text)):
        named = re.search(r"[A-Z0-9]", part) or is_known(part)
        if part and named and len(part.split()) <= MAX_NAME_WORDS and part not in names:
            names.append(part)
    return names


def _join(line: _Line, out: list[Requirement]) -> None:
    """One requirement for "A, B, or C": meeting any of them is enough."""
    if not _EITHER_OR.search(line.text) or re.search(r"\band\b", line.text, re.I):
        return
    members = _open(line, out)
    if len(members) < 2:
        return
    lowered = line.text.lower()
    starts = [at for r in members if (at := lowered.find(unify(r.text).lower())) >= 0]
    text = line.text[min(starts, default=0) :]
    _replace(out, members, text, [], all(r.type == "nice" for r in members))


def _skipped(line: _Line) -> Requirement | None:
    """A line of a requirements section that no requirement came from."""
    if line.members or not line.asking or not _STARTS.match(line.text):
        return None
    text = _CONTRAST.sub("", line.text)
    if len(text.split()) < MIN_WORDS or len(text) > MAX_CHARS or re.search(r"\d", text):
        return None
    found = Requirement(
        id="", text=text, type="nice" if line.optional else "must", category="skill"
    )
    found.key = requirement_key(found)
    return found
