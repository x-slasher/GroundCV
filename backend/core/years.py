"""Years requirements (R22), decided in code.

"N+ years X": the merged duration of roles whose title or bullets mention X (synonyms
allowed), overlapping roles counted once. No skill named: total experience. At least 50% of
N is partial, less is missing. "Present" uses an injectable clock (`today`).
"""

from __future__ import annotations

import re
from datetime import date

from core.schemas import Fact, FactBank, Match, Requirement
from core.synonyms import mentions, normalise, unify

MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ]
    )
    for m in names
}
PRESENT = {"present", "current", "now", "today", "ongoing", "to date", "till date", "date"}
_YEARS = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:or more\s+)?(?:years?|yrs?)\b(?:\s+of)?(?:\s+(.*))?", re.I
)
_RANGE = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:-|to)\s*\d{1,2}\s*(?:\+|plus)?\s*(?:years?|yrs?)\b(?:\s+of)?"
    r"(?:\s+(.*))?",
    re.I,
)
# Words around the subject that do not name a skill.
GENERIC = frozenset(
    [
        "experience",
        "experienced",
        "professional",
        "relevant",
        "industry",
        "commercial",
        "hands-on",
        "hands",
        "on",
        "work",
        "working",
        "proven",
        "practical",
        "demonstrable",
        "strong",
        "solid",
        "total",
        "overall",
        "in",
        "with",
        "of",
        "the",
        "a",
        "an",
        "as",
        "and",
        "or",
        "at",
        "least",
        "minimum",
        "min",
        "plus",
        "development",
        "developing",
        "developer",
        "developers",
        "engineer",
        "engineers",
        "engineering",
        "programming",
        "software",
        "role",
        "roles",
        "position",
        "positions",
        "career",
        "building",
        "using",
        # "... or a related field", "or equivalent" (Stage 13)
        "related",
        "similar",
        "equivalent",
        "comparable",
        "field",
        "fields",
        "discipline",
        "area",
    ]
)


def parse_years_requirement(text: str) -> tuple[int, str | None] | None:
    """(N, subject) from "5+ years of Python", (N, None) for "5+ years experience"."""
    text = unify(text)  # "3–5" with any dash
    match = _RANGE.search(text) or _YEARS.search(text)
    if not match:
        return None
    years = int(match.group(1))
    rest = (match.group(2) or "").strip()
    rest = re.split(r"[,.;(]| including | such as | ideally ", rest, maxsplit=1)[0]
    alternatives = []
    for part in re.split(r"\s+or\s+|\s*/\s*", rest.lower()):
        words = [w for w in re.findall(r"[\w+#.-]+", part) if w not in GENERIC]
        if words:
            alternatives.append(" ".join(words))
    return years, " or ".join(alternatives) or None


def parse_month(value: str | None, *, end: bool, today: date) -> tuple[int, int] | None:
    """(year, month) for "Mar 2021", "03/2021", "2021-03", "2021" or "Present".

    A year without a month counts from January (start) or to December (end), capped at
    today. Returns None when the text holds no date.
    """
    if not value:
        return None
    text = normalise(value)
    if text in PRESENT or any(text.startswith(p) for p in ("present", "current")):
        return today.year, today.month
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", text)
    if not year_match:
        return None
    year = int(year_match.group(1))
    month = None
    for word in re.findall(r"[a-z]+", text):
        if word in MONTHS:
            month = MONTHS[word]
            break
    if month is None:
        numeric = re.search(r"\b(\d{1,2})\s*[/.-]\s*(?:19|20)\d{2}\b", text) or re.search(
            r"\b(?:19|20)\d{2}\s*[/.-]\s*(\d{1,2})\b", text
        )
        if numeric and 1 <= int(numeric.group(1)) <= 12:
            month = int(numeric.group(1))
    if month is None:
        month = 12 if end else 1
    if (year, month) > (today.year, today.month):
        year, month = today.year, today.month
    return year, month


def role_months(role: Fact, today: date) -> tuple[int, int] | None:
    """Inclusive month interval (as month indexes) of a role, or None without both dates."""
    start = parse_month(role.start, end=False, today=today)
    end = parse_month(role.end, end=True, today=today)
    if start is None or end is None:
        return None
    a, b = start[0] * 12 + start[1] - 1, end[0] * 12 + end[1] - 1
    return (a, b) if b >= a else None


def merged_months(intervals: list[tuple[int, int]]) -> int:
    """Total months covered by inclusive intervals, overlaps counted once."""
    total = 0
    current: tuple[int, int] | None = None
    for a, b in sorted(intervals):
        if current is None or a > current[1] + 1:
            if current:
                total += current[1] - current[0] + 1
            current = (a, b)
        else:
            current = (current[0], max(current[1], b))
    if current:
        total += current[1] - current[0] + 1
    return total


_SUFFIXES = ("ings", "ing", "ers", "er", "ions", "ion", "ors", "or", "ed", "s")


def _stem(word: str) -> str:
    """A rough stem so "teaching", "teacher" and "teachers" meet ("teach"). Only used to
    compare a years requirement's subject with a role."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _stem_mentions(text: str, subject: str) -> bool:
    have = {_stem(w) for w in re.findall(r"[a-z]+", text.lower())}
    wanted = [_stem(w) for w in re.findall(r"[a-z]+", subject.lower())]
    return bool(wanted) and all(w in have for w in wanted)


_ROLE_WORDING = re.compile(r"\bas an?\s|\b(?:role|roles|position|positions|job title)\b", re.I)


def is_role_requirement(text: str) -> bool:
    """ "2+ years in an operations role" or "as a data analyst" names a kind of job, so only
    job titles count, not bullets ("product demos with operations leaders" is not an
    operations role). Found by the non-tech eval, 2026-11-29."""
    return _ROLE_WORDING.search(text) is not None


def role_mentions(bank: FactBank, role: Fact, subject: str, *, title_only: bool = False) -> bool:
    """True if the role's title or header (and, unless `title_only`, its bullets) mention the
    subject (any alternative of "devops or sre"). Titles also match by a shared stem
    ("teaching" and "Mathematics Teacher"); bullets need the words themselves."""
    titles = [t for t in (role.title or "", role.text) if t]
    bullets = [] if title_only else [b.text for b in bank.bullets_for(role.id)]
    alternatives = subject.split(" or ")
    # Stems only on titles: in a bullet they are too loose ("Designed social graphics" is not
    # graphic design experience).
    if any(mentions(t, a) or _stem_mentions(t, a) for a in alternatives for t in titles):
        return True
    return any(mentions(t, a) for a in alternatives for t in bullets)


def years_label(months: int) -> str:
    years = months / 12
    if years < 1:
        return f"{months} month" + ("s" if months != 1 else "")
    rounded = round(years * 2) / 2
    text = f"{rounded:g}"
    return f"about {text} year" + ("s" if rounded != 1 else "")


def evaluate_years(requirement: Requirement, bank: FactBank, today: date) -> Match | None:
    """Decide a years requirement in code. None if the text holds no number of years."""
    parsed = parse_years_requirement(requirement.text)
    if parsed is None:
        return None
    needed, subject = parsed
    chosen: list[tuple[Fact, tuple[int, int]]] = []
    for role in bank.roles():
        interval = role_months(role, today)
        if interval is None:
            continue
        title_only = is_role_requirement(requirement.text)
        if subject is None or role_mentions(bank, role, subject, title_only=title_only):
            chosen.append((role, interval))
    months = merged_months([i for _, i in chosen])
    fact_ids = [r.id for r, _ in chosen]
    what = f"{subject} " if subject else ""
    if months >= needed * 12:
        status = "matched"
    elif months * 2 >= needed * 12:
        status = "partial"
    else:
        status = "missing"
    if months:
        note = f"Your CV shows {years_label(months)} of {what}work; the job asks for {needed}+."
    else:
        note = f"Your CV shows no dated {what}work for this; the job asks for {needed}+ years."
    return Match(
        requirement_id=requirement.id,
        status=status,
        fact_ids=fact_ids,
        note=note,
        method="years",
    )
