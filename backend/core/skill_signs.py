"""Signs of broad areas (Stage 13): which CV lines the model should see when a requirement
names an area ("concurrency") that a CV shows in other words ("Celery workers").
They choose what is shown; the model still decides and must quote a line."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from core.schemas import Fact, FactBank
from core.synonyms import unify

SIGNS_PATH = Path(__file__).parent / "skill_signs.yaml"
MAX_SIGN_LINES = 3
# Headings, the contact block and the summary are left out: weak evidence for an area.
_ORDER = {"bullet": 0, "project": 1, "education": 1, "certification": 1, "skill": 2, "other": 3}

_LIST_LINE = re.compile(r"[\w &/+-]{2,40}:\s[^.]*,[^.]*$")


def _any_of(terms: Iterable[str]) -> re.Pattern[str]:
    words = sorted((unify(t).lower() for t in terms), key=len, reverse=True)
    # "led a * team" allows up to two words at the star
    forms = [re.escape(w).replace(r"\ \*\ ", r"\s+(?:[\w-]+\s+){0,2}") for w in words]
    return re.compile(r"(?<![\w+#])(?:" + "|".join(forms) + r")(?:s|es)?(?![\w+#])")


@dataclass(frozen=True)
class Area:
    name: str
    asked: re.Pattern[str]
    signs: re.Pattern[str]
    result: bool = False  # one line that shows it is enough
    shown: re.Pattern[str] | None = None  # what a line must say to show it in full


@lru_cache(maxsize=1)
def areas() -> tuple[Area, ...]:
    raw = yaml.safe_load(SIGNS_PATH.read_text(encoding="utf-8"))
    return tuple(
        Area(
            str(n),
            _any_of(d["asked"]),
            _any_of(d["signs"]),
            bool(d.get("result")),
            _any_of(d["shown"]) if "shown" in d else None,
        )
        for n, d in raw.items()
    )


def areas_asked(text: str) -> tuple[Area, ...]:
    """The broad areas a requirement names."""
    lowered = unify(text).lower()
    return tuple(a for a in areas() if a.asked.search(lowered))


def sign_at(text: str, asked: Iterable[Area]) -> int | None:
    """Where the first sign of the areas is in a CV line, or None."""
    lowered = unify(text).lower()
    hits = [m.start() for a in asked if (m := a.signs.search(lowered))]
    return min(hits) if hits else None


def sign_lines(text: str, bank: FactBank) -> list[str]:
    """Ids of up to three CV lines with a sign of the areas `text` names, work lines first."""
    asked = areas_asked(text)
    if not asked:
        return []
    found = [f for f in bank.facts if f.kind in _ORDER and sign_at(f.text, asked) is not None]
    return [f.id for f in sorted(found, key=_strength)[:MAX_SIGN_LINES]]


def only_indirect(text: str, cited: Iterable[Fact], shown: Iterable[Fact]) -> bool:
    """True when the cited lines hint at the areas `text` names without showing them: no line
    names an area, and fewer than two shown lines about the work have a sign of it."""
    asked = [a for a in areas_asked(text) if not a.result]
    facts = list(cited)
    texts = [unify(f.text).lower() for f in facts]
    if not asked or any((a.shown or a.asked).search(t) for a in asked for t in texts):
        return False
    if any(a.shown for a in asked):
        return True
    work = [f for f in shown if f.kind in _ORDER and _strength(f) < _ORDER["skill"]]
    return sum(sign_at(f.text, asked) is not None for f in work) < 2


def _strength(fact: Fact) -> int:
    """Lines about the work first; "Tech stack: Python, Celery" is a list, like a skill."""
    return _ORDER["skill"] if _LIST_LINE.match(fact.text) else _ORDER[fact.kind]
