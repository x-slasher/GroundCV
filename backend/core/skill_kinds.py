"""Kinds of skill, decided in code (Stage 13): PostgreSQL is a relational database, pytest is
automated testing. Also `core_words`, the meaningful words of a requirement."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from core.schemas import Fact, FactBank
from core.synonyms import STOPWORDS, mentions, tokens

KINDS_PATH = Path(__file__).parent / "skill_kinds.yaml"

# Wording around a subject that asks for no more than the subject. "Deep", "advanced" and
# "expert" are left out on purpose: they ask for more than a tool's name can show.
FILLER = frozenset(
    [
        "ability",
        "abilities",
        "able",
        "basic",
        "basics",
        "clear",
        "common",
        "concept",
        "concepts",
        "environment",
        "environments",
        "excellent",
        "experience",
        "experienced",
        "familiar",
        "familiarity",
        "fundamental",
        "fundamentals",
        "general",
        "good",
        "hands-on",
        "hands",
        "high",
        "knowledge",
        "level",
        "logical",
        "practical",
        "practice",
        "practices",
        "principle",
        "principles",
        "proven",
        "skill",
        "skills",
        "solid",
        "strong",
        "system",
        "systems",
        "technique",
        "techniques",
        "tool",
        "tools",
        "understanding",
        "various",
        "workflow",
        "workflows",
        "working",
    ]
)
# Words that name nothing by themselves ("or similar technologies").
GENERAL_WORDS = FILLER | frozenset(
    [
        "another",
        "any",
        "area",
        "areas",
        "comparable",
        "equivalent",
        "equivalents",
        "field",
        "fields",
        "framework",
        "frameworks",
        "language",
        "languages",
        "library",
        "libraries",
        "method",
        "methods",
        "methodology",
        "methodologies",
        "other",
        "others",
        "platform",
        "platforms",
        "product",
        "products",
        "programming",
        "related",
        "relevant",
        "role",
        "roles",
        "service",
        "services",
        "similar",
        "software",
        "solution",
        "solutions",
        "stack",
        "stacks",
        "such",
        "technical",
        "technologies",
        "technology",
        "work",
    ]
)
# "Or other databases", "one or more databases": still asks for the kind, one member is enough.
ANY_OF = frozenset(
    ["another", "any", "comparable", "equivalent", "least", "major", "modern", "more", "one",
     "other", "similar"]
)  # fmt: skip


# Dictionary terms that describe a practice: a CV line can show them without the words.
CONCEPTS = frozenset(
    {"team leadership", "mentoring", "stakeholder management", "api design", "code review",
     "security", "performance optimisation", "observability", "accessibility",
     "user experience", "object-oriented programming", "data structures and algorithms",
     "event-driven architecture", "computer science", "ci/cd", "infrastructure as code",
     "version control", "message queues", "containers", "microservices", "etl"}
)  # fmt: skip


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and word[-2] != "s" else word


_FILLER = frozenset(_singular(w) for w in FILLER)


def core_words(text: str) -> frozenset[str]:
    """The meaningful words of a requirement, singular, without the wording around them."""
    words = {_singular(w) for w in tokens(text) if w not in STOPWORDS}
    return frozenset(words - _FILLER)


def names_something(text: str) -> bool:
    """False for a phrase made only of general words, such as "technologies"."""
    return any(w not in GENERAL_WORDS and w not in STOPWORDS for w in tokens(text))


@dataclass(frozen=True)
class Kind:
    name: str
    phrases: tuple[frozenset[str], ...]
    members: tuple[str, ...]


def _flat(members: Iterable) -> Iterable[str]:
    for member in members:
        if isinstance(member, list):
            yield from _flat(member)
        else:
            yield str(member)


@lru_cache(maxsize=1)
def kinds() -> tuple[Kind, ...]:
    raw = yaml.safe_load(KINDS_PATH.read_text(encoding="utf-8"))
    return tuple(
        Kind(
            str(name),
            tuple(core_words(p) - ANY_OF for p in data["phrases"]),
            tuple(_flat(data["members"])),
        )
        for name, data in raw.items()
    )


def kind_of(text: str) -> Kind | None:
    """The kind `text` asks for. None when it names no kind, or asks for more than the kind."""
    wanted = core_words(text) - ANY_OF
    return next((k for k in kinds() if wanted and wanted in k.phrases), None)


def kind_fact(text: str, bank: FactBank) -> Fact | None:
    """The CV line that shows a member of the kind `text` asks for, skill lists first."""
    kind = kind_of(text)
    if kind is None:
        return None
    facts = [f for f in bank.facts if f.kind != "contact"]
    for fact in sorted(facts, key=lambda f: f.kind != "skill"):
        if any(mentions(fact.text, m, in_list=fact.kind == "skill") for m in kind.members):
            return fact
    return None
