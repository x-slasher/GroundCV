"""Requirement keys (R35): one canonical name per skill.

"Apache Kafka", "Kafka" and "event streaming (Kafka)" all give `kafka`; "K8s" and
"Kubernetes" give `kubernetes`. Used for exact matching (Stage 2), merging duplicate
requirements across JD chunks (R49) and stored answers (Stage 3).
"""

from __future__ import annotations

import re

from core.schemas import Requirement
from core.synonyms import canonical, find_terms, is_known, normalise

VENDOR_PREFIXES = (
    "apache",
    "microsoft",
    "amazon",
    "aws",
    "google",
    "oracle",
    "ibm",
    "hashicorp",
    "adobe",
    "atlassian",
    "red hat",
)
# Wording around a skill that does not change which skill it is.
_LEAD = re.compile(
    r"^(?:(?:strong|solid|good|excellent|proven|deep|demonstrable|hands-on|practical|"
    r"working|professional|commercial|extensive|some|basic|advanced)\s+)*"
    r"(?:(?:experience|knowledge|understanding|proficiency|familiarity|expertise|skills?)"
    r"\s+(?:with|in|of|using)\s+)?",
)
_TRAIL = re.compile(r"\s+(?:experience|skills?|knowledge|expertise)$")
_PARENS = re.compile(r"\(([^()]+)\)")
NON_SKILL_CATEGORIES = ("experience_years", "education", "language", "location")


# Product names whose part after the vendor is an ordinary word: "Google Analytics" must not
# become "analytics" (it would match "Data Analytics"), nor "Microsoft Word" become "word".
# Found by the non-tech eval, 2026-11-29.
GENERIC_AFTER_VENDOR = frozenset(
    {"analytics", "ads", "cloud", "sheets", "docs", "drive", "workspace", "office", "teams",
     "word", "search", "forms", "sites", "maps", "project", "access", "dynamics", "suite",
     "pages", "numbers", "sign", "meet", "calendar", "planner", "lists", "stream", "tag manager",
     "data studio", "business", "connect", "photos", "fonts", "express", "acrobat reader"}
)  # fmt: skip


def _strip_vendor(name: str) -> str:
    for prefix in VENDOR_PREFIXES:
        if name.startswith(prefix + " ") and len(name) > len(prefix) + 1:
            rest = name[len(prefix) + 1 :]
            return name if rest in GENERIC_AFTER_VENDOR else rest
    return name


def skill_key(text: str) -> str:
    """Canonical key for a skill phrase."""
    norm = normalise(text)
    inner = _PARENS.search(norm)
    if inner and inner.group(1).strip():
        norm = normalise(inner.group(1))
    norm = _TRAIL.sub("", _LEAD.sub("", norm)).strip()
    if is_known(norm):
        return _strip_vendor(canonical(norm))
    stripped = _strip_vendor(norm)
    if is_known(stripped):
        return _strip_vendor(canonical(stripped))
    terms = find_terms(norm, in_list=True)
    if len(terms) == 1:
        return _strip_vendor(terms.pop())
    return stripped


def requirement_key(requirement: Requirement) -> str:
    """Skill and soft requirements use the skill key; others are keyed by category."""
    if requirement.category in NON_SKILL_CATEGORIES:
        return f"{requirement.category}:{normalise(requirement.text)}"
    return skill_key(requirement.text)
