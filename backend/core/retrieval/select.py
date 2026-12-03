"""Choose which CV facts go into a generation prompt, within a token budget (hard rule 11).

Code decides (rule 9): role and education facts come first so every claim has its context,
then the other facts in order of BM25 relevance to the job text. The chosen facts are
returned in CV order. Nothing is cut silently: callers log how many facts were left out.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.budget import DEFAULT_CHARS_PER_TOKEN, estimate_tokens
from core.retrieval.bm25 import BM25Index
from core.schemas import Fact

ANCHOR_KINDS = ("role", "education")


def fact_line(fact: Fact) -> str:
    return f"{fact.id}: {fact.text}"


def pick_facts(
    facts: Sequence[Fact],
    query: str,
    max_tokens: int,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> list[Fact]:
    """Facts whose `fact_line`s (joined by newlines) fit `max_tokens`, most relevant first."""
    if max_tokens <= 0 or not facts:
        return []
    anchors = [f for f in facts if f.kind in ANCHOR_KINDS]
    others = [f for f in facts if f.kind not in ANCHOR_KINDS]
    by_id = {f.id: f for f in others}
    ranked = [by_id[i] for i, _ in BM25Index(others).rank(query)] if others else []
    chosen: set[str] = set()
    used = 0
    for fact in [*anchors, *ranked]:
        cost = estimate_tokens(fact_line(fact), chars_per_token) + 1  # +1 for the newline
        if used + cost > max_tokens:
            continue
        chosen.add(fact.id)
        used += cost
    return [f for f in facts if f.id in chosen]
