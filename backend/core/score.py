"""Fit score (PLAN 5.1): S = 10 * sum(w_i * c_i) / sum(w_i).

w = 2 for must, 1 for nice; c = 1 matched, 0.5 partial, 0 missing. Skill and soft
requirements always count, except personal qualities, which a CV cannot show and which never
count (Stage 13, core/qualities.py). Other requirements (years, degree, location, language)
count only when the user said so, per item (R53). Rounded to one decimal, half up (R47).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel

from core.llm import LLMClient, LLMError, build_messages
from core.qualities import is_quality
from core.schemas import Match, Requirement, ScoreResult

log = logging.getLogger(__name__)

WEIGHTS = {"must": 2, "nice": 1}
CREDIT = {"matched": 1.0, "partial": 0.5, "missing": 0.0}
# Requirement category -> the `count_other` setting that controls it (PLAN 3.3, R53).
OTHER_CATEGORIES = {
    "experience_years": "years",
    "education": "degree",
    "location": "location",
    "language": "language",
}
NO_REQUIREMENTS_REASON = "The job post lists no requirements I can score."


def is_other(requirement: Requirement) -> bool:
    return requirement.category in OTHER_CATEGORIES


def is_counted(
    requirement: Requirement,
    count_other: Mapping[str, bool] | None = None,
    count_ids: Collection[str] | None = None,
) -> bool:
    """Skill and soft items always count; personal qualities never do. Other items count when
    their id is in `count_ids` or their category is switched on in `count_other` (keys: years,
    degree, location, language, or `all`)."""
    if not is_other(requirement):
        return not is_quality(requirement)
    if count_ids is not None and requirement.id in count_ids:
        return True
    settings = count_other or {}
    return bool(settings.get(OTHER_CATEGORIES[requirement.category], settings.get("all", False)))


def compute_score(
    requirements: Sequence[Requirement],
    matches: Sequence[Match],
    count_other: Mapping[str, bool] | None = None,
    count_ids: Collection[str] | None = None,
) -> ScoreResult:
    """Score from the counted requirements. No counted requirement gives no score."""
    status = {m.requirement_id: m.status for m in matches}
    counted = [r for r in requirements if is_counted(r, count_other, count_ids)]
    if not counted:
        return ScoreResult(score=None, reason=NO_REQUIREMENTS_REASON)
    possible = sum(WEIGHTS[r.type] for r in counted)
    earned = sum(WEIGHTS[r.type] * CREDIT[status.get(r.id, "missing")] for r in counted)
    # Work in exact fractions: 10 * earned / possible, then round half up.
    score = Decimal(str(earned)) * 10 / Decimal(possible)
    rounded = float(score.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return ScoreResult(
        score=rounded, counted_ids=[r.id for r in counted], possible=possible, earned=earned
    )


class ReasonReply(BaseModel):
    reason: str


def _summary(
    result: ScoreResult, requirements: Sequence[Requirement], matches: Sequence[Match]
) -> str:
    by_id = {r.id: r for r in requirements}
    lines = [f"Score: {result.score}/10"]
    for label in ("matched", "partial", "missing"):
        items = [
            f"{by_id[m.requirement_id].text} ({by_id[m.requirement_id].type})"
            for m in matches
            if m.status == label and m.requirement_id in result.counted_ids
        ]
        lines.append(f"{label.capitalize()}: " + ("; ".join(items) if items else "none"))
    return "\n".join(lines)


def fallback_reason(
    result: ScoreResult, requirements: Sequence[Requirement], matches: Sequence[Match]
) -> str:
    counted = set(result.counted_ids)
    got = sum(1 for m in matches if m.requirement_id in counted and m.status == "matched")
    return f"You match {got} of {len(counted)} requirements."


async def score_reason(
    llm: LLMClient,
    result: ScoreResult,
    requirements: Sequence[Requirement],
    matches: Sequence[Match],
) -> str:
    """One line explaining the score, written by the model from the match summary.
    Falls back to a plain sentence if the model fails."""
    if result.score is None:
        return result.reason or NO_REQUIREMENTS_REASON
    summary = _summary(result, requirements, matches)
    messages = build_messages("score_reason", {"match_summary": summary})
    try:
        reply = await llm.chat("score_reason", messages, ReasonReply, 0.2, max_output_tokens=128)
    except LLMError:
        log.warning("score reason fell back to template")
        return fallback_reason(result, requirements, matches)
    assert isinstance(reply, ReasonReply)
    line = " ".join(reply.reason.split())
    return line or fallback_reason(result, requirements, matches)
