"""Wording the model writes (PLAN 4.7 step 2, R8): only an existing summary section.

Synonym swaps are code (core/plan_edits.py). Inserts and corrections use the approved text
unchanged. A CV without a summary gets none (hard rule 10). The summary uses only CV facts,
which are cited by id and checked by the verifier.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel

from core.llm import LLMClient, LLMError, build_messages
from core.retrieval.select import fact_line, pick_facts
from core.schemas import Fact, FactBank, Requirement

log = logging.getLogger(__name__)

SUMMARY_OUTPUT_TOKENS = 400
# A rewrite this much shorter than the summary has dropped what the CV said (owner's real-CV
# check, 2026-12-22: half the words, the years and the numbers gone). Asked again once, then
# the summary is left as it is.
MIN_LENGTH_SHARE = 0.7
# The facts most relevant to the job terms, up to this many tokens (about the old 25 facts).
CV_TEXT_MAX_TOKENS = 800


class SummaryReply(BaseModel):
    text: str
    fact_ids: list[str]


def summary_fact(bank: FactBank) -> Fact | None:
    """The longest summary paragraph from the CV, if the CV has a summary section."""
    summaries = [f for f in bank.by_kind("summary") if f.source == "cv" and f.address]
    return max(summaries, key=lambda f: len(f.text)) if summaries else None


async def rewrite_summary(
    bank: FactBank,
    requirements: Sequence[Requirement],
    llm: LLMClient,
    problems: str = "",
) -> tuple[Fact, str, list[str]] | None:
    """(summary fact, new text, cited fact ids), or None when there is no summary."""
    current = summary_fact(bank)
    if current is None:
        return None
    job_terms = ", ".join(r.text for r in requirements if r.category in ("skill", "soft"))
    candidates = [f for f in bank.facts if f.kind in ("role", "bullet", "skill", "education")]
    query = " ".join(r.text for r in requirements)
    facts = pick_facts(candidates, query, CV_TEXT_MAX_TOKENS)
    if len(facts) < len(candidates):
        log.info("summary facts kept=%d of %d (token budget)", len(facts), len(candidates))
    variables = {
        "summary": current.text,
        "cv_text": "\n".join(fact_line(f) for f in facts),
        "job_terms": job_terms,
    }
    wanted = len(current.text.split())
    reply = None
    for _ in range(2):
        if problems:
            variables["problems"] = problems
        try:
            reply = await llm.chat(
                "rewrite_summary",
                build_messages("rewrite_summary", variables),
                SummaryReply,
                0.5,
                max_output_tokens=SUMMARY_OUTPUT_TOKENS,
            )
        except LLMError:
            return None
        assert isinstance(reply, SummaryReply)
        got = len(reply.text.split())
        if got >= MIN_LENGTH_SHARE * wanted:
            break
        log.info("summary too short words=%d of %d", got, wanted)
        problems = (
            f"too short: {got} words, the current summary has {wanted}. Keep its years, "
            "numbers and the points that fit the job"
        )
    else:
        return None  # the summary stays as the CV has it
    assert isinstance(reply, SummaryReply)
    valid = {f.id for f in facts} | {current.id}
    cited = [fid for fid in reply.fact_ids if fid in valid]
    return current, " ".join(reply.text.split()), cited or [current.id]
