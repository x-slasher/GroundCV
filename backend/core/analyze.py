"""Analysis: CV + JD -> results view (PLAN 4.2 to 4.4). Used by the CLI and the evaluator.

Steps: check the JD, ingest the CV (on a copy in a work folder), extract facts, parse the
JD, match, score, write the one-line reason, build the results view.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from core.aio import both
from core.config import Settings, get_settings
from core.extract import extract_facts
from core.ingest.pipeline import IngestResult, ingest
from core.jd import JDCheck, check, is_url_only, parse, sanitise
from core.llm import LLMClient
from core.match import MatchConfig, MatchRun, match_requirements
from core.results import build_view
from core.retrieval.dense import EmbeddingCache
from core.retrieval.rerank import Reranker, load_reranker
from core.schemas import FactBank, Match, Requirement, ResultsView, ScoreResult
from core.score import compute_score, score_reason

log = logging.getLogger(__name__)

CHECK_MESSAGES = {
    "url_only": "That looks like a link. Please paste the text of the job post instead.",
    "too_short": "That job post looks short. Please paste the full job description.",
    "not_english": "GroundCV supports job posts in English only for now.",
}


@dataclass
class Analysis:
    check: JDCheck
    requirements: list[Requirement] = field(default_factory=list)
    bank: FactBank = field(default_factory=FactBank)
    run: MatchRun | None = None
    score: ScoreResult | None = None
    view: ResultsView | None = None
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.check.status == "ok"


def check_message(result: JDCheck) -> str:
    if result.status == "multiple_jobs":
        return "This paste holds several jobs: " + "; ".join(result.titles) + ". Which one?"
    return CHECK_MESSAGES.get(result.status, "")


def ingest_notes(result: IngestResult | None) -> list[str]:
    notes: list[str] = []
    if result is None:
        return notes
    if result.had_tracked_changes:
        notes.append("Your CV had tracked changes; I read it as if they were accepted.")
    if result.hidden_chars:
        notes.append(f"I ignored {result.hidden_chars} characters of hidden text in your CV.")
    return notes


async def read_jd(
    jd_text: str,
    llm: LLMClient,
    settings: Settings | None = None,
    cache: EmbeddingCache | None = None,
) -> tuple[JDCheck, list[Requirement]]:
    """The JD check, then (only if it passes) the parsed requirements. A JD that fails the
    check is never parsed. Used by the analyze tool to run beside CV extraction (Stage 11)."""
    settings = settings or get_settings()
    jd = sanitise(jd_text)
    if is_url_only(jd):
        return JDCheck("url_only"), []
    result = await check(jd, llm, settings)
    if result.status != "ok":
        return result, []
    return result, await parse(jd, llm, settings, cache)


def load_configured_reranker(settings: Settings) -> Reranker | None:
    """The configured reranker, or None when it is switched off or not installed."""
    if not settings.reranker:
        return None
    from core.models.loader import ModelMissing

    try:
        return load_reranker(settings.reranker)
    except ModelMissing as exc:
        log.warning("reranker unavailable, judging every item instead: %s", type(exc).__name__)
        return None


async def analyze(
    cv: Path | IngestResult,
    jd_text: str,
    llm: LLMClient,
    *,
    work_dir: Path | None = None,
    settings: Settings | None = None,
    config: MatchConfig | None = None,
    count_other: Mapping[str, bool] | None = None,
    count_ids: Collection[str] | None = None,
    cache: EmbeddingCache | None = None,
    bank: FactBank | None = None,
    requirements: list[Requirement] | None = None,
    today: date | None = None,
    with_reason: bool = True,
    matches: list[Match] | None = None,
    reasons: Mapping[float | None, str] | None = None,
) -> Analysis:
    """`requirements` and `matches`: from an earlier reading of the same post and CV, so no model
    reads them again. `reasons`: the reason written then, by the score it was written for."""
    settings = settings or get_settings()
    cache = cache or EmbeddingCache()
    timings: dict[str, float] = {}
    jd = sanitise(jd_text)
    if is_url_only(jd):
        return Analysis(check=JDCheck("url_only"))

    started = time.monotonic()
    if requirements is None:
        result = await check(jd, llm, settings)
        if result.status != "ok":
            return Analysis(check=result)
    else:
        result = JDCheck("ok")

    ingested: IngestResult | None = None
    if isinstance(cv, IngestResult):
        ingested = cv
    elif bank is None:
        if work_dir is None:
            raise ValueError("A work folder is needed to read the CV.")
        ingested = ingest(cv, work_dir, settings)

    async def facts() -> FactBank:
        if bank is not None:
            return bank
        assert ingested is not None
        t = time.monotonic()
        found = await extract_facts(ingested.region_map, llm, settings, today)
        timings["extract_s"] = time.monotonic() - t
        return found

    async def parsed() -> list[Requirement]:
        if requirements is not None:
            return requirements
        t = time.monotonic()
        found = await parse(jd, llm, settings, cache)
        timings["parse_s"] = time.monotonic() - t
        return found

    # Stage 11: CV extraction and JD parsing do not depend on each other
    bank, requirements = await both(facts(), parsed())
    timings.setdefault("parse_s", 0.0)

    if config is None:
        config = MatchConfig.from_settings(settings, load_configured_reranker(settings))
    if today is not None:
        config.today = today
    t = time.monotonic()
    if matches is not None:
        run = MatchRun(matches)
    else:
        run = await match_requirements(requirements, bank, llm, config, settings, cache)
    timings["match_s"] = time.monotonic() - t

    score = compute_score(requirements, run.matches, count_other, count_ids)
    if with_reason:
        t = time.monotonic()
        score.reason = (reasons or {}).get(score.score) or await score_reason(
            llm, score, requirements, run.matches
        )
        timings["reason_s"] = time.monotonic() - t
    view = build_view(
        requirements,
        run.matches,
        score,
        bank,
        count_other=count_other,
        count_ids=count_ids,
        notes=ingest_notes(ingested),
    )
    timings["total_s"] = time.monotonic() - started
    log.info(
        "analysis requirements=%d facts=%d score=%s seconds=%.1f",
        len(requirements),
        len(bank.facts),
        score.score,
        timings["total_s"],
    )
    return Analysis(result, requirements, bank, run, score, view, timings)
