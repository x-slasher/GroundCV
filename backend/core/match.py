"""Match requirements to facts (PLAN 4.3, Stage 2 item 7).

Order of decisions, cheapest first, all decided in code:
1. Skill requirements: exact or synonym match against skill lists and CV lines -> matched,
   no model call.
2. Years requirements: role dates in code (R22).
3. Everything else: hybrid retrieval (BM25 + embeddings, fused with RRF), the top 10 scored
   by the reranker. Above `rerank_high` matched, below `rerank_low` missing, in between the
   model judges in batches of at most 8. Without a reranker every remaining item is judged.
4. A judged status other than missing needs valid fact ids from the candidates shown;
   otherwise it becomes missing.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import BaseModel

from core import tracing
from core.aio import together
from core.budget import estimate_messages, estimate_tokens
from core.config import Settings, get_settings
from core.keys import skill_key
from core.llm import LLMClient, build_messages, load_prompt
from core.retrieval.bm25 import BM25Index
from core.retrieval.dense import DenseIndex, EmbeddingCache
from core.retrieval.fusion import rrf
from core.retrieval.rerank import TOP_N, Reranker, decide, rerank_top
from core.schemas import Fact, FactBank, Match, Requirement
from core.synonyms import find_terms, is_known, mentions
from core.years import evaluate_years

log = logging.getLogger(__name__)

JUDGE_BATCH_MAX = 8
JUDGE_CANDIDATES = 5
JUDGE_OUTPUT_TOKENS = 1024
EVIDENCE_WORDS = 12
# Fact kinds searched per requirement category.
POOLS = {
    "education": ("education", "certification", "summary", "other"),
    "location": ("contact", "summary", "other", "role"),
    "language": ("other", "summary", "skill", "contact", "bullet"),
}


@dataclass
class MatchConfig:
    use_bm25: bool = True
    use_dense: bool = True
    reranker: Reranker | None = None
    rerank_low: float = 0.30
    rerank_high: float = 0.70
    top_n: int = TOP_N
    judge_candidates: int = JUDGE_CANDIDATES
    judge_batch: int = JUDGE_BATCH_MAX
    today: date = field(default_factory=date.today)

    @classmethod
    def from_settings(cls, settings: Settings, reranker: Reranker | None) -> MatchConfig:
        return cls(
            reranker=reranker,
            rerank_low=settings.rerank_low,
            rerank_high=settings.rerank_high,
        )


@dataclass
class MatchRun:
    matches: list[Match]
    judge_calls: int = 0
    judged_ids: list[str] = field(default_factory=list)
    candidates: dict[str, list[str]] = field(default_factory=dict)  # requirement -> ranked ids
    rerank_scores: dict[str, float] = field(default_factory=dict)


class JudgeItem(BaseModel):
    requirement_id: str
    status: Literal["matched", "partial", "missing"]
    fact_ids: list[str]
    note: str = ""


class JudgeReply(BaseModel):
    results: list[JudgeItem]


def excerpt(text: str, words: int = EVIDENCE_WORDS) -> str:
    """The first `words` words of a CV line, with "..." when cut."""
    parts = text.split()
    if len(parts) <= words:
        return " ".join(parts)
    return " ".join(parts[:words]).rstrip(",;:") + "..."


# ---------------------------------------------------------------------------
# Exact and synonym matches


def _alternatives(text: str) -> list[str]:
    """A requirement like "Python or Go" is met by either alternative."""
    parts = re.split(r"\s+or\s+", text)
    return [p.strip() for p in parts if p.strip()] if len(parts) > 1 else [text]


def exact_match(requirement: Requirement, bank: FactBank) -> Match | None:
    """Matched without any model call when a skill list item has the same key, or a CV line
    names the skill (synonyms allowed). Only for skill requirements."""
    if requirement.category != "skill":
        return None
    for alternative in _alternatives(requirement.text):
        key = skill_key(alternative)
        if not key or not (is_known(key) or len(key.split()) <= 3):
            continue
        for fact in bank.by_kind("skill"):
            if skill_key(fact.text) == key:
                return _found(requirement, fact, "exact")
        terms = find_terms(alternative, in_list=True)
        if is_known(key):
            term: str | None = key
        elif len(terms) == 1:
            term = next(iter(terms))
        else:
            term = key if len(key.split()) <= 2 else None
        if term is None:
            continue
        for fact in bank.facts:
            if fact.kind in ("contact",):
                continue
            if mentions(fact.text, term, in_list=fact.kind == "skill"):
                return _found(requirement, fact, "synonym")
    return None


def _found(requirement: Requirement, fact: Fact, method: str) -> Match:
    return Match(
        requirement_id=requirement.id,
        status="matched",
        fact_ids=[fact.id],
        evidence=excerpt(fact.text),
        method=method,
    )


# ---------------------------------------------------------------------------
# Retrieval


class Retriever:
    """BM25 and dense rankings over one fact bank, fused with RRF."""

    def __init__(
        self, bank: FactBank, llm: LLMClient, cache: EmbeddingCache, config: MatchConfig
    ) -> None:
        self.bank = bank
        self.llm = llm
        self.config = config
        self.facts = [f for f in bank.facts if f.text]
        self.bm25 = BM25Index(self.facts) if config.use_bm25 else None
        self.dense = DenseIndex(self.facts, cache) if config.use_dense else None

    @tracing.traced("retrieval.prepare")
    async def prepare(self) -> Retriever:
        if self.dense is not None:
            await self.dense.build(self.llm)
        return self

    @tracing.traced("retrieval.rank")
    async def fused(self, requirement: Requirement) -> list[str]:
        pool = POOLS.get(requirement.category)
        allowed = {f.id for f in self.facts if pool is None or f.kind in pool}
        rankings: list[list[str]] = []
        if self.bm25 is not None:
            rankings.append([fid for fid, _ in self.bm25.rank(requirement.text) if fid in allowed])
        if self.dense is not None:
            ranked = await self.dense.rank(self.llm, requirement.text)
            rankings.append([fid for fid, _ in ranked if fid in allowed])
        return [fid for fid, _ in rrf(rankings)]

    def text(self, fact_id: str) -> str:
        fact = self.bank.get(fact_id)
        return fact.text if fact else ""


# ---------------------------------------------------------------------------
# Judge


def _judge_room(settings: Settings) -> int:
    overhead = estimate_messages(
        [{"role": "system", "content": load_prompt("match_judge")}, {"role": "user"}],
        settings.chars_per_token,
    )
    return settings.num_ctx - JUDGE_OUTPUT_TOKENS - overhead - 32


def _render_batch(
    items: Sequence[tuple[Requirement, list[str]]], bank: FactBank
) -> tuple[str, str]:
    requirements = "\n".join(f"{r.id} ({r.type}): {r.text}" for r, _ in items)
    lines: list[str] = []
    for requirement, ids in items:
        lines.append(f"Candidates for {requirement.id}:")
        for fid in ids:
            fact = bank.get(fid)
            if fact is not None:
                lines.append(f"{fid}: {fact.text}")
    return requirements, "\n".join(lines)


def _batches(
    items: Sequence[tuple[Requirement, list[str]]],
    bank: FactBank,
    settings: Settings,
    batch_max: int,
) -> list[list[tuple[Requirement, list[str]]]]:
    """Groups of at most `batch_max` items whose prompt fits the context window."""
    room = _judge_room(settings)
    out: list[list[tuple[Requirement, list[str]]]] = []
    current: list[tuple[Requirement, list[str]]] = []
    for item in items:
        trial = [*current, item]
        reqs, cands = _render_batch(trial, bank)
        size = estimate_tokens(reqs + cands, settings.chars_per_token) + 16
        if current and (len(trial) > batch_max or size > room):
            out.append(current)
            current = [item]
        else:
            current = trial
    if current:
        out.append(current)
    return out


@tracing.traced("judge")
async def judge(
    items: Sequence[tuple[Requirement, list[str]]],
    bank: FactBank,
    llm: LLMClient,
    settings: Settings,
    batch_max: int = JUDGE_BATCH_MAX,
) -> tuple[dict[str, Match], int]:
    """Ask the model about each (requirement, candidate ids). Returns matches and call count."""
    results: dict[str, Match] = {}
    batches = _batches(items, bank, settings, batch_max)

    async def ask(batch: list[tuple[Requirement, list[str]]]) -> JudgeReply:
        requirements, candidates = _render_batch(batch, bank)
        messages = build_messages(
            "match_judge", {"requirements": requirements, "cv_text": candidates}
        )
        reply = await llm.chat(
            "match_judge", messages, JudgeReply, 0.1, max_output_tokens=JUDGE_OUTPUT_TOKENS
        )
        assert isinstance(reply, JudgeReply)
        return reply

    # Stage 11: the batches are independent; replies are applied in batch order
    replies = await together([ask(batch) for batch in batches])
    calls = len(batches)
    for batch, reply in zip(batches, replies, strict=True):
        by_id = {item.requirement_id.strip(): item for item in reply.results}
        for requirement, shown in batch:
            results[requirement.id] = validate_judgement(requirement, shown, by_id, bank)
    return results, calls


def validate_judgement(
    requirement: Requirement,
    shown: Sequence[str],
    replies: dict[str, JudgeItem],
    bank: FactBank,
) -> Match:
    """A status other than missing must cite fact ids that were shown for this requirement."""
    item = replies.get(requirement.id)
    if item is None:
        return Match(requirement_id=requirement.id, status="missing", method="judge")
    valid = [fid.strip() for fid in item.fact_ids if fid.strip() in shown]
    status = item.status
    if status != "missing" and not valid:
        log.info("judge reply without valid citation requirement=%s", requirement.id)
        status = "missing"
    first = bank.get(valid[0]) if valid else None
    return Match(
        requirement_id=requirement.id,
        status=status,
        fact_ids=valid if status != "missing" else [],
        evidence=excerpt(first.text) if first and status != "missing" else "",
        note=" ".join(item.note.split()) if status == "partial" else "",
        method="judge",
    )


# ---------------------------------------------------------------------------
# Main entry


@tracing.traced("match")
async def match_requirements(
    requirements: Sequence[Requirement],
    bank: FactBank,
    llm: LLMClient,
    config: MatchConfig | None = None,
    settings: Settings | None = None,
    cache: EmbeddingCache | None = None,
) -> MatchRun:
    settings = settings or get_settings()
    config = config or MatchConfig.from_settings(settings, None)
    cache = cache or EmbeddingCache()
    decided: dict[str, Match] = {}
    to_judge: list[tuple[Requirement, list[str]]] = []
    run = MatchRun(matches=[])
    retriever = await Retriever(bank, llm, cache, config).prepare()

    for requirement in requirements:
        ranked = await retriever.fused(requirement)
        run.candidates[requirement.id] = ranked[: config.top_n]
        found = exact_match(requirement, bank)
        if found is None and requirement.category == "experience_years":
            found = evaluate_years(requirement, bank, config.today)
        if found is not None:
            decided[requirement.id] = found
            continue
        if not ranked:
            decided[requirement.id] = Match(
                requirement_id=requirement.id, status="missing", method="none"
            )
            continue
        if config.reranker is not None:
            head = [(fid, retriever.text(fid)) for fid in ranked]
            scored = rerank_top(config.reranker, requirement.text, head, config.top_n)
            run.candidates[requirement.id] = [fid for fid, _ in scored]
            best_id, best = scored[0]
            run.rerank_scores[requirement.id] = best
            verdict = decide(best, config.rerank_low, config.rerank_high)
            if verdict == "matched":
                decided[requirement.id] = _found(requirement, bank.get(best_id), "rerank")  # type: ignore[arg-type]
                continue
            if verdict == "missing":
                decided[requirement.id] = Match(
                    requirement_id=requirement.id, status="missing", method="rerank"
                )
                continue
            shown = [fid for fid, _ in scored[: config.judge_candidates]]
        else:
            shown = ranked[: config.judge_candidates]
        to_judge.append((requirement, shown))

    if to_judge:
        judged, calls = await judge(to_judge, bank, llm, settings, config.judge_batch)
        decided.update(judged)
        run.judge_calls = calls
        run.judged_ids = [r.id for r, _ in to_judge]
    run.matches = [decided[r.id] for r in requirements]
    log.info(
        "match requirements=%d judged=%d judge_calls=%d",
        len(requirements),
        len(run.judged_ids),
        run.judge_calls,
    )
    return run
