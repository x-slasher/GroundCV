"""Match requirements to facts (PLAN 4.3, Stage 2 item 7).

Order of decisions, cheapest first, all decided in code:
1. Skill requirements: exact or synonym match against skill lists and CV lines -> matched,
   no model call. A kind of skill ("relational databases") is met by a member (PostgreSQL).
2. Years requirements: role dates in code (R22).
3. Everything else: hybrid retrieval (BM25 + embeddings, fused with RRF), the top 10 scored
   by the reranker. Above `rerank_high` matched, below `rerank_low` missing, in between the
   model judges in batches of at most 8. Without a reranker every remaining item is judged.
   With `judge_described`, an item below `rerank_low` that describes something instead of
   naming a tool is judged too: the reranker compares wording and misses those (Stage 13).
   A line with a sign of the area asked for ("Celery" for concurrency) is shown first.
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
from core.keys import VENDOR_PREFIXES, skill_key
from core.llm import READING_TEMPERATURE, LLMClient, build_messages, load_prompt
from core.qualities import is_quality
from core.retrieval.bm25 import BM25Index
from core.retrieval.dense import DenseIndex, EmbeddingCache
from core.retrieval.fusion import rrf
from core.retrieval.rerank import TOP_N, Reranker, decide, rerank_top
from core.schemas import Fact, FactBank, Match, Requirement
from core.skill_kinds import CONCEPTS, core_words, kind_fact, kind_of, names_something
from core.skill_signs import Area, areas_asked, only_indirect, sign_at, sign_lines
from core.synonyms import canonical, find_terms, is_known, mentions, variants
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
    judge_described: bool = False  # on in the app (`from_settings`), Stage 13
    today: date = field(default_factory=date.today)

    @classmethod
    def from_settings(cls, settings: Settings, reranker: Reranker | None) -> MatchConfig:
        return cls(
            reranker=reranker,
            rerank_low=settings.rerank_low,
            rerank_high=settings.rerank_high,
            judge_described=settings.judge_described,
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


def excerpt(text: str, words: int = EVIDENCE_WORDS, around: int | None = None) -> str:
    """At most `words` words of a CV line, with "..." where it is cut: the start, or the part
    around the character position `around`."""
    parts = text.split()
    if len(parts) <= words:
        return " ".join(parts)
    at = len(text[: around or 0].split())
    if at < words - 1:
        start = 0
    else:
        ends = [i for i in range(at) if parts[i].endswith((".", ";"))]
        start = ends[-1] + 1 if ends else 0
        if at - start >= words - 1:  # a long sentence: from the last comma before the word
            commas = [i for i in range(max(start, at - words // 2), at) if parts[i].endswith(",")]
            start = commas[-1] + 1 if commas else at - words // 2
    cut = parts[start : start + words]
    full = [i for i, w in enumerate(cut) if w.endswith(".") and start + i >= at]
    if full:
        cut = cut[: full[0] + 1]
    whole = cut[-1].endswith(".") or start + len(cut) == len(parts)
    inside = start > 0 and not parts[start - 1].endswith((".", ";"))
    return ("..." if inside else "") + " ".join(cut).rstrip(",;:") + ("" if whole else "...")


def _quote(requirement: Requirement, fact: Fact) -> str:
    """The part of the line that shows the requirement: a sign of its area, or the skill."""
    at = sign_at(fact.text, areas_asked(requirement.text))
    if at is None:
        names = {requirement.text}.union(
            *(variants(t) | {t} for t in find_terms(requirement.text, in_list=True))
        )
        spots = [
            m.start()
            for name in names
            if (m := re.search(rf"(?<![\w+#]){re.escape(name)}(?![\w+#])", fact.text, re.I))
        ]
        at = min(spots, default=None)
    return excerpt(fact.text, around=at)


# ---------------------------------------------------------------------------
# Exact and synonym matches


# "One or more", "one or two" and "or better" count or compare; they list no alternatives.
_OR = re.compile(r"\s*,?\s+or\s+(?!(?:more|several|two|better|higher|above)\b)", re.I)

MAX_ALTERNATIVES = 50  # each one is looked for in every CV line


def alternatives(text: str) -> list[str]:
    """A requirement like "Python or Go" is met by either alternative, and "Python, Go or
    Java" by any of the three when the list holds known skills only. A part that names
    nothing by itself ("or similar technologies") is left out."""
    parts = _OR.split(text)[:MAX_ALTERNATIVES]
    if len(parts) == 1:
        return [text]
    listed = [p for part in parts[:-1] for p in re.split(r"\s*,\s*", part)]
    if all(is_known(skill_key(p)) and " and " not in p for p in listed):
        parts = [*listed, parts[-1]]
    return [p.strip() for p in parts if names_something(p)][:MAX_ALTERNATIVES]


def _asks_more(text: str) -> tuple[Area, ...]:
    """The areas asked for next to a named tool: leadership in "leading a team the Agile
    way". The tool alone does not show those."""
    terms = find_terms(text, in_list=True) - CONCEPTS
    if not terms:
        return ()
    rest = text
    for name in sorted({v for t in terms for v in variants(t) | {t}}, key=len, reverse=True):
        rest = re.sub(rf"(?<![\w+#]){re.escape(name)}(?![\w+#])", " ", rest, flags=re.I)
    return areas_asked(rest)


def tool_match(requirement: Requirement, bank: FactBank) -> Match | None:
    """Partial when the CV names the tool of a larger ask and nothing shows the rest. Not for
    leadership: a way of working says nothing about leading people."""
    areas = _asks_more(requirement.text)
    if not areas or any(a.shown for a in areas) or requirement.category != "skill":
        return None
    for term in sorted(find_terms(requirement.text, in_list=True) - CONCEPTS):
        single = requirement.model_copy(update={"text": term})
        found = exact_match(single, bank)
        if found is not None:
            note = "Your CV shows the tool, but not the rest of this."
            return found.model_copy(update={"status": "partial", "note": note})
    return None


def _all_names(text: str) -> bool:
    """ "Salesloft or Outreach", not "Billing or payment systems", where only the first word of
    the phrase has a capital."""
    parts = [p.strip() for p in _OR.split(text)]
    return len(parts) > 1 and all(p[:1].isupper() for p in parts)


def _product(text: str, term: str) -> str:
    """The term as written in the requirement when it is one word with a capital, else ""."""
    name = re.search(rf"\b{re.escape(term)}\b", text, re.I)
    return name[0] if name and " " not in term and name[0][:1].isupper() else ""


def _other_sense(name: str, fact: Fact) -> bool:
    """A product no word list has, written with a capital in "Salesloft or Outreach", is not
    the everyday word in "the outreach playbook"."""
    return re.search(rf"(?<=\S )(?<![.!?] ){re.escape(name)}\b", fact.text) is None


def exact_match(requirement: Requirement, bank: FactBank) -> Match | None:
    """Matched without any model call when a skill list item has the same key, or a CV line
    names the skill (synonyms allowed). Only for skill requirements."""
    if requirement.category != "skill":
        return None
    all_names = _all_names(requirement.text)
    for alternative in alternatives(requirement.text):
        key = skill_key(alternative)
        if not key or not (is_known(key) or len(key.split()) <= 3):
            continue
        if not requirement.listed and _asks_more(alternative):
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
        product = _product(requirement.text, term) if all_names and not is_known(term) else ""
        for fact in bank.facts:
            if fact.kind in ("contact",):
                continue
            if product and fact.kind != "skill" and _other_sense(product, fact):
                continue
            if mentions(fact.text, term, in_list=fact.kind == "skill"):
                return _found(requirement, fact, "synonym")
    return None


def list_match(requirement: Requirement, bank: FactBank) -> Match | None:
    """ "Tools such as A, B and C": matched when the CV shows at least half of the names,
    partial when it shows fewer. None when it shows none, or when nothing is listed."""
    found: dict[str, Match] = {}
    for name in requirement.listed:
        single = requirement.model_copy(update={"text": name, "category": "skill", "listed": []})
        match = exact_match(single, bank) or kind_match(single, bank)
        if match is not None:
            found[name] = match
    if not found:
        return None
    ids = list(dict.fromkeys(fid for m in found.values() for fid in m.fact_ids))
    missing = [n for n in requirement.listed if n not in found]
    enough = len(found) * 2 >= len(requirement.listed)
    note = f"Your CV shows {_spoken([*found], 'and')}, not {_spoken(missing, 'or')}."
    return Match(
        requirement_id=requirement.id,
        status="matched" if enough else "partial",
        fact_ids=ids,
        evidence=next(iter(found.values())).evidence,
        note="" if enough else note,
        method="list",
        shown=[*found],
    )


def _spoken(names: Sequence[str], word: str) -> str:
    return f"{', '.join(names[:-1])} {word} {names[-1]}" if len(names) > 1 else "".join(names)


def kind_match(requirement: Requirement, bank: FactBank) -> Match | None:
    """Matched when the requirement asks for a kind of skill and the CV names a member."""
    if requirement.category != "skill":
        return None
    for alternative in alternatives(requirement.text):
        fact = kind_fact(alternative, bank)
        if fact is not None:
            return _found(requirement, fact, "kind")
    return None


def describes_something(requirement: Requirement) -> bool:
    """True for "understanding of concurrency", False for a named tool ("Kafka", "Terraform in
    production") and for personal qualities. A line can show the first in other words; a tool
    that is not named in the CV is missing."""
    if requirement.category not in ("skill", "soft") or is_quality(requirement):
        return False
    text = requirement.text
    if find_terms(text, in_list=True) - CONCEPTS or text.lower().startswith(VENDOR_PREFIXES):
        return False  # "Kafka", "Adobe Photoshop"
    if kind_of(text) is not None:
        return False  # the CV names no member: `kind_match` already looked
    parts = alternatives(text)
    if len(parts) > 1 and all(find_terms(p, in_list=True) or kind_of(p) for p in parts):
        return False  # "LlamaIndex or other AI frameworks": a tool or a kind, each looked for
    return len(text.split()) > 1 and bool(core_words(text))


_DEGREE = re.compile(
    r"\b(?:computer (?:science|engineering)|software engineering|informatics|computing)\b", re.I
)
_DEGREE_NOTE = "Your degree covers this, but your CV doesn't show where you used it."


def degree_match(requirement: Requirement, bank: FactBank) -> Match | None:
    """Data structures and algorithms are the core of a computing degree: partial when the CV
    names one and no line shows them. The question about the item is still asked."""
    if "data structures and algorithms" not in {a.name for a in areas_asked(requirement.text)}:
        return None
    for fact in bank.by_kind("education"):
        if _DEGREE.search(fact.text):
            found = _found(requirement, fact, "degree")
            return found.model_copy(update={"status": "partial", "note": _DEGREE_NOTE})
    return None


# An address does not show that someone may work there.
_PERMISSION = re.compile(
    r"\b(?:right to work|permit|visa|authori[sz]\w*|citizen\w*|sponsor\w*)\b", re.I
)


def location_match(requirement: Requirement, bank: FactBank) -> Match | None:
    """Matched when the CV's address names the place asked for. The city is enough; a country
    or region only when the job names no other place. Only the place is quoted."""
    text = requirement.text
    if requirement.category != "location" or _PERMISSION.search(text):
        return None
    for fact in bank.by_kind("contact"):
        for place in (p.strip() for p in re.split(r"[|•·\n\t]", fact.text)):
            if not place or re.search(r"[@\d]", place):
                continue
            city, *wider = [p.strip() for p in place.split(",") if p.strip()]
            asked = [p for p in (city, *wider) if _names_place(text, p)]
            others = re.findall(r"(?<=\s)[A-Z]\w+", _without(text, asked))
            if city in asked or (asked and not others):
                return _found(requirement, fact, "location").model_copy(update={"evidence": place})
    return None


def _names_place(text: str, place: str) -> bool:
    before = r"(?:^|[:,]\s*|\b(?:in|at|near|from|around|within)\s+(?:the\s+)?)"
    return re.search(before + re.escape(place) + r"(?!\w)", text) is not None


def _without(text: str, places: Sequence[str]) -> str:
    for place in places:
        text = text.replace(place, "")
    return text


def _found(requirement: Requirement, fact: Fact, method: str) -> Match:
    return Match(
        requirement_id=requirement.id,
        status="matched",
        fact_ids=[fact.id],
        evidence=_quote(requirement, fact),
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
    # Duties go by themselves: next to them the model judged unrelated requirements differently
    # (non-tech labels 0.957 -> 0.946, 2026-12-23).
    asked = [i for i in items if not i[0].duty]
    duties = [i for i in items if i[0].duty]
    batches = [b for part in (asked, duties) for b in _batches(part, bank, settings, batch_max)]

    async def ask(batch: list[tuple[Requirement, list[str]]]) -> JudgeReply:
        requirements, candidates = _render_batch(batch, bank)
        messages = build_messages(
            "match_judge", {"requirements": requirements, "cv_text": candidates}
        )
        reply = await llm.chat(
            "match_judge",
            messages,
            JudgeReply,
            READING_TEMPERATURE,
            max_output_tokens=JUDGE_OUTPUT_TOKENS,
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


# The prompt says related work is missing; the model still calls it partial and says so.
_ONLY_RELATED = re.compile(r"\brelated to\b", re.I)


_INDIRECT_NOTE = "Your CV hints at this, but doesn't say it directly."


def validate_judgement(
    requirement: Requirement,
    shown: Sequence[str],
    replies: dict[str, JudgeItem],
    bank: FactBank,
) -> Match:
    """A status other than missing must cite fact ids that were shown for this requirement.
    A partial whose own note says the line is only "related to" it is missing (Stage 13)."""
    item = replies.get(requirement.id)
    if item is None:
        return Match(requirement_id=requirement.id, status="missing", method="judge")
    valid = [fid.strip() for fid in item.fact_ids if fid.strip() in shown]
    status = item.status
    if status != "missing" and not valid:
        log.info("judge reply without valid citation requirement=%s", requirement.id)
        status = "missing"
    if status == "partial" and _ONLY_RELATED.search(item.note):
        status = "missing"
    cited = [f for f in map(bank.get, valid) if f is not None]
    note = item.note
    lines = [f for f in map(bank.get, shown) if f is not None]
    # Quote a line with a sign of the area, and the summary only when nothing else is cited.
    areas = areas_asked(requirement.text)
    if status == "matched" and only_indirect(requirement.text, cited, lines):
        status, note = "partial", _INDIRECT_NOTE
        if not any(sign_at(f.text, areas) is not None for f in cited):
            cited = [*(f for f in lines if sign_at(f.text, areas) is not None)][:1] + cited
            valid = [f.id for f in cited]
    first = min(
        cited, key=lambda f: (f.kind == "summary", sign_at(f.text, areas) is None), default=None
    )
    return Match(
        requirement_id=requirement.id,
        status=status,
        fact_ids=valid if status != "missing" else [],
        evidence=_quote(requirement, first) if first and status != "missing" else "",
        note=" ".join(note.split()) if status == "partial" else "",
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
        found = (
            list_match(requirement, bank)
            or exact_match(requirement, bank)
            or kind_match(requirement, bank)
            or location_match(requirement, bank)
        )
        if found is None and requirement.category == "experience_years":
            found = evaluate_years(requirement, bank, config.today)
        if found is not None:
            decided[requirement.id] = found
            continue
        # "Linux" by itself names a tool: signs are not enough to guess it.
        named = is_known(requirement.text) and canonical(requirement.text) not in CONCEPTS
        signs = sign_lines(requirement.text, bank) if config.judge_described and not named else []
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
            if verdict == "missing" and not (
                signs or (config.judge_described and describes_something(requirement))
            ):
                decided[requirement.id] = Match(
                    requirement_id=requirement.id, status="missing", method="rerank"
                )
                continue
            shown = [fid for fid, _ in scored[: config.judge_candidates]]
        else:
            shown = ranked[: config.judge_candidates]
        shown = [*signs, *(fid for fid in shown if fid not in signs)][: max(len(shown), len(signs))]
        to_judge.append((requirement, shown))

    if to_judge:
        judged, calls = await judge(to_judge, bank, llm, settings, config.judge_batch)
        decided.update(judged)
        run.judge_calls = calls
        run.judged_ids = [r.id for r, _ in to_judge]
    if config.judge_described:
        for requirement in requirements:
            if decided[requirement.id].status == "missing":
                half = degree_match(requirement, bank) or tool_match(requirement, bank)
                decided[requirement.id] = half or decided[requirement.id]
    run.matches = [decided[r.id] for r in requirements]
    log.info(
        "match requirements=%d judged=%d judge_calls=%d",
        len(requirements),
        len(run.judged_ids),
        run.judge_calls,
    )
    return run
