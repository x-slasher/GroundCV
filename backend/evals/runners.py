"""Eval runners (PLAN 12.4): label agreement, retrieval recall@5 and timing.

Labels (tests/eval/labels/<jd>__<cv>.yaml) give the expected status per requirement phrase
and, for matched or partial items, CV text snippets that count as evidence (R23). Parsed
requirements are matched to labelled phrases with a normalised fuzzy match.

CV extraction and JD parsing run once and are shared by every match configuration, so an
ablation compares retrieval setups on identical inputs.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from core.config import Settings
from core.extract import extract_facts
from core.ingest.pipeline import ingest
from core.jd import check, parse, sanitise
from core.keys import skill_key
from core.llm import LLMClient, LLMSchemaError
from core.match import MatchConfig, MatchRun, Retriever, match_requirements
from core.retrieval.dense import EmbeddingCache
from core.retrieval.rerank import rerank_top
from core.schemas import FactBank, Requirement
from core.synonyms import STOPWORDS, tokens
from evals.metrics import ROOT

log = logging.getLogger(__name__)

EVAL_DIR = ROOT / "tests" / "eval"
EVAL_TODAY = date(2026, 11, 1)  # labels for years requirements assume this date
ALIGN_MIN = 0.6
RECALL_K = 5
EVAL_CVS = (
    "cv_single_column",
    "cv_layout_table",
    "cv_data_tables",
    "cv_textbox_sidebar",
    "cv_word_template_sdt",
)  # R66
# Non-tech set (owner's request after the real-CV report, 2026-11-29): its own job posts,
# labels and CVs, kept apart so the reviewed tech set and its baseline do not change.
NONTECH_DIR = EVAL_DIR / "nontech"
NONTECH_CVS = ("cv_teacher", "cv_sales", "cv_marketing", "cv_student")
# Job posts that describe skills instead of naming tools (Stage 13). Draft labels: no baseline
# until the owner's review.
DESCRIBED_DIR = EVAL_DIR / "described"
DESCRIBED_CVS = ("cv_single_column", "cv_textbox_sidebar")


# ---------------------------------------------------------------------------
# Labels


class LabelItem(BaseModel):
    phrase: str
    status: str
    evidence: list[str] = []


class LabelSet(BaseModel):
    jd: str
    cv: str
    items: list[LabelItem]


def load_labels(directory: Path) -> list[LabelSet]:
    out = []
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        out.append(LabelSet(jd=data["jd"], cv=data["cv"], items=data["items"]))
    return out


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS}


def similarity(phrase: str, requirement: str) -> float:
    """How well a parsed requirement matches a labelled phrase (0..1)."""
    a, b = " ".join(tokens(phrase)), " ".join(tokens(requirement))
    if not a or not b:
        return 0.0
    if a == b or skill_key(phrase) == skill_key(requirement):
        return 1.0
    ta, tb = _content_tokens(phrase), _content_tokens(requirement)
    containment = len(ta & tb) / len(ta) if ta else 0.0
    reverse = len(ta & tb) / len(tb) if tb else 0.0
    ratio = SequenceMatcher(None, a, b).ratio()
    return max(min(containment, reverse + 0.35) * 0.95, ratio)


def align(
    items: Sequence[LabelItem], requirements: Sequence[Requirement]
) -> dict[int, Requirement]:
    """One-to-one greedy alignment of label items to requirements by similarity."""
    pairs = sorted(
        (
            (similarity(item.phrase, r.text), i, j)
            for i, item in enumerate(items)
            for j, r in enumerate(requirements)
        ),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    used_items: set[int] = set()
    used_reqs: set[int] = set()
    out: dict[int, Requirement] = {}
    for score, i, j in pairs:
        if score < ALIGN_MIN:
            break
        if i in used_items or j in used_reqs:
            continue
        used_items.add(i)
        used_reqs.add(j)
        out[i] = requirements[j]
    return out


def evidence_ids(bank: FactBank, snippets: Sequence[str]) -> set[str]:
    """Facts whose text contains any snippet as whole words (normalised)."""
    wanted = [" " + " ".join(tokens(s)) + " " for s in snippets if tokens(s)]
    return {
        f.id for f in bank.facts if any(w in " " + " ".join(tokens(f.text)) + " " for w in wanted)
    }


# ---------------------------------------------------------------------------
# Timing wrapper


class TimedLLM:
    """Wraps an LLM client and keeps prompt-eval seconds per chat call (if the inner client
    reports them) and the count of schema failures."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.prompt_eval_s: list[float] = []
        self.schema_errors = 0
        self.embed_model = getattr(inner, "embed_model", "")

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Any = None,
        temperature: float = 0.1,
        **kwargs: Any,
    ) -> Any:
        try:
            result = await self.inner.chat(prompt_name, messages, schema, temperature, **kwargs)
        except LLMSchemaError:
            self.schema_errors += 1
            raise
        stats = getattr(self.inner, "last_stats", None)
        if stats is not None and getattr(stats, "prompt_eval_duration_s", 0):
            self.prompt_eval_s.append(stats.prompt_eval_duration_s)
        return result

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(texts)


# ---------------------------------------------------------------------------
# Results


@dataclass
class Row:
    phrase: str
    expected: str
    got: str  # status, or "unparsed" when no requirement matched the phrase
    requirement: str = ""
    method: str = ""
    recall_hit: bool | None = None
    requirement_id: str = ""


@dataclass
class PairResult:
    jd: str
    cv: str
    rows: list[Row] = field(default_factory=list)
    judge_calls: int = 0
    seconds: float = 0.0
    error: str = ""

    @property
    def agreed(self) -> int:
        return sum(1 for r in self.rows if r.expected == r.got)


@dataclass
class EvalReport:
    config: str
    pairs: list[PairResult] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    # requirement-level data for threshold tuning: (pair, requirement id) -> details
    judged: dict[tuple[str, str, str], dict] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "config": self.config,
            "metrics": self.metrics,
            "pairs": [
                {
                    "jd": p.jd,
                    "cv": p.cv,
                    "agreed": p.agreed,
                    "total": len(p.rows),
                    "judge_calls": p.judge_calls,
                    "seconds": round(p.seconds, 2),
                    "error": p.error,
                    "rows": [r.__dict__ for r in p.rows],
                }
                for p in self.pairs
            ],
        }


@dataclass
class Prepared:
    """Shared inputs: fact banks per CV, requirements per JD, and their timings."""

    banks: dict[str, FactBank] = field(default_factory=dict)
    requirements: dict[str, list[Requirement]] = field(default_factory=dict)
    jd_seconds: dict[str, float] = field(default_factory=dict)
    check_status: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


async def prepare(
    llm: LLMClient,
    settings: Settings,
    labels: Sequence[LabelSet],
    *,
    jds_dir: Path,
    fixtures_dir: Path,
    work_dir: Path,
    cache: EmbeddingCache,
    today: date = EVAL_TODAY,
    cv_paths: dict[str, Path] | None = None,
) -> Prepared:
    prepared = Prepared()
    for cv in sorted({s.cv for s in labels}):
        path = (cv_paths or {}).get(cv) or fixtures_dir / f"{cv}.docx"
        try:
            result = ingest(path, work_dir / cv, settings)
            prepared.banks[cv] = await extract_facts(result.region_map, llm, settings, today)
        except LLMSchemaError as exc:
            prepared.errors[cv] = f"schema error: {type(exc).__name__}"
    for jd in sorted({s.jd for s in labels}):
        text = sanitise((jds_dir / f"{jd}.txt").read_text(encoding="utf-8"))
        started = time.monotonic()
        try:
            prepared.check_status[jd] = (await check(text, llm, settings)).status
            prepared.requirements[jd] = await parse(text, llm, settings, cache)
        except LLMSchemaError as exc:
            prepared.errors[jd] = f"schema error: {type(exc).__name__}"
        prepared.jd_seconds[jd] = time.monotonic() - started
    return prepared


async def recall_hits(
    retriever: Retriever, config: MatchConfig, requirement: Requirement, wanted: set[str]
) -> bool:
    ranked = await retriever.fused(requirement)
    if config.reranker is not None:
        head = [(fid, retriever.text(fid)) for fid in ranked]
        ranked = [
            fid for fid, _ in rerank_top(config.reranker, requirement.text, head, config.top_n)
        ]
    return bool(set(ranked[:RECALL_K]) & wanted)


async def run_config(
    name: str,
    make_config: Callable[[], MatchConfig],
    llm: LLMClient,
    settings: Settings,
    labels: Sequence[LabelSet],
    prepared: Prepared,
    cache: EmbeddingCache,
    today: date = EVAL_TODAY,
) -> EvalReport:
    report = EvalReport(config=name)
    for label in labels:
        pair = PairResult(jd=label.jd, cv=label.cv)
        report.pairs.append(pair)
        bank = prepared.banks.get(label.cv)
        requirements = prepared.requirements.get(label.jd)
        if bank is None or requirements is None:
            pair.error = prepared.errors.get(label.cv) or prepared.errors.get(
                label.jd, "missing input"
            )
            pair.rows = [Row(i.phrase, i.status, "error") for i in label.items]
            continue
        config = make_config()
        config.today = today
        started = time.monotonic()
        try:
            run: MatchRun = await match_requirements(
                requirements, bank, llm, config, settings, cache
            )
        except LLMSchemaError as exc:
            pair.error = f"schema error: {type(exc).__name__}"
            pair.rows = [Row(i.phrase, i.status, "error") for i in label.items]
            continue
        pair.seconds = time.monotonic() - started + prepared.jd_seconds.get(label.jd, 0.0)
        pair.judge_calls = run.judge_calls
        aligned = align(label.items, requirements)
        by_id = {m.requirement_id: m for m in run.matches}
        retriever = await Retriever(bank, llm, cache, config).prepare()
        for index, item in enumerate(label.items):
            requirement = aligned.get(index)
            if requirement is None:
                pair.rows.append(Row(item.phrase, item.status, "unparsed"))
                continue
            match = by_id[requirement.id]
            row = Row(
                item.phrase,
                item.status,
                match.status,
                requirement.text,
                match.method,
                requirement_id=requirement.id,
            )
            wanted = evidence_ids(bank, item.evidence) if item.evidence else set()
            if wanted and requirement.category != "experience_years":
                row.recall_hit = await recall_hits(retriever, config, requirement, wanted)
            pair.rows.append(row)
            report.judged[(label.jd, label.cv, requirement.id)] = {
                "expected": item.status,
                "status": match.status,
                "method": match.method,
                "judged": requirement.id in run.judged_ids,
                "rerank": run.rerank_scores.get(requirement.id),
            }
    report.metrics = summarise(report)
    return report


def summarise(report: EvalReport) -> dict[str, float]:
    rows = [r for p in report.pairs for r in p.rows]
    metrics: dict[str, float] = {}
    if rows:
        metrics["label_agreement"] = sum(r.expected == r.got for r in rows) / len(rows)
    for cv in sorted({p.cv for p in report.pairs}):
        cv_rows = [r for p in report.pairs if p.cv == cv for r in p.rows]
        metrics[f"label_agreement/{cv}"] = sum(r.expected == r.got for r in cv_rows) / len(cv_rows)
    hits = [r.recall_hit for r in rows if r.recall_hit is not None]
    if hits:
        metrics["recall_at_5"] = sum(hits) / len(hits)
    metrics["schema_errors"] = float(sum(1 for p in report.pairs if p.error.startswith("schema")))
    metrics["judge_calls"] = float(sum(p.judge_calls for p in report.pairs))
    seconds = [p.seconds for p in report.pairs if not p.error]
    if seconds:
        metrics["median_seconds_per_jd"] = statistics.median(seconds)
    return metrics


async def run_eval(
    llm: LLMClient,
    settings: Settings,
    configs: dict[str, Callable[[], MatchConfig]],
    *,
    labels_dir: Path = EVAL_DIR / "labels",
    jds_dir: Path = EVAL_DIR / "jds",
    fixtures_dir: Path,
    work_dir: Path,
    cv_paths: dict[str, Path] | None = None,
    only_cvs: Sequence[str] = EVAL_CVS,
    today: date = EVAL_TODAY,
) -> dict[str, EvalReport]:
    """Prepare inputs once, then run each match configuration over every labelled pair."""
    timed = TimedLLM(llm)
    labels = [s for s in load_labels(labels_dir) if not only_cvs or s.cv in only_cvs]
    cache = EmbeddingCache()
    prepared = await prepare(
        timed,
        settings,
        labels,
        jds_dir=jds_dir,
        fixtures_dir=fixtures_dir,
        work_dir=work_dir,
        cache=cache,
        today=today,
        cv_paths=cv_paths,
    )
    reports = {}
    for name, make in configs.items():
        reports[name] = await run_config(
            name, make, timed, settings, labels, prepared, cache, today
        )
        if timed.prompt_eval_s:
            reports[name].metrics["median_prompt_eval_seconds"] = statistics.median(
                timed.prompt_eval_s
            )
        reports[name].metrics["schema_errors"] += float(
            timed.schema_errors if name == next(iter(configs)) else 0
        )
    return reports
