"""Tool layer (PLAN 12.5): every pipeline step is a Tool with input and output schemas,
preconditions on session state, and `run`. Rules live inside the tools (hard rule 12), so
the state machine, an agent loop or an MCP client all get the same checks through
`call_tool`.
"""

from __future__ import annotations

import copy
import logging
import re
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, ValidationError

from core import reuse, tracing
from core.additions import approve, propose
from core.aio import both, in_thread
from core.analyze import analyze, ingest_notes, load_configured_reranker, read_jd
from core.budget import ContextTooLarge, estimate_tokens, fits
from core.config import Settings
from core.extract import extract_facts, extraction_key
from core.files import copy_limited, keep_copy
from core.gaps import (
    GapItem,
    ParsedBatch,
    apply_answers,
    apply_correction,
    bare_reply,
    check_conflicts,
    confirmed_name,
    count_choice,
    declines,  # noqa: F401  (the chat takes it from here)
    gap_items,
    mentioned,
    names_skill,
    next_followup,
    no_answers,
    none_of_them,
    parse_answers,
    plain_name,
    said_together,
    taken_back,
)
from core.ingest import pdf as pdf_cv
from core.ingest.pipeline import IngestResult, ingest
from core.ingest.safe_unzip import UnsafeDocument
from core.jd import (
    JDCheck,
    company_name,
    likely_company,
    role_title,
    sanitise,
    strip_invisible,
)
from core.keys import skill_key
from core.llm import LLMClient, build_messages
from core.match import MatchConfig
from core.questions import (
    MAX_CONFIRM,
    answers_questions,
    ask_about,
    ask_again,
    build_questions,
    complete,
    fill_missing,
    points_back,
    read_reply,
    real_place,
    reply_to_open,
    same_ask,
    split_reply,
)
from core.results import build_view
from core.retrieval.dense import EmbeddingCache
from core.same_facts import keeps_the_facts
from core.schemas import (
    Answer,
    FactBank,
    ProposedAddition,
    Requirement,
    ResultItem,
    ResultsView,
)
from core.score import OTHER_CATEGORIES, compute_score
from core.store.history import SAVE_SETTING, ChatHistory, delete_saved_chats
from core.store.profile import Profile
from core.store.session import CorrectionRecord, Reading, SessionState, SessionStore
from core.synonyms import find_terms
from core.years import evaluate_years

log = logging.getLogger(__name__)

# conversation/ reaches core through this module only (R29), so the readers of short replies it
# shares with the tools are offered here.
__all__ = [
    "MAX_CONFIRM",
    "OTHER_CATEGORIES",
    "answers_questions",
    "bare_reply",
    "build_questions",
    "copy_limited",
    "count_choice",
    "keeps_the_facts",
    "none_of_them",
    "names_open_item",
    "plain_name",
    "reply_to_open",
    "same_ask",
    "strip_invisible",
]


# States in which the questions on screen are the subject; WAIT_INPUT: tools called without a chat.
QUESTION_STATES = ("WAIT_INPUT", "SHOW_RESULT", "GAP_QA")


# The chat knows "CV yet" and then keeps the job post until the CV comes.
NO_CV = "I don't have your CV yet. Please upload it as a Word file (.docx) or a PDF."


class PreconditionFailed(Exception):
    """A tool was called in a state where it cannot run. `reason` is user-readable."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass
class ToolContext:
    llm: LLMClient
    settings: Settings
    profile: Profile
    sessions: SessionStore
    cache: EmbeddingCache = field(default_factory=EmbeddingCache)
    today: date | None = None
    match_config: MatchConfig | None = None
    history: ChatHistory | None = None  # saved chats; None where there is no conversation

    @property
    def saves_chats(self) -> bool:
        return self.history is not None and bool(self.profile.get_setting(SAVE_SETTING, True))

    def config(self) -> MatchConfig:
        if self.match_config is None:
            self.match_config = MatchConfig.from_settings(
                self.settings, load_configured_reranker(self.settings)
            )
        return self.match_config


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        """A reason the tool cannot run now, or None."""
        return None

    @abstractmethod
    async def run(self, ctx: ToolContext, state: SessionState, data: Any) -> BaseModel: ...


REGISTRY: dict[str, Tool] = {}


class Empty(BaseModel):
    """Input of a tool that takes no arguments."""


def register(tool: type[Tool]) -> type[Tool]:
    REGISTRY[tool.name] = tool()
    return tool


def schemas() -> dict[str, dict[str, Any]]:
    return {
        name: {
            "description": t.description,
            "input": t.input_model.model_json_schema(),
            "output": t.output_model.model_json_schema(),
        }
        for name, t in REGISTRY.items()
    }


async def call_tool(
    name: str, ctx: ToolContext, payload: dict[str, Any] | None = None, session_id: str = "default"
) -> BaseModel:
    """Validate input, check preconditions, run, save the session."""
    tool = REGISTRY[name]
    with tracing.span(f"tool.{name}", tool=name) as span:
        data = tool.input_model.model_validate(payload or {})
        state = ctx.sessions.get(session_id)
        reason = tool.preconditions(ctx, state)
        if reason:
            span.set(status="precondition")
            raise PreconditionFailed(reason)
        result = await tool.run(ctx, state, data)
        ctx.sessions.save(state)
    log.info("tool run name=%s", name)
    return result


# ---------------------------------------------------------------------------
# Shared helpers


def _stored(ctx: ToolContext) -> dict[str, Answer]:
    return {a.key: a for a in ctx.profile.answers()}


def _all_answers(ctx: ToolContext, state: SessionState) -> list[Answer]:
    """Stored and session answers; an answer still waiting for a follow-up does not count."""
    merged = _stored(ctx) | {a.key: a for a in state.answers}
    return [a for a in merged.values() if not a.needs()]


def _bank(ctx: ToolContext) -> FactBank:
    bank = ctx.profile.load_fact_bank()
    if bank is None:
        raise PreconditionFailed(NO_CV)
    return bank


CV_EXTRACT_SETTING = "cv_extract"  # Stage 11: the last extraction result and its key


def _cv_key(ctx: ToolContext, path: Path, ingested: IngestResult) -> str:
    return extraction_key(
        path.read_bytes(), ingested.region_map, ctx.settings, ctx.today or date.today()
    )


async def _read_cv(
    ctx: ToolContext, key: str, ingested: IngestResult
) -> tuple[FactBank, str, bool]:
    """Facts from an uploaded CV: (bank, key, reused). An upload whose extraction key matches
    the stored one reuses the stored result and makes no model call (Stage 11)."""
    stored = ctx.profile.get_setting(CV_EXTRACT_SETTING)
    if isinstance(stored, dict) and stored.get("key") == key:
        try:
            bank = FactBank.model_validate(stored.get("bank"))
        except ValidationError:
            log.warning("stored cv extraction unreadable, extracting again")
        else:
            log.info("cv extraction reused facts=%d", len(bank.facts))
            return bank, key, True
    bank = await extract_facts(ingested.region_map, ctx.llm, ctx.settings, ctx.today)
    return bank, key, False


def rescore(ctx: ToolContext, state: SessionState) -> None:
    """Matches from answers (R34), score and view, after each batch of answers."""
    state.matches = apply_answers(
        state.requirements, state.original_matches, _all_answers(ctx, state), state.removed_keys
    )
    state.score = compute_score(
        state.requirements, state.matches, state.count_other, state.count_ids
    )
    if state.view is not None:
        state.score.reason = state.view.reason
    state.view = build_view(
        state.requirements,
        state.matches,
        state.score,
        _bank(ctx),
        count_other=state.count_other,
        count_ids=state.count_ids,
        notes=state.view.notes if state.view else (),
        numbers=state.numbers or None,
    )


def unstated_terms(text: str, source: str) -> set[str]:
    """Known skill terms in `text` that `source` does not mention (synonyms allowed)."""
    from core.synonyms import find_terms

    return find_terms(text) - find_terms(source, in_list=True)


def _open_items(ctx: ToolContext, state: SessionState) -> tuple[list[GapItem], list]:
    assert state.view is not None
    return gap_items(state.view, state.requirements, _stored(ctx))


# ---------------------------------------------------------------------------
# Tools


_ASKED = {"text", "type", "category", "listed"}


def names_open_item(text: str, state: SessionState) -> bool:
    """The message names something the CV doesn't fully show yet."""
    if state.view is None:
        return False
    words = re.sub(r"\d+", " ", text)  # by name, not by number
    return any(
        mentioned(
            GapItem(
                i.number, Requirement(id=i.requirement_id, **i.model_dump(include=_ASKED)), i.group
            ),
            words,
        )
        for i in state.view.items
        if i.group in ("partial", "missing")
    )


class AnalyzeInput(BaseModel):
    jd_text: str
    cv_path: str | None = None  # a new CV upload; otherwise the stored base CV


class AnalyzeOutput(BaseModel):
    ok: bool
    message: str = ""
    status: str = (
        "ok"  # or the JD check result: url_only, too_short, not_english, multiple_jobs; check_copy
    )
    titles: list[str] = Field(default_factory=list)  # multiple_jobs
    view: ResultsView | None = None
    text: str = ""  # the results message as plain text
    card: str = ""  # the same without the closing questions, which the chat asks itself
    analysis_only: bool = False  # the CV cannot be edited safely (PLAN 6.8)
    questions: list[str] = Field(default_factory=list)
    not_in_profile: list[str] = Field(default_factory=list)
    told_no: list[int] = Field(default_factory=list)  # the item numbers of `not_in_profile`
    conflicts: list[str] = Field(default_factory=list)


@register
class AnalyzeTool(Tool):
    name = "analyze"
    description = "Score the CV against a job post and list matched, partial and missing items."
    input_model = AnalyzeInput
    output_model = AnalyzeOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        return None  # a missing CV is reported in run (it depends on the input)

    async def run(self, ctx: ToolContext, state: SessionState, data: AnalyzeInput) -> AnalyzeOutput:
        from core.analyze import check_message

        if data.cv_path and pdf_cv.is_pdf(Path(data.cv_path)):
            raise PreconditionFailed(
                "I can't score a PDF directly. Check the Word copy I make from it first."
            )
        if len(data.jd_text) > ctx.settings.max_message_chars:
            raise ContextTooLarge(estimate_tokens(data.jd_text), ctx.settings.num_ctx)
        conflicts: list[str] = []
        ctx.cache.store = ctx.profile
        ctx.cache.model = ctx.settings.embed_model
        job = reuse.job_key(data.jd_text, ctx.settings)
        known = reuse.earlier(job, state, ctx.sessions, ctx.settings)
        jd_read: tuple[JDCheck, list[Requirement]] | None = None
        if known:  # the same post again: not read a second time, so the score stays the same
            jd_read = JDCheck("ok"), known[0].requirements

        async def job_post() -> tuple[JDCheck, list[Requirement]]:
            return jd_read or await read_jd(data.jd_text, ctx.llm, ctx.settings, ctx.cache)

        if data.cv_path:
            with tempfile.TemporaryDirectory(prefix="groundcv-cv-") as tmp:
                result = await in_thread(ingest, Path(data.cv_path), Path(tmp), ctx.settings)
                # Stage 11: reading the CV and reading the JD run at the same time. Nothing is
                # saved until both have finished, so a stop or a failure saves nothing.
                (bank, key, reused), jd_read = await both(
                    _read_cv(ctx, _cv_key(ctx, Path(data.cv_path), result), result),
                    job_post(),
                )
                ctx.profile.save_base_cv(
                    result.baseline, result.region_map.regions, result.region_map.tables
                )
                ctx.profile.set_setting("cv_notes", ingest_notes(result))  # R10, R40
                ctx.profile.set_setting("cv_name", Path(data.cv_path).name)  # output names
            if not reused:
                ctx.profile.set_setting(
                    CV_EXTRACT_SETTING, {"key": key, "bank": bank.model_dump(mode="json")}
                )
            conflicts = [reason for _, reason in ctx.profile.replace_fact_bank(bank)]
        bank = _bank(ctx)
        clear_job = getattr(ctx.sessions, "clear_job", None)
        if clear_job is not None:
            clear_job(state.session_id)  # a new JD removes the previous job's files (PLAN 3.4)
        state.new_job()
        state.count_other = ctx.profile.count_other()
        if jd_read is not None and jd_read[0].status != "ok":
            return AnalyzeOutput(
                ok=False,
                message=check_message(jd_read[0]),
                status=jd_read[0].status,
                titles=jd_read[0].titles,
            )
        config = ctx.config()
        key = reuse.match_key(job, bank, config, ctx.today or date.today())
        same = reuse.pick(known, key)
        requirements = same.requirements if same else jd_read[1] if jd_read else None
        analysis = await analyze(
            Path("."),
            data.jd_text,
            ctx.llm,
            settings=ctx.settings,
            config=config,
            count_other=state.count_other,
            cache=ctx.cache,
            bank=bank,
            requirements=copy.deepcopy(requirements),
            matches=copy.deepcopy(same.matches) if same else None,
            reasons={same.score: same.reason} if same else None,
            today=ctx.today,
        )
        if not analysis.ok or analysis.view is None:
            return AnalyzeOutput(
                ok=False,
                message=check_message(analysis.check),
                status=analysis.check.status,
                titles=analysis.check.titles,
            )
        assert analysis.run is not None and analysis.score is not None
        log.info("analysis reused post=%s matches=%s", bool(known), same is not None)
        state.reading = Reading(
            job_key=job,
            match_key=key,
            requirements=copy.deepcopy(analysis.requirements),
            matches=copy.deepcopy(analysis.run.matches),
            score=analysis.score.score,
            reason=analysis.score.reason,
        )
        state.jd_text = data.jd_text
        state.company = company_name(data.jd_text)
        state.requirements = analysis.requirements
        state.original_matches = list(analysis.run.matches)
        state.view = analysis.view
        state.view.notes = list(ctx.profile.get_setting("cv_notes", []) or [])
        state.numbers = {i.requirement_id: i.number for i in analysis.view.items}
        rescore(ctx, state)
        state.score.reason = analysis.score.reason  # type: ignore[union-attr]
        state.view.reason = analysis.score.reason
        items, not_in_profile = _open_items(ctx, state)
        from core.ingest.region_map import edit_mode
        from core.results import render

        base = ctx.profile.load_base_cv()
        mode = edit_mode(base[1]) if base else "none"
        return AnalyzeOutput(
            ok=True,
            view=state.view,
            text=render(state.view),
            card=render(state.view.model_copy(update={"other_question": "", "closing": ""})),
            analysis_only=mode == "none",
            questions=[i.question() for i in items],
            not_in_profile=[f"{i.number}. {i.text} (not in your profile)" for i in not_in_profile],
            told_no=[i.number for i in not_in_profile],
            conflicts=conflicts,
        )


class MessageInput(BaseModel):
    message: str


class RecordOutput(BaseModel):
    remaining: list[int] = Field(default_factory=list)  # open items with no answer yet
    skipped: list[int] = Field(default_factory=list)  # items the user skipped in this message
    saved: list[str] = Field(default_factory=list)  # requirement keys
    conflicts: list[str] = Field(default_factory=list)
    followup: str = ""
    clarification: str = ""
    score: float | None = None
    score_before: float | None = None
    noted: list[str] = Field(default_factory=list)  # "Kafka at Company B"
    declined: list[str] = Field(default_factory=list)  # items the user said no to, by name
    counted: list[ResultItem] = Field(default_factory=list)  # requirements counted just now
    count: str = ""  # "all" or "none" when the user decided about the extra requirements
    unclear_yes: bool = False  # a plain "yes" to a question about several items


def _needs_analysis(state: SessionState) -> str | None:
    if not state.analyzed:
        return "Please paste a job post first so I can compare it with your CV."
    return None


@register
class RecordAnswersTool(Tool):
    name = "record_answers"
    description = "Read the user's answers to gap items, store them and rescore."
    input_model = MessageInput
    output_model = RecordOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        return _needs_analysis(state)

    async def run(self, ctx: ToolContext, state: SessionState, data: MessageInput) -> RecordOutput:
        items, _ = _open_items(ctx, state)
        items = [*items, *_answered_items(state, data.message)]
        open_items = items
        assert state.view is not None
        focus, state.focus = state.focus, None
        asking = state.conv_state in QUESTION_STATES  # not once lines are shown or the CV built
        parts = split_reply(data.message, state.questions, open_items)
        if focus is not None:  # "1 yes" after question 1 was asked again
            same = [q for q, _ in parts if set(q.items) == set(focus.items)]
            parts = [(focus if q in same else q, part) for q, part in parts]
        about = None
        if asking and not parts and not state.pending_followup:
            about = reply_to_open(data.message, state.questions, focus)
        if about is not None:
            parts = [(about, data.message)]
        # A reply to the numbered questions is not the answer to an open follow-up.
        pending = [i for i in items if i.requirement.key == state.pending_followup and not parts]
        exempt: set[int] = set()
        if pending:
            named = [i for i in items if i not in pending and mentioned(i, data.message)]
            if named:
                # The message also answers other items ("11: only locally"): keep them all, and
                # let the unnamed part answer the pending follow-up.
                exempt = {pending[0].number}
            else:
                items = pending
        others = state.view.group("other")
        waiting = state.questions if asking else []  # numbered as on screen
        last = next_followup(state.answers) if state.pending_followup else None
        asked_last = last[2] if last else focus.text if focus is not None else ""
        batch = _plain_reply(state, data.message, open_items)
        read = None
        if parts:
            read = read_reply(parts, open_items, state.view, _bank(ctx))
            batch = read.batch
            if read.rest:
                # Only the questions it answers: without its number, "yes to both" was read as
                # an answer to another question, and that skill was noted.
                about_these = [q for q, _ in parts] if asking else []
                more = await parse_answers(
                    read.rest, items, ctx.llm, others, exempt, about_these, asked_last, _bank(ctx)
                )
                known = {a.item_number for a in batch.answers}
                more.answers = batch.answers + [
                    a for a in more.answers if a.item_number not in known
                ]
                batch = more
        elif batch is None:
            batch = await parse_answers(
                data.message, items, ctx.llm, others, exempt, waiting, asked_last, _bank(ctx)
            )
        if pending and not exempt:
            _place_reply(state, batch, data.message, _bank(ctx))
        if state.pending_followup and not parts:
            _settle_place(state, batch, items)
        if taken_back(data.message):
            _take_back(state, batch, items, data.message)
        out = RecordOutput(
            clarification=batch.clarification(),
            skipped=list(batch.skipped),
            score_before=state.score.score if state.score else None,
            count="all" if batch.count_all else "none" if batch.count_none else "",
            unclear_yes=state.asked == "experience" and bare_reply(data.message) == "yes",
        )
        for told_place in batch.answers:
            told_place.where = real_place(told_place.where, _bank(ctx))
        copies = complete(batch, parts, open_items, state.questions)
        mates: list[Answer] = []
        noted: dict[tuple[str, str], list[str]] = {}  # (place, the reply) -> names said together
        out.clarification = batch.clarification()
        if read is not None:
            out.declined += read.refused
            out.clarification = read.unclear or out.clarification
            state.focus = read.focus
        if asking and state.focus is None and points_back(batch.unmapped):
            # The model could not place "this" or "they": it is about a question, not about
            # something missing from the job post.
            told_now = {a.item_number for a in batch.answers} | set(batch.skipped)
            asked = [q for q, _ in parts] or [q for q in state.questions if not q.answered]
            asked = [q for q in asked if q.kind != "lead" and not told_now & set(q.items)]
            if len(asked) == 1:
                state.focus = ask_again(asked[0], left_out=False)
                out.clarification = state.focus.text
            elif asked:
                out.clarification = (
                    "I couldn't tell which question that answers. Start with its number, such "
                    'as "1 yes, at" and the company or project.'
                )
        if batch.unclear and state.focus is None:
            state.focus = ask_about(batch.unclear, state.questions, open_items)
            out.clarification = state.focus.text
        if state.pending_followup and not parts:
            mates = _same_reply(state, batch.answers, data.message, open_items)
        not_counted = {o.requirement_id for o in others}
        state.asked, state.asked_items = "", []
        stored = _stored(ctx)
        bank = _bank(ctx)
        session = {a.key: a for a in state.answers}
        told = {a.item_number for a in batch.answers} | set(batch.skipped)
        replied = [set(q.items) for q, _ in parts]
        for question in state.questions:
            question.answered |= set(question.items) in replied or bool(told & set(question.items))
        absent = {i.number: i.absent for i in state.view.items}
        for answer in [*batch.answers, *mates, *copies]:
            if answer.status == "yes" and answer.level is None:
                # "Have you used it?" "Yes, at Company B": a use, the lowest claim a line can
                # make. Words that say more or less were read already (PLAN 4.5).
                # Without a place it is asked where, also when the model called it a skill.
                bare = answer.kind == "skill" and not answer.where.strip()
                kind = "work" if bare else answer.kind
                answer = answer.model_copy(update={"level": "used", "kind": kind})
            previous = session.get(answer.key)
            if previous is not None and state.pending_followup == answer.key:
                answer = _merge(previous, answer)
            conflict = check_conflicts(answer, stored, bank, ctx.today)
            if conflict:
                out.conflicts.append(conflict)
                continue
            session[answer.key] = answer
            if not answer.needs():
                ctx.profile.save_answer(answer)
            out.saved.append(answer.key)
            if any(answer is c for c in copies):
                continue  # said once is enough
            name = answer.about or plain_name(answer.requirement_text or answer.key)
            if answer.status == "yes":
                noted.setdefault((answer.where, answer.text), []).append(name)
            else:
                out.declined += absent.get(answer.item_number or 0) or [name]
        for (place, _), names in noted.items():
            if place:
                together = " and ".join([", ".join(names[:-1]), names[-1]] if names[1:] else names)
                out.noted.append(f"{together} at {place}")
            else:
                out.noted += names
        state.answers = list(session.values())
        if batch.count_all:
            state.count_other = dict.fromkeys(("years", "degree", "location", "language"), True)
            ctx.profile.update_count_other(state.count_other)
        elif batch.count_none:
            state.count_other = dict.fromkeys(("years", "degree", "location", "language"), False)
            ctx.profile.update_count_other(state.count_other)
            state.count_ids = []
        state.count_ids = sorted(set(state.count_ids) | set(batch.count_ids))
        # One question at a time: the one asked again comes first.
        followup = next_followup(state.answers) if state.focus is None else None
        state.pending_followup = followup[0].key if followup else None
        out.followup = followup[2] if followup else ""
        rescore(ctx, state)
        out.score = state.score.score if state.score else None
        out.counted = [
            ResultItem.model_validate(i.model_dump())
            for i in state.view.items
            if i.requirement_id in not_counted and i.group != "other"
        ]
        answered = {a.key for a in state.answers} | {
            k for k, a in _stored(ctx).items() if a.status == "no"
        }
        left, _ = _open_items(ctx, state)
        out.remaining = [
            i.number
            for i in left
            if i.requirement.key not in answered and i.number not in batch.skipped
        ]
        return out


def _answered_items(state: SessionState, message: str) -> list[GapItem]:
    """Items a yes of this session covers that the message names again: people can take an
    answer back ("scratch that, I never used it"), and the last word counts (hard rule 1)."""
    assert state.view is not None
    said = {a.key for a in state.answers if a.status == "yes"}
    by_id = {r.id: r for r in state.requirements}
    found = [
        GapItem(i.number, by_id[i.requirement_id], i.group, i.evidence, i.note)
        for i in state.view.items
        if i.group == "matched" and i.requirement_id in by_id
        if by_id[i.requirement_id].key in said
    ]
    return [i for i in found if names_skill(i, message)]


def _plain_reply(state: SessionState, message: str, items: Sequence[GapItem]) -> ParsedBatch | None:
    """Short replies whose meaning code knows: "count them", "none of them", and a plain yes or
    no to the question just asked. None: the model reads the message."""
    choice = count_choice(message, asked=state.asked == "count")
    bare = bare_reply(message) if state.asked else None
    if state.asked == "count" and bare:
        choice = "all" if bare == "yes" else "none"
    if choice:
        return ParsedBatch(count_all=choice == "all", count_none=choice == "none")
    answered = {a.key for a in state.answers}
    if none_of_them(message):
        # What the CV partly shows stays: only items it doesn't show at all become a no.
        missing = [i for i in items if i.status == "missing" and i.requirement.key not in answered]
        return ParsedBatch(answers=no_answers(missing, message))
    if bare == "no":
        asked = [i for i in items if i.number in state.asked_items]
        return ParsedBatch(answers=no_answers(asked, message))
    return ParsedBatch() if bare == "yes" else None


def _place_reply(
    state: SessionState,
    batch: ParsedBatch,
    message: str,
    bank: FactBank,
) -> None:
    """The reply to an open follow-up is about that follow-up, also when the model finds no skill
    in it ("at Company A, for the shop pages") or leaves the place out."""
    previous = next((a for a in state.answers if a.key == state.pending_followup), None)
    if previous is None or batch.skipped or batch.count_all or batch.count_none:
        return
    mine = next((a for a in batch.answers if a.key == previous.key), None)
    if mine is not None and (mine.status != "yes" or not _merge(previous, mine).needs()):
        return
    filled = fill_missing(previous, message, bank)
    if filled is None:
        return
    batch.answers = [a for a in batch.answers if a is not mine]
    batch.answers.append(_merge(mine, filled) if mine else filled)
    batch.unmapped = [u for u in batch.unmapped if u.strip().lower() not in message.lower()]


def _take_back(
    state: SessionState, batch: ParsedBatch, items: Sequence[GapItem], message: str
) -> None:
    """ "Scratch that, X was only a course, I never used it": the yes given before ends, also when
    the model is unsure or the course reads as a little experience. A corrected place ("scratch
    that, it was at Company B") stays a yes."""
    said_yes = {a.key for a in state.answers if a.status == "yes"}
    weak = {a.key for a in batch.answers if a.status == "yes" and a.level == "familiar"}
    back = [
        i
        for i in items
        if i.requirement.key in said_yes
        and (i.number in batch.unclear or i.requirement.key in weak)
    ]
    ended = {i.requirement.key for i in back}
    batch.answers = [a for a in batch.answers if a.key not in ended]
    batch.answers += no_answers(back, message)
    batch.unclear = [n for n in batch.unclear if n not in {i.number for i in back}]
    if any(a.status == "no" and a.key in said_yes for a in batch.answers):
        # "Scratch that" and "I never used it at work" are about the answer just taken back.
        batch.unmapped = [u for u in batch.unmapped if not (taken_back(u) or points_back([u]))]


def _settle_place(state: SessionState, batch: ParsedBatch, items: Sequence[GapItem]) -> None:
    """ "Company A" after "Where did you use X and Y?" was the answer: it is no unknown skill,
    and what the same question asked about is not unclear either."""
    previous = next((a for a in state.answers if a.key == state.pending_followup), None)
    mine = next((a for a in batch.answers if a.key == state.pending_followup), None)
    if previous is None or mine is None or mine.status != "yes" or not mine.where.strip():
        return
    place = skill_key(mine.where)
    batch.unmapped = [u for u in batch.unmapped if skill_key(u) not in place]
    keys = {a.key for a in said_together(previous, state.answers)}
    same = {i.number for i in items if i.requirement.key in keys}
    batch.unclear = [n for n in batch.unclear if n not in same]


def _same_reply(
    state: SessionState, answers: Sequence[Answer], message: str, items: Sequence[GapItem]
) -> list[Answer]:
    """ "At Company A" after "Where did you use X and Y?" is about both, unless the reply names
    one of them."""
    pending = next((a for a in state.answers if a.key == state.pending_followup), None)
    new = next((a for a in answers if a.key == state.pending_followup), None)
    if pending is None or new is None or new.status != "yes":
        return []
    mates = said_together(pending, state.answers)
    keys = {a.key for a in [pending, *mates]}
    if any(i.requirement.key in keys and mentioned(i, message) for i in items):
        return []
    plain = new.model_copy(update={"named": [], "about": "", "choices": []})
    return [_merge(mate, plain) for mate in mates]


def _merge(previous: Answer, new: Answer) -> Answer:
    """A follow-up fills fields the first answer left empty."""
    update = {
        name: getattr(new, name)
        for name in ("where", "what", "scale", "when", "level", "kind")
        if getattr(new, name) and not getattr(previous, name)
    }
    if new.named and not previous.named:
        update |= {"named": new.named, "about": new.about, "choices": []}
    if new.text:
        update["text"] = f"{previous.text} {new.text}".strip()
    return previous.model_copy(update=update)


class CorrectOutput(BaseModel):
    changed: str = ""
    declined: str = ""
    score: float | None = None


@register
class CorrectFactTool(Tool):
    name = "correct_fact"
    description = "Apply a correction to a CV fact (dates or company) and rescore."
    input_model = MessageInput
    output_model = CorrectOutput

    async def run(self, ctx: ToolContext, state: SessionState, data: MessageInput) -> CorrectOutput:
        bank, correction = await apply_correction(data.message, _bank(ctx), ctx.llm)
        if correction is None:
            return CorrectOutput()
        if correction.declined:
            return CorrectOutput(declined=correction.declined)
        ctx.profile.save_fact_bank(bank)
        state.corrections.append(
            CorrectionRecord(
                **{k: getattr(correction, k) for k in ("fact_id", "field", "old", "new", "printed")}
            )
        )
        if state.analyzed:
            today = ctx.today or date.today()
            for index, requirement in enumerate(state.requirements):
                if requirement.category == "experience_years":
                    redone = evaluate_years(requirement, bank, today)
                    if redone is not None:
                        state.original_matches[index] = redone
            rescore(ctx, state)
        return CorrectOutput(
            changed=correction.describe(), score=state.score.score if state.score else None
        )


class ProposeOutput(BaseModel):
    items: list[ProposedAddition] = Field(default_factory=list)
    dropped: list[str] = Field(default_factory=list)
    ask_where: list[str] = Field(default_factory=list)
    reorders: bool = True  # False when every line of the CV has a fixed place (Stage 18)


@register
class ProposeAdditionsTool(Tool):
    name = "propose_additions"
    description = "List every new or changed line with its location, for approval."
    input_model = Empty
    output_model = ProposeOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        return _needs_analysis(state)

    async def run(self, ctx: ToolContext, state: SessionState, data: Empty) -> ProposeOutput:
        from core.gaps import Correction
        from core.ingest.region_map import edit_mode

        base = ctx.profile.load_base_cv()
        regions = base[1] if base else []
        corrections = [Correction(**c.model_dump()) for c in state.corrections]
        relevant = {r.key for r in state.requirements}
        mine = [a for a in state.answers if a.key in relevant]
        answers = [a for a in mine if not a.needs()]
        # A clear yes with no place can still go on the skills line; the user approves it there.
        answers += [a.model_copy(update={"kind": "skill"}) for a in mine if a.needs() == ["where"]]
        unfinished = [a for a in mine if a.needs() not in ([], ["where"])]
        proposal = await propose(
            answers, state.requirements, _bank(ctx), regions, ctx.llm, corrections
        )
        state.proposals = proposal.items
        state.approved = []
        state.removed_additions = []
        state.revisions = []
        return ProposeOutput(
            items=proposal.items,
            dropped=[f"{skill}: {reason}" for skill, reason in proposal.dropped],
            ask_where=[
                f"I left out {a.about or plain_name(a.requirement_text)}: {why}."
                for a, why in proposal.ask_where
            ]
            + [
                f"I left out {a.about or plain_name(a.requirement_text)}: you didn't say "
                f"{'which one' if a.needs()[0] == 'which' else 'how you used it'}."
                for a in unfinished
            ],
            reorders=edit_mode(regions) != "shapes",
        )


class ApproveOutput(BaseModel):
    items: list[ProposedAddition] = Field(default_factory=list)
    approved: list[ProposedAddition] = Field(default_factory=list)
    removed: list[int] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    score: float | None = None


@register
class ApproveAdditionsTool(Tool):
    name = "approve_additions"
    description = "Approve, edit or remove proposed lines."
    input_model = MessageInput
    output_model = ApproveOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        if not state.proposals:
            return "There are no proposed lines to approve yet. Answer the gap questions first."
        return None

    async def run(self, ctx: ToolContext, state: SessionState, data: MessageInput) -> ApproveOutput:
        result = approve(state.proposals, data.message, state.answers)
        state.proposals = result.items
        state.approved = result.approved
        for item in result.removed:
            if item.answer_key and not any(i.answer_key == item.answer_key for i in result.items):
                state.removed_keys.append(item.answer_key)  # R34: the item reverts
        # Approved for the skills line without a place: that is a complete answer now, and the
        # final check needs it as the source of the line.
        kept = {i.answer_key for i in result.approved}
        for n, answer in enumerate(state.answers):
            if answer.key in kept and answer.needs() == ["where"]:
                state.answers[n] = answer.model_copy(update={"kind": "skill"})
                ctx.profile.save_answer(state.answers[n])
        rescore(ctx, state)
        return ApproveOutput(
            items=result.items,
            approved=result.approved,
            removed=[i.number for i in result.removed],
            problems=result.problems,
            score=state.score.score if state.score else None,
        )


class ProfileOutput(BaseModel):
    summary: str


@register
class ProfileViewTool(Tool):
    name = "profile_view"
    description = 'Answer "what do you know about me?" from the stored profile.'
    input_model = Empty
    output_model = ProfileOutput

    async def run(self, ctx: ToolContext, state: SessionState, data: Empty) -> ProfileOutput:
        return ProfileOutput(summary=describe(ctx.profile))


def describe(profile: Profile) -> str:
    bank = profile.load_fact_bank()
    if bank is None:
        return "I don't have your CV yet."
    lines = []
    roles = bank.roles()
    if roles:
        lines.append("Roles from your CV:")
        lines += [
            f"- {r.title or r.text}" + (f" at {r.company}" if r.company else "") for r in roles
        ]
    skills = [f.text for f in bank.by_kind("skill")]
    if skills:
        lines.append("Skills listed: " + ", ".join(skills))
    answers = profile.answers()
    yes = [a.requirement_text or a.key for a in answers if a.status == "yes"]
    no = [a.requirement_text or a.key for a in answers if a.status == "no"]
    if yes:
        lines.append("From your answers: " + ", ".join(yes))
    if no:
        lines.append("You told me you don't have: " + ", ".join(no))
    return "\n".join(lines) or "Your profile is empty."


class ForgetInput(BaseModel):
    skill: str


class ForgetOutput(BaseModel):
    forgotten: bool
    key: str


@register
class ForgetTool(Tool):
    name = "forget"
    description = "Forget what the user said about one skill."
    input_model = ForgetInput
    output_model = ForgetOutput

    async def run(self, ctx: ToolContext, state: SessionState, data: ForgetInput) -> ForgetOutput:
        # A stored key is used as it is: a degree, years or location key is not a skill phrase.
        stored = data.skill in _stored(ctx) or any(a.key == data.skill for a in state.answers)
        key = data.skill if stored else skill_key(data.skill)
        forgotten = ctx.profile.forget(key)
        before = len(state.answers)
        state.answers = [a for a in state.answers if a.key != key]
        if state.analyzed:
            rescore(ctx, state)
        return ForgetOutput(forgotten=forgotten or len(state.answers) < before, key=key)


class DeleteInput(BaseModel):
    confirm: bool = False


class DeleteOutput(BaseModel):
    deleted: bool
    message: str


@register
class DeleteProfileTool(Tool):
    name = "delete_profile"
    description = "Delete the whole profile: CV copy, facts, answers, settings and saved chats."
    input_model = DeleteInput
    output_model = DeleteOutput

    async def run(self, ctx: ToolContext, state: SessionState, data: DeleteInput) -> DeleteOutput:
        if not data.confirm:
            return DeleteOutput(
                deleted=False, message="Please confirm that you want to delete everything."
            )
        saving = ctx.profile.get_setting(SAVE_SETTING, True)
        ctx.profile.delete_profile()
        if not saving:  # "don't save my chats" is not undone by deleting everything
            ctx.profile.set_setting(SAVE_SETTING, False)
        if ctx.history is not None:
            ctx.history.delete_all()
        else:
            delete_saved_chats(ctx.settings)
        ctx.sessions.clear(state.session_id)
        state.new_job()
        state.chat_id = None
        state.cv_path = None
        return DeleteOutput(deleted=True, message="Your profile has been deleted.")


class BuildInput(BaseModel):
    format: str = "both"  # docx, pdf or both
    keep_extra_page: bool = False
    remove: list[int] = Field(default_factory=list)  # new lines to leave out (page budget)
    drop_bullets: list[int] = Field(default_factory=list)  # CV bullets by number, in order


class BuildOutput(BaseModel):
    status: str
    docx: str | None = None
    pdf: str | None = None
    pages: int = 0
    base_pages: int = 0
    notes: list[str] = Field(default_factory=list)
    options: list[str] = Field(default_factory=list)
    changes: str = ""
    change_list: list[str] = Field(default_factory=list)  # "what did you change?" (R5)
    preview: str | None = None  # page 1 image


def describe_change_list(applied: list, bank: FactBank) -> list[str]:
    """Every change in plain words, for "what did you change?" (PLAN 4.6)."""
    by_address = {f.address: f for f in bank.facts if f.address}
    roles = {f.id: f for f in bank.roles()}
    lines: list[str] = []
    reordered: list[str] = []
    for op in applied:
        fact = by_address.get(op.address)
        if op.op == "move":
            role = roles.get(fact.role_id or "") if fact else None
            label = (role.company or role.title or role.text) if role else "a role"
            if label not in reordered:
                reordered.append(label)
        elif op.reason == "summary":
            lines.append("Rewrote your summary using your own facts.")
        elif op.op == "rephrase":
            lines.append(f'Changed "{op.expected_old_text}" to "{op.new_text}".')
        elif op.op == "insert":
            lines.append(f'Added: "{op.new_text}"')
        elif op.op == "add_skill":
            lines.append(f"Added {op.new_text} to your skills.")
        elif op.op == "reorder_skills":
            lines.append(f'Put the job\'s skills first: "{op.new_text}"')
        elif op.op == "drop":
            lines.append(f'Removed: "{fact.text if fact else "a bullet"}"')
    lines += [f"Reordered the bullets under {label} by relevance." for label in reordered]
    return lines


def _cv_name(ctx: ToolContext, state: SessionState) -> str:
    """The user's own CV file name, for output names (DECISIONS 33)."""
    if state.cv_path:
        return Path(state.cv_path).name
    return str(ctx.profile.get_setting("cv_name", "") or "cv.docx")


def _bullet_addresses(bank: FactBank, numbers: list[int]) -> list[str]:
    """CV bullets numbered 1, 2, ... in document order."""
    bullets = [f.address for f in bank.by_kind("bullet") if f.address and f.source == "cv"]
    return [bullets[n - 1] for n in numbers if 1 <= n <= len(bullets)]


def load_configured_nli(settings: Settings) -> Any:
    if not settings.nli_model:
        return None
    from core.models.loader import ModelMissing
    from core.verify import load_nli

    try:
        return load_nli(settings.nli_model)
    except ModelMissing:
        log.warning("nli model unavailable; using the model check for every line")
        return None


async def _preview(pdf: Path, out_dir: Path) -> str | None:
    """The first page as a picture. The CV is already made, so a failed picture is left out."""
    from core.render import RenderError, page_images

    try:
        pages = await page_images(pdf, out_dir, dpi=60)
    except RenderError:
        log.warning("preview image could not be made")
        return None
    return str(pages[0]) if pages else None


class ReadPdfInput(BaseModel):
    path: str  # the uploaded PDF; only ever read


class ReadPdfOutput(BaseModel):
    docx: str  # the Word copy, for the user to check
    pages: int  # of the PDF
    hidden_chars: int = 0  # characters nobody can see, left out
    preview: str | None = None  # page 1 image of the copy


@register
class ReadPdfTool(Tool):
    """Stage 19: the copy is never used here. `analyze` takes it once the user has checked it."""

    name = "read_pdf"
    description = "Make a Word copy of a PDF CV for the user to check."
    input_model = ReadPdfInput
    output_model = ReadPdfOutput

    async def run(self, ctx: ToolContext, state: SessionState, data: ReadPdfInput) -> ReadPdfOutput:
        source = Path(data.path)
        if not pdf_cv.is_pdf(source):
            raise PreconditionFailed("That is not a PDF.")
        work = ctx.settings.home_dir / "sessions" / state.session_id
        with tempfile.TemporaryDirectory(prefix="groundcv-pdf-") as tmp:
            try:
                made = await in_thread(
                    pdf_cv.pdf_to_docx, source, Path(tmp) / "copy.docx", ctx.settings
                )
            except UnsafeDocument as exc:
                raise PreconditionFailed(exc.reason) from None
            copy = keep_copy(made.docx, work / "uploads", f"{source.stem}.docx")
            preview = await _copy_preview(ctx, made.docx, Path(tmp), work / "pdf_copy" / copy.stem)
        log.info("pdf read pages=%d hidden=%d", made.pages, made.hidden_chars)
        return ReadPdfOutput(
            docx=str(copy), pages=made.pages, hidden_chars=made.hidden_chars, preview=preview
        )


async def _copy_preview(ctx: ToolContext, docx: Path, tmp: Path, out_dir: Path) -> str | None:
    """Page 1 of the Word copy, or None when LibreOffice can't draw it."""
    from core import render

    try:
        printed = await render.to_pdf(docx, tmp / "printed", ctx.settings)
    except render.RenderError:
        log.warning("preview of the pdf copy could not be made")
        return None
    return await _preview(printed, out_dir)


@register
class BuildCvTool(Tool):
    """Verification, render checks and the page budget always run inside (hard rule 12)."""

    name = "build_cv"
    description = "Write the tailored CV (DOCX and/or PDF) from the approved lines."
    input_model = BuildInput
    output_model = BuildOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        if not state.analyzed:
            return "Please paste a job post first so I can compare it with your CV."
        if state.proposals and not state.approved:
            return "Please approve the proposed lines first (or remove the ones you don't want)."
        if ctx.profile.load_base_cv() is None:
            return "I don't have your CV file yet. Please upload a Word file (.docx) or a PDF."
        return None

    async def run(self, ctx: ToolContext, state: SessionState, data: BuildInput) -> BuildOutput:
        from core.build import BuildInput as Job
        from core.build import build_cv, describe_changes

        base = ctx.profile.load_base_cv()
        assert base is not None
        docx_path = base[0]
        work = ctx.settings.home_dir / "sessions" / state.session_id
        result = await build_cv(
            Job(
                baseline=docx_path,
                original_name=_cv_name(ctx, state),
                bank=_bank(ctx),
                requirements=state.requirements,
                matches=state.matches,
                approved=state.approved,
                answers=_all_answers(ctx, state),
                company=state.company,
                keep_extra_page=data.keep_extra_page,
                remove_numbers=data.remove,
                want_pdf=data.format in ("pdf", "both"),
                drop=_bullet_addresses(_bank(ctx), data.drop_bullets),
            ),
            ctx.llm,
            ctx.settings,
            work / "build",
            work / "output",
            nli=load_configured_nli(ctx.settings),
            cache=ctx.cache,
            today=ctx.today,
        )
        docx = str(result.docx) if result.docx and data.format in ("docx", "both") else None
        preview = await _preview(result.pdf, work / "preview") if result.pdf else None
        change_list = describe_change_list(result.applied, _bank(ctx))
        live = {i.number for i in state.approved} - set(data.remove)
        change_list += [
            f'Changed "{r["old"]}" to "{r["new"]}".'
            for r in state.revisions
            if r.get("number") in live
        ]
        if result.status == "ok":
            state.delivered = [p for p in (docx, str(result.pdf) if result.pdf else None) if p]
            state.change_list = change_list
        return BuildOutput(
            preview=preview,
            status=result.status,
            docx=docx,
            pdf=str(result.pdf) if result.pdf else None,
            pages=result.pages,
            base_pages=result.base_pages,
            notes=result.notes,
            options=result.options,
            changes=describe_changes(result.applied),
            change_list=change_list,
        )


class ReviseInput(BaseModel):
    number: int  # an approved added line
    instruction: str = Field(max_length=400)  # the user's request, as data (fits num_ctx)


class ReviseOutput(BaseModel):
    ok: bool
    number: int
    old: str = ""
    new: str = ""
    reason: str = ""  # plain words when the old wording stays


REVISE_OUTPUT_TOKENS = 160
_REVISABLE = ("bullet", "project")


def _addition_sources(answer: Answer, item: ProposedAddition, bank: FactBank) -> list[str]:
    """The facts an added line is verified against: the same sources the build uses for an
    inserted line (core/build.py `_sources_for`)."""
    anchor = bank.get(item.role_id or "") if item.role_id else None
    sources = [
        answer.text,
        answer.what,
        answer.scale,
        answer.when,
        answer.where,
        confirmed_name(answer),
        anchor.text if anchor else "",
    ]
    return [s for s in sources if s]


@register
class ReviseAdditionTool(Tool):
    """Reword one approved added line on request (Stage 10 build 4). The new wording passes
    the approval-edit checks (no stronger level, no new number) and the line verifier against
    the line's facts (no new skill, number, date or company; NLI then the model check), or the
    old wording stays (hard rules 1 and 12)."""

    name = "revise_addition"
    description = (
        "Reword one line that was added to the CV (by its number) following the user's "
        "instruction, for example shorter or plainer. The new wording must say no more than "
        "the user's answer; if it would, the old wording stays."
    )
    input_model = ReviseInput
    output_model = ReviseOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        if not state.approved:
            return "There are no added lines to reword yet."
        return None

    async def run(self, ctx: ToolContext, state: SessionState, data: ReviseInput) -> ReviseOutput:
        from core.additions import DraftReply, _answer_block, _role_label
        from core.verify import check_draft, verify_line

        live = [i for i in state.approved if i.number not in state.removed_additions]
        item = next((i for i in live if i.number == data.number), None)
        if item is None:
            numbers = ", ".join(str(i.number) for i in live) or "none"
            raise PreconditionFailed(
                f"There is no added line {data.number}. The added lines are: {numbers}."
            )
        out = ReviseOutput(ok=False, number=item.number, old=item.text)
        if item.kind not in _REVISABLE:
            out.reason = "I can only reword a new bullet or project line, not a skill or a date."
            return out
        answer = next((a for a in _all_answers(ctx, state) if a.key == item.answer_key), None)
        if answer is None:
            out.reason = "I no longer have the answer this line came from, so I'll keep it as is."
            return out
        bank = _bank(ctx)
        requirement = next((r for r in state.requirements if r.key == item.answer_key), None)
        skill = requirement.text if requirement else answer.requirement_text or answer.key
        variables = {
            "answer": _answer_block(answer, skill, _role_label(bank, item.role_id)),
            "line": item.text,
            "instruction": strip_invisible(data.instruction).strip(),
        }
        reply = await ctx.llm.chat(
            "revise_addition",
            build_messages("revise_addition", variables),
            DraftReply,
            0.5,
            max_output_tokens=REVISE_OUTPUT_TOKENS,
        )
        assert isinstance(reply, DraftReply)
        text = " ".join(reply.text.split())
        if not text:
            out.reason = "I couldn't reword that line, so I kept it as it was."
            return out
        if text == item.text:
            out.reason = "The new wording came out the same, so nothing changed."
            return out
        problems = check_draft(text, answer)
        sources = _addition_sources(answer, item, bank)
        if not problems:
            companies = [r.company for r in bank.roles() if r.company]
            verdict = await verify_line(
                text,
                sources,
                ctx.llm,
                nli=load_configured_nli(ctx.settings),
                nli_pass=ctx.settings.nli_pass,
                nli_fail=ctx.settings.nli_fail,
                companies=companies,
                level=answer.level,
            )
            if not verdict.ok:
                problems = [verdict.reason or "it says more than your answer"]
        if problems:
            log.info("revision refused number=%d problems=%d", item.number, len(problems))
            out.reason = (
                "I kept the old wording, because the new one would claim more than you told me "
                f"({problems[0]})."
            )
            return out
        for collection in (state.approved, state.proposals):
            for other in collection:
                if other.number == item.number:
                    other.text = text
        previous = next((r for r in state.revisions if r.get("number") == item.number), None)
        if previous is None:
            state.revisions.append({"number": item.number, "old": out.old, "new": text})
        else:
            previous["new"] = text
        out.ok, out.new = True, text
        return out


class LetterInput(BaseModel):
    company: str = ""  # overrides the one from the JD; a name or the user's whole reply
    manager: str = ""
    suggested: str = ""  # the company offered with the question, taken when the reply says yes


class LetterOutput(BaseModel):
    ok: bool
    question: str = ""  # asked when the company is unknown
    suggested: str = ""  # a company the job post mentions often, offered with the question
    company: str = ""
    subject: str = ""
    text: str = ""
    file: str | None = None
    removed: int = 0


def _needs_jd(state: SessionState) -> str | None:
    if not state.analyzed or not state.jd_text:
        return "Please paste the job post first so I can write for that job."
    return None


MAX_LETTER_NEEDS = 6  # a letter has three paragraphs: the strongest needs, not all of them


def _letter_needs(state: SessionState) -> list[str]:
    """What the employer asks for that the user can speak to: matched before partial, must-haves
    before nice to haves, skills before degrees and years, at most six. All of them when nothing
    matches. (Owner's real-post check, 2026-12-22: in post order the letter led with a nice to
    have and the degree.)"""
    status = {m.requirement_id: m.status for m in state.matches}
    ranked = sorted(
        (r for r in state.requirements if status.get(r.id) in ("matched", "partial")),
        key=lambda r: (
            status[r.id] != "matched",
            r.type != "must",
            r.category not in ("skill", "soft"),
        ),
    )
    return [r.text for r in ranked][:MAX_LETTER_NEEDS] or [r.text for r in state.requirements]


async def _letter(
    kind: str, ctx: ToolContext, state: SessionState, data: LetterInput
) -> LetterOutput:
    from core.letters import looks_like_name, read_addressee, save_cover_letter, write_letter

    named, manager, unknown = read_addressee(data.company)
    if (
        not named
        and data.suggested
        and re.match(r"\W*(?:yes|yeah|yep|yup|correct)\b", data.company, re.I)
    ):
        named = data.suggested  # "yes, but I don't know the manager's name"
    company = named or state.company or ""
    if not named and company == company_name(state.jd_text or "") and not looks_like_name(company):
        company = ""  # the post's text, not a name: ask, as when it names none
    if named:
        state.company = named
    if not company and not unknown:  # "I don't know": write without a name
        suggested = likely_company(state.jd_text or "")
        guess = f" The job post mentions {suggested}, so is it them?" if suggested else ""
        return LetterOutput(
            ok=False,
            question=f"Which company is this for?{guess} If you know the hiring manager's name, "
            "tell me that too.",
            suggested=suggested,
        )
    letter = await write_letter(
        kind,  # type: ignore[arg-type]
        _bank(ctx),
        _letter_needs(state),
        company,
        ctx.llm,
        ctx.settings,
        manager=data.manager.strip() or manager,
        role_title=role_title(state.jd_text or ""),
        nli=load_configured_nli(ctx.settings),
    )
    out = LetterOutput(
        ok=True,
        subject=letter.subject,
        text=letter.text(),
        removed=letter.removed,
        company=company,
    )
    if kind == "cover_letter":
        folder = ctx.settings.home_dir / "sessions" / state.session_id / "output"
        stem = Path(_cv_name(ctx, state)).stem
        out.file = str(save_cover_letter(letter, folder, stem, company, ctx.today))
    return out


@register
class CoverLetterTool(Tool):
    name = "cover_letter"
    description = "Write a cover letter (DOCX) for the current job from the profile."
    input_model = LetterInput
    output_model = LetterOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        return _needs_jd(state)

    async def run(self, ctx: ToolContext, state: SessionState, data: LetterInput) -> LetterOutput:
        return await _letter("cover_letter", ctx, state, data)


@register
class EmailTool(Tool):
    """Drafts only: there is no send action anywhere (DECISIONS 20)."""

    name = "email"
    description = "Draft a job application email (subject and body) for the current job."
    input_model = LetterInput
    output_model = LetterOutput

    def preconditions(self, ctx: ToolContext, state: SessionState) -> str | None:
        return _needs_jd(state)

    async def run(self, ctx: ToolContext, state: SessionState, data: LetterInput) -> LetterOutput:
        return await _letter("email", ctx, state, data)


class CareerInput(BaseModel):
    question: str


class CareerOutput(BaseModel):
    text: str
    removed: int = 0  # sentences dropped because they claimed more than the profile shows


class CareerReply(BaseModel):
    text: str


_USER_CLAIM = re.compile(
    r"\b(you (have|'ve|are|were|possess|led|built|ran|managed|know|bring)|you've|"
    r"your (experience|background|skills?|work|expertise|track record|existing))\b",
    re.I,
)
# "If you have worked with X, say so", "explain how you would test it": what comes after these
# words is a condition or a question, not a statement.
_CONDITION = re.compile(
    r"\b(?:if|unless|whether|when|whenever|once|before|after|until|in case|"
    r"how|what|why|where|which)\s+(?:\w+\s+){0,2}?(?:you|your|you're|you've)\b[^,;:.!?]*",
    re.I,
)
_ASKS = re.compile(
    r"^\W*(?:have|has|do|does|did|are|is|were|was|can|could|would|will|should|what|which|"
    r"who|when|where|why|how)\b[^.!]*\?\W*$",
    re.I,
)
# After "you": advice, a plan or a wish, never something the person has done or is.
_ADVICE = (
    r"(?:can|could|should|may|might|will|would|must|shall|need|needn't|want|wish|like|prefer|"
    r"cannot|can't|couldn't|won't|wouldn't|shouldn't|don't|do not|have (?:to|time|questions?)|"
    r"are (?:asked|applying|interviewing|unsure|nervous|ready|asking|looking|likely)|"
    r"get|go|apply|prepare|practi[cs]e|ask|answer|say|tell|talk|explain|mention|describe|show|"
    r"send|write|join|start|feel|think|decide|choose|see|read|find|plan|meet|speak (?:to|with)|"
    r"and|or|to|in|on|at|for|with|about|from|as|by|the|a|an|through|during|than|more|"
    r"how|what|why|if|when|whether|some|any|here|there|because|is|was)\b"
)
_YOU_STATES = re.compile(
    r"\byou(?:'re|'ve|\s+(?:(?:also|already|really|clearly|currently|still|just|always|often|"
    rf"personally|certainly|probably)\s+)*(?!{_ADVICE})[a-z][\w'-]*)",
    re.I,
)
_YOU_ARE_ADVISED = re.compile(
    r"\byou(?:'re|\s+are)\s+(?:asked|applying|interviewing|unsure|nervous|ready|asking|looking|"
    r"likely|unlikely|keen|interested|excited|curious|proud|expected)\b|"
    r"\byou(?:'ve|\s+have)\s+(?:to|time|questions?)\b",
    re.I,
)
# "Think of a time you solved a hard problem": it names nothing the person did.
_ANY_EXAMPLE = re.compile(
    r"\b(?:parts?|times?|projects?|work|things?|examples?|stor(?:y|ies)|results?|skills?|tasks?|"
    r"something|anything|everything|problems?|situations?|moments?|areas?|points?|questions?|"
    r"people|those|ones?)(?:\s+of\s+the\s+\w+)?\s+(?:(?:that|where|when|which)\s+)?you\b[^,;:.!?]*",
    re.I,
)
_NAMES_SOMETHING = re.compile(r"\d|(?<=\w\s)(?!I\b)[A-Z]")
_POSSESSION = (
    r"(?:certifi\w+|degrees?|diploma|ph\.?d|doctorate|bachelor\w*|master\w*|years?|experience|"
    r"background|expertise|achievements?|track record|leadership|promotions?|awards?)"
)
_YOURS = re.compile(rf"\b(?:your|my)\s+(?:[\w+#./'-]+\s+){{0,4}}?{_POSSESSION}\b", re.I)
# "Your Kafka work stands out": as the subject it is a statement, unless it is about the
# application itself.
_YOUR_SUBJECT = re.compile(
    r"(?:^|[,;:]\s+(?:and\s+|but\s+)?|\b(?:because|since|that)\s+)\W*(?:your|my)\s+(?!(?:\w+\s+){0,2}?"
    r"(?:answers?|cv|resume|letter|email|application|interview|interviewers?|goal|aim|questions?|"
    r"salary|next|first|best|main|chances?|advice|suggestion|examples?|stor(?:y|ies)|turn)\b)",
    re.I,
)
_LEARNING = re.compile(
    r"^\W*(?:get|earn|take|refresh|brush|build|improve|learn|study|consider|work on|update)\b", re.I
)
# First person: an answer the person is meant to say about themselves.
_I_STATE = re.compile(
    r"(?<!\w)(?<!\w')(?:I've|(?:I|l)(?:'m|\s+(?:also\s+|already\s+|really\s+)?)(?!\s*(?:would|will|can|could|"
    r"cannot|can't|don't|do not|suggest|recommend|think|advise|see|want|hope|believe|look|"
    r"(?:am\s+)?(?:excited|interested|keen|happy|glad|eager|curious|looking|applying|not|sorry))\b)"
    r"[a-z])",
)
_THEY_STATE = re.compile(
    r"\b(?:the|this)\s+(?:candidate|applicant)\s+(?:has|holds|is|was|led|worked|built|knows)\b",
    re.I,
)


def states_about_user(sentence: str) -> bool:
    """The sentence says something about the person: "You're an expert", "You worked at X",
    "your ten years of Y", "I led a team" in a sample answer. Conditions, questions and plain
    advice say nothing about them."""
    from core.verify import fold_lookalikes

    text = fold_lookalikes(sentence)
    if _ASKS.match(text):
        return False
    text = _YOU_ARE_ADVISED.sub("you can", _CONDITION.sub(" ", text)).strip()
    if not _NAMES_SOMETHING.search(text) and not find_terms(text):
        text = _ANY_EXAMPLE.sub(" ", text)
    if any(p.search(text) for p in (_YOU_STATES, _I_STATE, _THEY_STATE, _YOUR_SUBJECT)):
        return True
    if _LEARNING.match(text):
        return False
    return bool(_USER_CLAIM.search(text) or _YOURS.search(text))


CAREER_OUTPUT_TOKENS = 500


def career_messages(
    question: str,
    profile_summary: str,
    jd_text: str,
    settings: Settings,
    requirements: Sequence[Requirement] = (),
) -> list[dict]:
    """The career prompt. A job post too long to fit `num_ctx` next to the profile is replaced
    by its parsed requirements, so a short question about a long post still gets an answer
    (hard rule 11); if even that does not fit, the client raises `ContextTooLarge`."""
    variables = {
        "profile": profile_summary or "(empty)",
        "job_description": sanitise(jd_text) or "(no job post yet)",
        "user_message": question,
    }
    messages = build_messages("career", variables)
    if requirements and not fits(
        messages, CAREER_OUTPUT_TOKENS, settings.num_ctx, settings.chars_per_token
    ):
        variables["job_description"] = "Requirements from the job post:\n" + "\n".join(
            f"- ({r.type}) {r.text}" for r in requirements
        )
        messages = build_messages("career", variables)
        log.info("career job post replaced by requirements=%d (token budget)", len(requirements))
    return messages


async def answer_career(
    llm: LLMClient,
    question: str,
    profile_summary: str,
    jd_text: str,
    settings: Settings,
    requirements: Sequence[Requirement] = (),
) -> CareerOutput:
    """A career answer from the profile summary and the current JD only (R55). Every sentence
    that claims something about the person is verified against the profile; failing ones are
    removed (hard rule 1)."""
    from core.verify import verify_line

    messages = career_messages(question, profile_summary, jd_text, settings, requirements)
    reply = await llm.chat(
        "career", messages, CareerReply, 0.5, max_output_tokens=CAREER_OUTPUT_TOKENS
    )
    assert isinstance(reply, CareerReply)
    nli = load_configured_nli(settings)
    kept, removed = [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(reply.text.split())):
        if sentence and states_about_user(sentence):
            verdict = await verify_line(
                sentence,
                [profile_summary],
                llm,
                nli=nli,
                nli_pass=settings.nli_pass,
                nli_fail=settings.nli_fail,
            )
            if not verdict.ok:
                removed += 1
                continue
        kept.append(sentence)
    return CareerOutput(text=" ".join(kept), removed=removed)


@register
class CareerTool(Tool):
    name = "career"
    description = "Answer a job or career question from the profile and the current job post."
    input_model = CareerInput
    output_model = CareerOutput

    async def run(self, ctx: ToolContext, state: SessionState, data: CareerInput) -> CareerOutput:
        return await answer_career(
            ctx.llm,
            data.question,
            describe(ctx.profile),
            state.jd_text or "",
            ctx.settings,
            state.requirements,
        )
