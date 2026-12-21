"""Tool layer (PLAN 12.5): every pipeline step is a Tool with input and output schemas,
preconditions on session state, and `run`. Rules live inside the tools (hard rule 12), so
the state machine, an agent loop or an MCP client all get the same checks through
`call_tool`.
"""

from __future__ import annotations

import logging
import re
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from pydantic import BaseModel, Field, ValidationError

from core import tracing
from core.additions import approve, propose
from core.aio import both, in_thread
from core.analyze import analyze, ingest_notes, load_configured_reranker, read_jd
from core.budget import ContextTooLarge, estimate_tokens, fits
from core.config import Settings
from core.extract import extract_facts, extraction_key
from core.gaps import (
    GapItem,
    apply_answers,
    apply_correction,
    check_conflicts,
    gap_items,
    mentioned,
    next_followup,
    parse_answers,
)
from core.ingest.pipeline import IngestResult, ingest
from core.jd import JDCheck, company_name
from core.keys import skill_key
from core.llm import LLMClient, build_messages
from core.match import MatchConfig
from core.results import build_view
from core.retrieval.dense import EmbeddingCache
from core.schemas import Answer, FactBank, ProposedAddition, Requirement, ResultsView
from core.score import compute_score
from core.store.profile import Profile
from core.store.session import CorrectionRecord, SessionState, SessionStore
from core.years import evaluate_years

log = logging.getLogger(__name__)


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
        raise PreconditionFailed("I don't have your CV yet. Please upload it as a .docx file.")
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


class AnalyzeInput(BaseModel):
    jd_text: str
    cv_path: str | None = None  # a new CV upload; otherwise the stored base CV


class AnalyzeOutput(BaseModel):
    ok: bool
    message: str = ""
    status: str = "ok"  # or the JD check result: url_only, too_short, not_english, multiple_jobs
    titles: list[str] = Field(default_factory=list)  # multiple_jobs
    view: ResultsView | None = None
    text: str = ""  # the results message as plain text
    analysis_only: bool = False  # the CV cannot be edited safely (PLAN 6.8)
    questions: list[str] = Field(default_factory=list)
    not_in_profile: list[str] = Field(default_factory=list)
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

        if len(data.jd_text) > ctx.settings.max_message_chars:
            raise ContextTooLarge(estimate_tokens(data.jd_text), ctx.settings.num_ctx)
        conflicts: list[str] = []
        ctx.cache.store = ctx.profile
        ctx.cache.model = ctx.settings.embed_model
        jd_read: tuple[JDCheck, list[Requirement]] | None = None
        if data.cv_path:
            with tempfile.TemporaryDirectory(prefix="groundcv-cv-") as tmp:
                result = await in_thread(ingest, Path(data.cv_path), Path(tmp), ctx.settings)
                # Stage 11: reading the CV and reading the JD run at the same time. Nothing is
                # saved until both have finished, so a stop or a failure saves nothing.
                (bank, key, reused), jd_read = await both(
                    _read_cv(ctx, _cv_key(ctx, Path(data.cv_path), result), result),
                    read_jd(data.jd_text, ctx.llm, ctx.settings, ctx.cache),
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
        analysis = await analyze(
            Path("."),
            data.jd_text,
            ctx.llm,
            settings=ctx.settings,
            config=ctx.config(),
            count_other=state.count_other,
            cache=ctx.cache,
            bank=bank,
            requirements=jd_read[1] if jd_read is not None else None,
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
        from core.ingest.region_map import EDITABLE_RATIO_MIN, editable_ratio
        from core.results import render

        base = ctx.profile.load_base_cv()
        ratio = editable_ratio(SimpleNamespace(regions=base[1])) if base else 0.0  # type: ignore[arg-type]
        return AnalyzeOutput(
            ok=True,
            view=state.view,
            text=render(state.view),
            analysis_only=ratio < EDITABLE_RATIO_MIN,
            questions=[i.question() for i in items],
            not_in_profile=[f"{i.number}. {i.text} (not in your profile)" for i in not_in_profile],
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
        pending = [i for i in items if i.requirement.key == state.pending_followup]
        exempt: set[int] = set()
        if pending:
            named = [i for i in items if i not in pending and mentioned(i, data.message)]
            if named:
                # The message also answers other items ("11: only locally"): keep them all, and
                # let the unnamed part answer the pending follow-up.
                exempt = {pending[0].number}
            else:
                items = pending
        assert state.view is not None
        others = state.view.group("other")
        batch = await parse_answers(data.message, items, ctx.llm, others, exempt)
        out = RecordOutput(clarification=batch.clarification(), skipped=list(batch.skipped))
        stored = _stored(ctx)
        bank = _bank(ctx)
        session = {a.key: a for a in state.answers}
        for answer in batch.answers:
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
        state.answers = list(session.values())
        if batch.count_all:
            state.count_other = dict.fromkeys(("years", "degree", "location", "language"), True)
            ctx.profile.update_count_other(state.count_other)
        state.count_ids = sorted(set(state.count_ids) | set(batch.count_ids))
        followup = next_followup(state.answers)
        state.pending_followup = followup[0].key if followup else None
        out.followup = followup[2] if followup else ""
        rescore(ctx, state)
        out.score = state.score.score if state.score else None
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


def _merge(previous: Answer, new: Answer) -> Answer:
    """A follow-up fills fields the first answer left empty."""
    update = {
        name: getattr(new, name)
        for name in ("where", "what", "scale", "when", "level", "kind")
        if getattr(new, name) and not getattr(previous, name)
    }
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

        base = ctx.profile.load_base_cv()
        regions = base[1] if base else []
        corrections = [Correction(**c.model_dump()) for c in state.corrections]
        relevant = {r.key for r in state.requirements}
        answers = [a for a in state.answers if a.key in relevant and not a.needs()]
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
                f"Where should {a.requirement_text} go? ({why})" for a, why in proposal.ask_where
            ],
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
    description = "Delete the whole profile: CV copy, facts, answers and settings."
    input_model = DeleteInput
    output_model = DeleteOutput

    async def run(self, ctx: ToolContext, state: SessionState, data: DeleteInput) -> DeleteOutput:
        if not data.confirm:
            return DeleteOutput(
                deleted=False, message="Please confirm that you want to delete everything."
            )
        ctx.profile.delete_profile()
        ctx.sessions.clear(state.session_id)
        state.new_job()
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
            return "I don't have your CV file yet. Please upload it as a .docx file."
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
        preview = None
        if result.pdf is not None:
            from core.render import page_images

            pages = await page_images(result.pdf, work / "preview", dpi=60)
            preview = str(pages[0]) if pages else None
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
        answer.requirement_text,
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
        from core.jd import strip_invisible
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
    company: str = ""  # overrides the company from the JD
    manager: str = ""


class LetterOutput(BaseModel):
    ok: bool
    question: str = ""  # asked when the company is unknown
    subject: str = ""
    text: str = ""
    file: str | None = None
    removed: int = 0


def _needs_jd(state: SessionState) -> str | None:
    if not state.analyzed or not state.jd_text:
        return "Please paste the job post first so I can write for that job."
    return None


async def _letter(
    kind: str, ctx: ToolContext, state: SessionState, data: LetterInput
) -> LetterOutput:
    from core.letters import save_cover_letter, write_letter

    company = data.company.strip() or state.company or ""
    if data.company.strip():
        state.company = data.company.strip()
    if not company:
        return LetterOutput(
            ok=False, question="Which company is this for? A hiring manager's name helps too."
        )
    letter = await write_letter(
        kind,  # type: ignore[arg-type]
        _bank(ctx),
        [r.text for r in state.requirements],
        company,
        ctx.llm,
        ctx.settings,
        manager=data.manager.strip(),
        nli=load_configured_nli(ctx.settings),
    )
    out = LetterOutput(ok=True, subject=letter.subject, text=letter.text(), removed=letter.removed)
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
        "job_description": jd_text or "(no job post yet)",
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
        if sentence and _USER_CLAIM.search(sentence):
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
