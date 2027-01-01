"""Limited agent loop for free-form change requests (Stage 10, PLAN 4.7 step 6, 12.1).

Runs only for an `edit_request` that the fixed code paths cannot handle (the engine decides).
Each step is one JSON call (`agent_step.md`): the model picks one action, either a call to a
tool on a short allowlist, a clarifying question, a decline code or done. Code checks every
step (rule 9, rule 12):

- the tool is on the allowlist and its arguments fit the stricter agent input model, or the
  call is refused and the loop ends;
- caps: 4 tool calls, 6 model calls and 1 build per turn; the same call twice ends the loop;
- every added-line and bullet number exists in the session;
- the `message` passed to `record_answers` or `correct_fact` is the user's own words from this
  turn (hard rule 1);
- `build_cv` and `propose_additions` are not run inside the loop: they end it, and the engine
  runs them through its normal paths (the approval card, the build with its checks).

The model never writes CV text here (the `revise_addition` tool does, with its own checks),
never approves anything, and never decides whether a line is grounded.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

import core.tracing as tracing
from conversation.context import summary
from conversation.router import own_part
from conversation.states import State
from core.budget import ContextTooLarge, ensure_fits, fits
from core.config import Settings
from core.llm import LLMClient, LLMError, build_messages
from core.schemas import FactBank
from core.store.session import SessionState
from core.tools import PreconditionFailed, strip_invisible, unstated_terms

log = logging.getLogger(__name__)

MAX_TOOL_CALLS = 4
MAX_MODEL_CALLS = 6
MAX_MODEL_FAILURES = 2
STEP_OUTPUT_TOKENS = 200
OWN_WORDS_SHARE = 0.9
QUESTION_MAX_WORDS = 30
AGENT_STATES = (State.SHOW_RESULT, State.GAP_QA, State.DELIVERED, State.REVISING)
DeclineCode = Literal["title_change", "new_section", "unsupported_content", "out_of_scope"]
DECLINE_CODES: tuple[str, ...] = DeclineCode.__args__  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# The action schema (one per step) and the stricter per-tool input models


TOOL_NAMES = (
    "build_cv", "revise_addition", "record_answers", "propose_additions", "correct_fact",
    "profile_view",
)  # fmt: skip


class AgentStep(BaseModel):
    """What the model returns for one step. `tool` is a plain string when validated: the
    allowlist is checked in code (`tool_args`), so an off-list choice is seen and refused.
    The JSON schema sent to Ollama lists the allowed names, which steers decoding only."""

    action: Literal["call", "ask_user", "decline", "done"]
    tool: str = Field("", json_schema_extra={"enum": ["", *TOOL_NAMES]})
    remove: list[int] = Field(default_factory=list)
    drop_bullets: list[int] = Field(default_factory=list)
    keep_extra_page: bool = False
    format: str = Field("", json_schema_extra={"enum": ["", "docx", "pdf", "both"]})
    number: int = 0
    instruction: str = ""
    message: str = ""
    question: str = ""
    reason: str = ""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentBuildArgs(_Strict):
    """`build_cv` from the loop: only line removals, bullet drops, the page and the format."""

    remove: list[PositiveInt] = Field(default_factory=list)
    drop_bullets: list[PositiveInt] = Field(default_factory=list)
    keep_extra_page: bool = False
    format: Literal["", "docx", "pdf", "both"] = ""


class AgentReviseArgs(_Strict):
    number: PositiveInt
    instruction: str = Field(min_length=1, max_length=400)


class AgentMessageArgs(_Strict):
    message: str = Field(min_length=1, max_length=1000)


class AgentNoArgs(_Strict):
    pass


ALLOWLIST: dict[str, type[BaseModel]] = {
    "build_cv": AgentBuildArgs,
    "revise_addition": AgentReviseArgs,
    "record_answers": AgentMessageArgs,
    "propose_additions": AgentNoArgs,
    "correct_fact": AgentMessageArgs,
    "profile_view": AgentNoArgs,
}
ARG_FIELDS = ("remove", "drop_bullets", "keep_extra_page", "format", "number", "instruction")
ARG_FIELDS += ("message",)


def tool_args(step: AgentStep) -> BaseModel:
    """The step's arguments in the tool's agent input model. Raises KeyError for a tool off
    the allowlist and ValidationError for arguments outside the model."""
    model = ALLOWLIST[step.tool]
    defaults = AgentStep(action="done")
    given = {f: getattr(step, f) for f in ARG_FIELDS if getattr(step, f) != getattr(defaults, f)}
    return model.model_validate(given)


# ---------------------------------------------------------------------------
# User-words check (hard rule 1)

_STOPWORDS = frozenset(
    """
    the and for with that this from into onto over under about also just then than have has
    had was were are is been being will would could should can may might must you your yours
    our ours they them their his her its i'm i've i'd me my mine she him who whom which what
    when where why how all any each both few more most other some such not only own same too
    very but nor yet out off once here there these those again further did does doing done
    said say says please add put make made take took line lines one ones
    """.split()  # noqa: SIM905
)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#./-]*[a-z0-9+#]|[a-z0-9]")
_SENTENCE = re.compile(r"(?<=[.!?:;])\s+")


def _names(text: str) -> list[str]:
    """Capitalised words that do not start a sentence (company or product names)."""
    out = []
    for sentence in _SENTENCE.split(text):
        words = sentence.split()
        out += [w.strip(".,;:!?\"'()") for w in words[1:] if w[:1].isupper()]
    return [w for w in out if w and w.upper() != "I"]


def content_words(text: str) -> list[str]:
    """Lowercase tokens of three or more characters that are not stopwords, plus numbers."""
    out = []
    for token in _TOKEN.findall(text.lower()):
        token = token.strip(".-/")
        if any(c.isdigit() for c in token) or (len(token) >= 3 and token not in _STOPWORDS):
            out.append(token)
    return out


def own_words_problem(message: str, user_message: str) -> str | None:
    """None when `message` is the user's own words from this turn; otherwise why not. At least
    90% of its content words must be in the user's message, and every number, known skill and
    capitalised name in it must be there too."""
    words = content_words(message)
    if not words:
        return "the message is empty"
    user_tokens = set(content_words(user_message)) | set(_TOKEN.findall(user_message.lower()))
    inside = sum(w in user_tokens for w in words)
    if inside / len(words) < OWN_WORDS_SHARE:
        return "the message is not in the user's own words"
    numbers = [w for w in words if any(c.isdigit() for c in w)]
    missing = [n for n in numbers if n not in user_tokens]
    if missing:
        return f"the number {missing[0]} is not in the user's message"
    new_terms = unstated_terms(message, user_message)
    if new_terms:
        return f"the skill {sorted(new_terms)[0]} is not in the user's message"
    lowered = user_message.lower()
    for name in _names(message):
        if name.lower() not in lowered:
            return f"the name {name} is not in the user's message"
    return None


def user_wording(message: str, user_message: str) -> str:
    """What the user wrote for `message`: that part of it, or all of it when the words stand in
    another order there, so "never" cannot be left out."""
    return own_part(message, user_message)


# ---------------------------------------------------------------------------
# What the model sees


def live_additions(state: SessionState) -> list:
    return [i for i in state.approved if i.number not in state.removed_additions]


def cv_bullets(bank: FactBank | None) -> list[tuple[int, str, str]]:
    """CV bullets numbered 1, 2, ... in document order (as `build_cv` numbers them), with the
    company or title of their role."""
    if bank is None:
        return []
    bullets = [f for f in bank.by_kind("bullet") if f.address and f.source == "cv"]
    out = []
    for n, fact in enumerate(bullets, start=1):
        role = bank.get(fact.role_id) if fact.role_id else None
        label = (role.company or role.title or "") if role else ""
        out.append((n, label, fact.text))
    return out


def _added_line(item: Any) -> str:
    if item.kind == "skill":
        return f"{item.number}. skill added to the Skills line: {item.text}"
    return f'{item.number}. {item.location}: "{item.text}"'


def _added_text(state: SessionState) -> str:
    return "\n".join(_added_line(i) for i in live_additions(state)) or "(none)"


def _bullets_text(bullets: list[tuple[int, str, str]], dropped: list[int], words: int = 0) -> str:
    lines = []
    for n, label, text in bullets:
        shown = " ".join(text.split()[:words]) + " ..." if words else text
        mark = " (already dropped)" if n in dropped else ""
        lines.append(f"{n}. [{label}] {shown}{mark}" if label else f"{n}. {shown}{mark}")
    return "\n".join(lines) or "(none)"


def step_messages(
    state: SessionState,
    bank: FactBank | None,
    request: str,
    steps: list[str],
    settings: Settings,
) -> list[dict]:
    """The `agent_step` prompt: fixed part first, then the session summary, the numbered
    added lines and bullets, the steps so far and the request, all as delimited data with
    invisible characters removed (hard rule 2). Older steps, then bullet text, are shortened
    to fit `num_ctx` (hard rule 11); `ContextTooLarge` if it still does not fit."""
    bullets = cv_bullets(bank)
    shown = list(steps)
    words = 0
    while True:
        history = shown if len(shown) == len(steps) else ["(earlier steps left out)", *shown]
        variables = {
            "session": summary(state),
            "added_lines": _added_text(state),
            "cv_bullets": _bullets_text(bullets, state.drop_bullets, words),
            "steps": "\n".join(history) or "(none yet)",
            "request": request,
        }
        variables = {k: strip_invisible(v) for k, v in variables.items()}
        messages = build_messages("agent_step", variables)
        if fits(messages, STEP_OUTPUT_TOKENS, settings.num_ctx, settings.chars_per_token):
            return messages
        if len(shown) > 1:
            shown = shown[1:]
        elif not words:
            words = 10
        else:
            ensure_fits(messages, STEP_OUTPUT_TOKENS, settings.num_ctx, settings.chars_per_token)
            return messages  # pragma: no cover


# ---------------------------------------------------------------------------
# The loop


@dataclass
class Call:
    tool: str
    args: dict[str, Any]


@dataclass
class AgentResult:
    """What happened. The engine writes the reply from this (build, approval card, question,
    fixed decline text or the fallback)."""

    end: str = "done"  # build, propose, ask, decline, done, refused, cap, repeat, failed
    calls: list[Call] = field(default_factory=list)  # tools run, plus the ending build/propose
    model_calls: int = 0
    build: dict[str, Any] | None = None
    question: str = ""
    decline: str = ""
    saved: bool = False  # record_answers stored at least one answer
    followup: str = ""
    clarification: str = ""
    changed: bool = False  # correct_fact changed a date or company
    revised: bool = False  # revise_addition changed a line
    refused: list[str] = field(default_factory=list)  # tools refused in code
    notes: list[str] = field(default_factory=list)  # plain-words reasons for the user


CallTool = Callable[[str, dict], Awaitable[BaseModel]]


def can_build(state: SessionState) -> bool:
    """A file exists to rebuild: after delivery, or while a page choice is open."""
    current = State(state.conv_state)
    if current in (State.DELIVERED, State.REVISING):
        return True
    return current == State.BUILDING and (state.pending or {}).get("kind") == "page_budget"


def _clean_question(text: str) -> str:
    text = " ".join(strip_invisible(text).split())
    if not text or len(text.split()) > QUESTION_MAX_WORDS:
        return ""
    return text if text.endswith("?") else text.rstrip(".!") + "?"


def _number_problem(tool: str, args: BaseModel, state: SessionState, bullets: int) -> str | None:
    live = sorted(i.number for i in live_additions(state))
    shown = ", ".join(map(str, live)) or "none"
    if tool == "build_cv":
        assert isinstance(args, AgentBuildArgs)
        wrong = [n for n in args.remove if n not in live]
        if wrong:
            return f"there is no added line {wrong[0]} (the added lines are: {shown})"
        bad = [n for n in args.drop_bullets if n > bullets]
        if bad:
            return f"there is no bullet {bad[0]} (the CV has {bullets} bullets)"
    if tool == "revise_addition":
        assert isinstance(args, AgentReviseArgs)
        if args.number not in live:
            return f"there is no added line {args.number} (the added lines are: {shown})"
    return None


def _summarise(tool: str, out: BaseModel, result: AgentResult) -> str:
    """A short step result for the model: status, counts, numbers and plain-words reasons."""
    data = out.model_dump()
    if tool == "record_answers":
        saved = len(data["saved"])
        result.saved = result.saved or saved > 0
        result.followup = data["followup"] or result.followup
        result.clarification = data["clarification"] or result.clarification
        text = f"saved {saved} answer(s)"
        if data["followup"]:
            text += f"; a follow-up question is needed: {data['followup']}"
        if data["conflicts"]:
            text += f"; conflicts: {' '.join(data['conflicts'])}"
        if data["clarification"]:
            text += f"; unclear: {data['clarification']}"
        return text
    if tool == "correct_fact":
        if data["changed"]:
            result.changed = True
            return f"changed: {data['changed']}"
        if data["declined"]:
            return "declined: job titles never change"
        return "no correction found in the message"
    if tool == "revise_addition":
        if data["ok"]:
            result.revised = True
            return f'ok: line {data["number"]} now reads "{data["new"]}"'
        result.notes.append(data["reason"])
        return f"not changed: {data['reason']}"
    if tool == "profile_view":
        return data["summary"][:600]
    return "ok"  # pragma: no cover


async def run_loop(
    llm: LLMClient,
    settings: Settings,
    state: SessionState,
    bank: FactBank | None,
    request: str,
    user_message: str,
    call: CallTool,
) -> AgentResult:
    """Run the capped loop for one change request. `call` runs a tool through the engine
    (preconditions, one retry on a model failure, the session saved and reloaded into
    `state`). Never raises for a model or tool problem: the result says how it ended."""
    result = AgentResult()
    steps: list[str] = []
    seen: set[str] = set()
    failures = 0
    bullets = len(cv_bullets(bank))
    while True:
        if result.model_calls >= MAX_MODEL_CALLS:
            result.end = "cap"
            return result
        try:
            messages = step_messages(state, bank, request, steps, settings)
        except ContextTooLarge:
            result.end = "failed"
            return result
        result.model_calls += 1
        with tracing.span("agent.step", step=result.model_calls) as span:
            try:
                step = await llm.chat(
                    "agent_step", messages, AgentStep, 0.1, max_output_tokens=STEP_OUTPUT_TOKENS
                )
            except LLMError as exc:
                failures += 1
                span.set(status="error")
                log.info("agent step failed kind=%s", type(exc).__name__)
                if failures >= MAX_MODEL_FAILURES:
                    result.end = "failed"
                    return result
                continue
            assert isinstance(step, AgentStep)
            span.set(action=step.action, tool=step.tool if step.tool in ALLOWLIST else "")
        log.info("agent step n=%d action=%s", result.model_calls, step.action)
        if step.action == "done":
            result.end = "done"
            return result
        if step.action == "ask_user":
            result.question = _clean_question(step.question)
            result.end = "ask" if result.question else "failed"
            return result
        if step.action == "decline":
            result.decline = step.reason if step.reason in DECLINE_CODES else "out_of_scope"
            result.end = "decline"
            return result
        # action == "call"
        try:
            args = tool_args(step)
        except (KeyError, ValidationError):
            result.refused.append(step.tool if step.tool in ALLOWLIST else "(other)")
            log.info("agent call refused allowed=%s", step.tool in ALLOWLIST)
            result.end = "refused"
            return result
        payload = args.model_dump(exclude_defaults=True)
        key = json.dumps([step.tool, payload], sort_keys=True)
        if key in seen:
            result.end = "repeat"
            return result
        seen.add(key)
        if len(result.calls) >= MAX_TOOL_CALLS:
            result.end = "cap"
            return result
        number = len(steps) + 1
        shown_args = json.dumps(payload, sort_keys=True)
        problem = _number_problem(step.tool, args, state, bullets)
        if problem is None and step.tool in ("record_answers", "correct_fact"):
            problem = own_words_problem(payload.get("message", ""), user_message)
            if problem is None:
                payload["message"] = user_wording(payload["message"], user_message)
        if problem is None and step.tool == "build_cv" and not can_build(state):
            problem = "no CV has been built in this session yet, so there is nothing to rebuild"
        if (
            problem is None
            and step.tool == "propose_additions"
            and not (result.saved or result.changed)
        ):
            problem = "nothing new was recorded in this turn, so there is nothing to propose"
        if problem is not None:
            steps.append(f"{number}. call {step.tool} {shown_args} -> refused: {problem}")
            continue
        result.calls.append(Call(step.tool, payload))
        if step.tool == "build_cv":  # ends the loop, so there is never a second build (cap 1)
            result.build = payload
            result.end = "build"
            return result
        if step.tool == "propose_additions":
            result.end = "propose"
            return result
        try:
            out = await call(step.tool, payload)
        except PreconditionFailed as exc:
            steps.append(f"{number}. call {step.tool} {shown_args} -> not possible: {exc.reason}")
            continue
        outcome = _summarise(step.tool, out, result)
        steps.append(f"{number}. call {step.tool} {shown_args} -> {outcome}")
