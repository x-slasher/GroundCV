"""Conversation engine (Stage 5, PLAN 7): `handle(session_id, message, attachments)` yields
events (progress, reply, quick_replies, file, preview).

Every pipeline step goes through `core.tools` (R29). One step runs at a time per session; a
message meanwhile gets the busy reply (R41). `stop()` cancels the running step: its partial
output is discarded and the session enters PAUSED with its inputs kept; only "try again" reruns
the step, and any other message is handled as in the state before the stop (R30, R54). An
Ollama failure is retried once; a second failure gets a plain reply and the step can be retried.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import logging
import re
import shutil
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from typing import IO, Any, Literal

from pydantic import BaseModel

import core.tracing as tracing
from conversation import reply as replies
from conversation import rules
from conversation.agent import AGENT_STATES, AgentResult, can_build, run_loop
from conversation.context import add_turn, rewrite_references
from conversation.router import Intent, route
from conversation.states import State
from core.budget import ContextTooLarge
from core.llm import LLMError
from core.store.session import SessionState
from core.tools import PreconditionFailed, ToolContext, call_tool

log = logging.getLogger(__name__)

BUSY_REPLY = "I'm still working on the last step."
STOPPED_REPLY = "Stopped. Want me to try again?"
FAILED_REPLY = "I couldn't reach the language model just now. Say \"try again\" when you're ready."
TOO_LONG_REPLY = "That message is too long for me to read in one go. Could you send it in parts?"
ERROR_REPLY = 'Something went wrong on my side. Your work is saved; say "try again" to retry.'
GAP_QUICK = ["Yes, I'll explain", "No", "Skip"]
_DROP = re.compile(r"\b(?:drop|remove|delete)\s+bullet\s+(\d+)", re.I)
_FORMAT = re.compile(r"\b(pdf|docx|word)\b", re.I)


DECLINE_REPLIES = {
    "title_change": rules.TITLE_REPLY,
    "new_section": rules.NEW_SECTION_REPLY,
    "unsupported_content": rules.UNSUPPORTED_EDIT,
    "out_of_scope": rules.OUT_OF_SCOPE_REPLY,
}


class Event(BaseModel):
    type: Literal["progress", "reply", "quick_replies", "file", "preview"]
    text: str = ""
    kind: str = ""  # reply kind (results, additions, ...)
    options: list[str] = []
    path: str | None = None
    data: dict | None = None  # structured content for the web UI (results view, proposed lines)


class StepFailed(Exception):
    pass


Emit = Callable[[Event], None]


class Engine:
    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self._running: dict[str, asyncio.Task] = {}
        self._busy: set[str] = set()
        self.last_agent: AgentResult | None = None  # the last loop's outcome (evals, tests)

    # -- public ---------------------------------------------------------------

    def is_busy(self, session_id: str = "default") -> bool:
        return session_id in self._busy

    def stop(self, session_id: str = "default") -> bool:
        """Cancel the running step of a session at the next safe point."""
        task = self._running.get(session_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def handle(
        self, session_id: str, message: str, attachments: Sequence[str] = ()
    ) -> AsyncIterator[Event]:
        with self._exclusive(session_id) as free:
            if not free:
                yield Event(type="reply", text=BUSY_REPLY, kind="busy")
                return
            queue: asyncio.Queue[Event | None] = asyncio.Queue()
            try:
                task = asyncio.create_task(
                    self._turn(session_id, message, list(attachments), queue.put_nowait)
                )
                self._running[session_id] = task
                task.add_done_callback(lambda _: queue.put_nowait(None))
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield event
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            finally:
                self._running.pop(session_id, None)

    async def run_tool(self, session_id: str, name: str, payload: dict | None = None) -> Any:
        """Run one tool outside a chat message (the "My data" screen), under the same lock.
        None when a step is running."""
        with self._exclusive(session_id) as free:
            return await call_tool(name, self.ctx, payload, session_id) if free else None

    @contextlib.contextmanager
    def _exclusive(self, session_id: str) -> Iterator[bool]:
        """Hold the session for one step. False when another step has it."""
        lock = None if session_id in self._busy else self._lock(session_id)
        if lock is None:
            yield False
            return
        self._busy.add(session_id)
        try:
            yield True
        finally:
            self._busy.discard(session_id)
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def _lock(self, session_id: str) -> IO[str] | None:
        """A lock file in the session folder, so the terminal chat and the web server share
        one busy state (R41). None when another process holds it."""
        folder = self.ctx.settings.home_dir / "sessions" / session_id
        folder.mkdir(parents=True, exist_ok=True)
        handle = (folder / ".busy").open("w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        return handle

    # -- state helpers ----------------------------------------------------------

    def _load(self, session_id: str) -> SessionState:
        return self.ctx.sessions.get(session_id)

    def _save(self, state: SessionState) -> None:
        self.ctx.sessions.save(state)

    def _move(self, state: SessionState, new: State) -> None:
        state.conv_state = new.value

    def _reply(self, emit: Emit, state: SessionState, text: str, kind: str = "short") -> None:
        text = replies.enforce(text, kind)
        add_turn(state, "assistant", text)
        emit(Event(type="reply", text=text, kind=kind))

    async def _tool(self, state: SessionState, name: str, payload: dict | None = None) -> Any:
        """Call a tool with one silent retry on a model failure. State is saved before and
        reloaded after (tools read and write the session store)."""
        self._save(state)
        for attempt in (1, 2):
            try:
                result = await call_tool(name, self.ctx, payload or {}, state.session_id)
            except LLMError as exc:
                log.info(
                    "tool model failure name=%s attempt=%d kind=%s",
                    name,
                    attempt,
                    type(exc).__name__,
                )
                if attempt == 2:
                    raise StepFailed(name) from exc
                continue
            fresh = self._load(state.session_id)
            state.__dict__.update(fresh.__dict__)
            return result
        raise StepFailed(name)  # pragma: no cover

    # -- the turn ---------------------------------------------------------------

    async def _turn(
        self, session_id: str, message: str, attachments: list[str], emit: Emit
    ) -> None:
        if not tracing.enabled():
            await self._turn_inner(session_id, message, attachments, emit)
            return
        with (
            tracing.bind(tracing.session_trace(self.ctx.settings.home_dir, session_id)),
            tracing.span("turn"),
        ):
            await self._turn_inner(session_id, message, attachments, emit)

    async def _turn_inner(
        self, session_id: str, message: str, attachments: list[str], emit: Emit
    ) -> None:
        state = self._load(session_id)
        if len(message) > self.ctx.settings.max_message_chars:  # not stored, not read
            self._reply(emit, state, TOO_LONG_REPLY)
            self._save(state)
            return
        add_turn(state, "user", message)
        try:
            with tracing.span("route") as span:
                intents = await route(
                    rewrite_references(message, state.last_numbers),
                    attachments,
                    state,
                    self.ctx.llm,
                )
                span.set(intents=len(intents))
            if state.conv_state == State.PAUSED and not any(i.intent == "retry" for i in intents):
                self._move(state, State(state.paused_from or State.WAIT_INPUT))  # R54
            self._has_jd = any(i.intent == "new_jd" for i in intents)
            for intent in intents:
                await self._dispatch(intent, state, message, emit)
        except asyncio.CancelledError:
            asyncio.current_task().uncancel()  # type: ignore[union-attr]
            fresh = self._load(session_id)  # discard partial output of the stopped step
            fresh.turns = state.turns
            fresh.interrupted = state.interrupted
            if fresh.conv_state != State.PAUSED:
                fresh.paused_from = (
                    fresh.conv_state if fresh.conv_state != State.ANALYZING else State.WAIT_INPUT
                )
            fresh.conv_state = State.PAUSED.value
            state = fresh
            self._reply(emit, state, STOPPED_REPLY, "stopped")
            emit(Event(type="quick_replies", options=["Try again"]))
        except StepFailed:
            self._reply(emit, state, FAILED_REPLY, "failed")
            emit(Event(type="quick_replies", options=["Try again"]))
        except PreconditionFailed as exc:
            self._reply(emit, state, exc.reason, "short")
        except ContextTooLarge:
            self._reply(emit, state, TOO_LONG_REPLY)
        except Exception as exc:  # R45: the turn never fails
            log.error("turn failed kind=%s", type(exc).__name__)  # no message: may hold CV text
            self._reply(emit, state, ERROR_REPLY, "failed")
        finally:
            self._save(state)

    async def _dispatch(
        self, intent: Intent, state: SessionState, message: str, emit: Emit
    ) -> None:
        name = intent.intent
        text = intent.text or message
        if rules.refuses_tracked_changes(message) and name not in ("new_jd",):
            state.analysis_only = True
            self._reply(emit, state, rules.TRACKED_NO)
            return
        handler = getattr(self, f"_on_{name}", None)
        if handler is None:
            self._reply(emit, state, rules.REDIRECT_REPLY)
            return
        await handler(intent, state, text, emit)

    # -- inputs -----------------------------------------------------------------

    async def _on_new_cv(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        folder = self.ctx.settings.home_dir / "sessions" / state.session_id / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        copy = folder / Path(intent.path).name
        shutil.copyfile(intent.path, copy)  # never touch the user's file (hard rule 4)
        state.new_cv = str(copy)
        state.cv_path = str(copy)
        if getattr(self, "_has_jd", False):
            return  # the job post in the same message starts the analysis
        jd = state.jd_waiting or state.jd_text
        if jd:
            await self._analyze(state, jd, emit)
        else:
            self._reply(emit, state, rules.NEED_JD_REPLY)

    async def _on_new_jd(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        await self._analyze(state, text, emit)

    async def _on_pdf_upload(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        self._reply(emit, state, rules.PDF_REPLY)

    async def _on_unsupported_file(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        self._reply(emit, state, rules.OTHER_FILE_REPLY)

    async def _on_url_only(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        self._reply(emit, state, rules.URL_REPLY)

    async def _analyze(self, state: SessionState, jd: str, emit: Emit) -> None:
        state.interrupted = {"step": "analyze", "jd": jd}
        self._move(state, State.ANALYZING)
        emit(Event(type="progress", text="Reading your CV and the job post..."))
        current = [t for t in state.turns if t["role"] == "user"][-1:]
        try:
            out = await self._tool(state, "analyze", {"jd_text": jd, "cv_path": state.new_cv})
        except PreconditionFailed as exc:
            self._move(state, State.WAIT_INPUT)
            state.interrupted = None
            if "CV yet" in exc.reason:  # the job post came first: keep it for the CV
                state.jd_waiting = jd
                self._reply(emit, state, rules.NEED_CV_REPLY)
                return
            raise
        # The new job removed the earlier turns; the message that brought it stays.
        state.turns = state.turns or current
        if not out.ok:
            self._move(state, State.WAIT_INPUT)
            state.interrupted = None
            if out.status == "multiple_jobs":
                state.pending = {"kind": "job_choice", "options": out.titles}
                self._reply(emit, state, out.message + " Please paste just that job's text.")
                return
            self._reply(emit, state, out.message)
            return
        state.new_cv = None
        state.jd_waiting = None
        state.interrupted = None
        self._move(state, State.SHOW_RESULT)
        add_turn(state, "assistant", out.text[:300])
        view = out.view.model_dump(mode="json") if out.view else None
        emit(Event(type="reply", text=out.text, kind="results", data=view))
        confirm = [q for q in out.questions if "Does that cover" in q]
        if len(confirm) > rules.MAX_CONFIRM:
            confirm = [rules.partial_items([int(q.split(".", 1)[0]) for q in confirm])]
        extra = out.not_in_profile + confirm + out.conflicts
        if out.analysis_only:
            state.analysis_only = True
            extra.append(rules.ANALYSIS_ONLY)
        if extra:
            emit(Event(type="reply", text="\n".join(extra), kind="results"))
        gaps = (
            [i.number for i in out.view.items if i.group in ("partial", "missing")]
            if out.view
            else []
        )
        state.last_numbers = gaps
        if gaps:
            self._move(state, State.GAP_QA)
            emit(Event(type="quick_replies", options=GAP_QUICK))

    # -- gap answers ------------------------------------------------------------

    async def _on_answer(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        if not state.analyzed:
            if state.pending and state.pending.get("kind") == "letter":
                await self._letter(state, state.pending["which"], emit, company=text)
                return
            self._reply(
                emit,
                state,
                rules.NEED_CV_REPLY
                if state.jd_waiting
                else "Please paste a job post and upload your CV to start.",
            )
            return
        if state.pending and state.pending.get("kind") == "letter":
            await self._letter(state, state.pending["which"], emit, company=text)
            return
        if rules.is_title_change(text) and re.search(r"\btitle\b", text, re.I):
            self._reply(emit, state, rules.TITLE_REPLY)
            return
        state.interrupted = {"step": "answer", "text": text}
        out = await self._tool(state, "record_answers", {"message": text})
        state.interrupted = None
        state.skipped = sorted(set(state.skipped) | set(out.skipped))
        parts = []
        if out.saved:
            parts.append(
                f"Got it, noted {len(out.saved)} answer" + ("s." if len(out.saved) != 1 else ".")
            )
        parts += out.conflicts
        if out.clarification:
            parts.append(out.clarification)
        if out.score is not None:
            parts.append(f"Your score is now {out.score:g}/10.")
        if out.followup:
            # The model phrases the acknowledgement only; the follow-up question is built in
            # code and shown word for word (a rephrased question confused the live run).
            self._move(state, State.GAP_QA)
            ack = " ".join(parts)
            if ack:
                ack = await replies.compose(self.ctx.llm, "answers", ack, ack)
            text = f"{ack} {out.followup}".strip()
            if ack and len(text.split()) > replies.WORD_LIMIT:
                self._reply(emit, state, ack)  # the limit trims from the end: keep the question
                text = out.followup
            self._reply(emit, state, text)
            return
        if not out.remaining and not out.conflicts and not out.clarification:
            self._reply(emit, state, " ".join(parts) or "Thanks.")
            await self._propose(state, emit)
            return
        self._move(state, State.GAP_QA)
        if out.remaining:
            parts.append(
                f"You can still answer {', '.join(map(str, out.remaining))}, or say go ahead."
            )
        self._reply(emit, state, " ".join(parts))

    _on_skip = _on_answer

    async def _on_correct_fact(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        if rules.is_title_change(text) and re.search(r"\btitle\b", text, re.I):
            self._reply(emit, state, rules.TITLE_REPLY)
            return
        out = await self._tool(state, "correct_fact", {"message": text})
        if out.declined:
            self._reply(emit, state, rules.TITLE_REPLY)
        elif out.changed:
            score = f" Your score is now {out.score:g}/10." if out.score is not None else ""
            self._reply(
                emit,
                state,
                f"Thanks, updated: {out.changed}. I'll show it with the other changes.{score}",
            )
        else:
            self._reply(
                emit, state, "I didn't catch what to correct. Which job, and what should it say?"
            )

    async def _on_title_change(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        self._reply(emit, state, rules.TITLE_REPLY)

    # -- proposals and approval -------------------------------------------------

    async def _propose(self, state: SessionState, emit: Emit) -> None:
        if state.skipped and not state.skips_offered:  # PLAN 4.5: offered once more
            state.skips_offered = True
            numbers = ", ".join(map(str, state.skipped))
            self._move(state, State.GAP_QA)
            self._reply(
                emit,
                state,
                f"You skipped {numbers}. Want to answer any of them before I build? "
                "Or say go ahead.",
            )
            emit(Event(type="quick_replies", options=["Go ahead"]))
            return
        out = await self._tool(state, "propose_additions")
        if not out.items:
            notes = out.dropped + out.ask_where
            if notes:
                self._reply(emit, state, " ".join(notes))
            await self._build(state, emit)
            return
        self._show_proposals(state, out, emit)

    def _show_proposals(self, state: SessionState, out: Any, emit: Emit) -> None:
        lines = ["Here's what I'll add:"]
        lines += [
            f'  {i.number}. {i.location}: "{i.text}"'
            if i.kind != "correction"
            else f'  {i.number}. {i.location}: "{i.old_text}" to "{i.text}"'
            for i in out.items
        ]
        lines += out.dropped + out.ask_where
        lines.append(
            "I'll also reorder bullets and use the job's wording where your CV already says "
            "the same thing. OK?"
        )
        state.last_numbers = [i.number for i in out.items]
        self._move(state, State.PROPOSE_ADDITIONS)
        add_turn(state, "assistant", "proposed additions")
        items = [i.model_dump(mode="json") for i in out.items]
        emit(Event(type="reply", text="\n".join(lines), kind="additions", data={"items": items}))
        emit(Event(type="quick_replies", options=["Approve", "Edit"]))

    async def _on_approve(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        current = State(state.conv_state)
        if current in (State.SHOW_RESULT, State.GAP_QA):
            await self._propose(state, emit)
            return
        if current == State.PROPOSE_ADDITIONS:
            self._set_format(state, text)
            out = await self._tool(
                state,
                "approve_additions",
                {"message": text if "approv" in text.lower() else "approve"},
            )
            if out.problems:
                self._reply(emit, state, " ".join(out.problems))
                return
            await self._build(state, emit)
            return
        if state.pending and state.pending.get("kind") in ("forget", "delete"):
            await self._on_confirm(Intent(intent="confirm", option="yes"), state, text, emit)
            return
        self._reply(emit, state, "There's nothing waiting for approval right now.")

    async def _on_edit_request(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        current = State(state.conv_state)
        if current == State.PROPOSE_ADDITIONS:
            out = await self._tool(state, "approve_additions", {"message": text})
            lines = out.problems + [f'  {i.number}. {i.location}: "{i.text}"' for i in out.items]
            if out.approved:
                await self._build(state, emit)
                return
            state.last_numbers = [i.number for i in out.items]
            emit(
                Event(
                    type="reply", text="Updated:\n" + "\n".join(lines) + "\nOK?", kind="additions"
                )
            )
            emit(Event(type="quick_replies", options=["Approve", "Edit"]))
            return
        drops = [int(n) for n in _DROP.findall(text)]
        if drops and current in (State.DELIVERED, State.REVISING):
            state.drop_bullets = sorted(set(state.drop_bullets) | set(drops))
            self._move(state, State.REVISING)
            await self._build(state, emit)
            return
        if self.ctx.settings.agent and (current in AGENT_STATES or can_build(state)):
            if rules.is_title_change(text):  # declined in code before the loop
                self._reply(emit, state, rules.TITLE_REPLY)
                return
            await self._agent(state, text, emit)
            return
        self._reply(emit, state, rules.UNSUPPORTED_EDIT)

    # -- agent loop (Stage 10) ----------------------------------------------------

    async def _agent(self, state: SessionState, text: str, emit: Emit) -> None:
        """A change request the fixed paths cannot handle goes to the capped loop
        (conversation/agent.py). The ending is decided here, in code: the approval card when
        something new was recorded, one build after a rewording or removal, the question, the
        fixed decline text, or the fallback reply."""
        user_message = next(
            (t["text"] for t in reversed(state.turns) if t.get("role") == "user"), text
        )
        emit(Event(type="progress", text="Working on your change..."))

        async def call(name: str, payload: dict) -> Any:
            return await self._tool(state, name, payload)

        result = await run_loop(
            self.ctx.llm,
            self.ctx.settings,
            state,
            self.ctx.profile.load_fact_bank(),
            text,
            user_message,
            call,
        )
        self.last_agent = result
        log.info(
            "agent end=%s calls=%d model_calls=%d refused=%d",
            result.end,
            len(result.calls),
            result.model_calls,
            len(result.refused),
        )
        await self._agent_end(state, result, emit)

    async def _agent_end(self, state: SessionState, result: AgentResult, emit: Emit) -> None:
        if result.end == "decline":
            self._reply(emit, state, DECLINE_REPLIES[result.decline])
            return
        if result.end == "ask":
            self._reply(emit, state, result.question)
            return
        if result.saved or result.changed:
            if result.followup or result.clarification:
                self._move(state, State.GAP_QA)
                self._reply(emit, state, result.followup or result.clarification)
                return
            out = await self._tool(state, "propose_additions")
            if out.items:
                self._show_proposals(state, out, emit)
                return
            notes = out.dropped + out.ask_where
            self._reply(emit, state, " ".join(notes) or rules.AGENT_FALLBACK)
            return
        if result.notes:
            self._reply(emit, state, " ".join(result.notes))
        if result.end == "build" and result.build is not None:
            args = result.build
            if args.get("remove"):
                state.removed_additions = sorted(set(state.removed_additions) | set(args["remove"]))
            if args.get("drop_bullets"):
                state.drop_bullets = sorted(set(state.drop_bullets) | set(args["drop_bullets"]))
            if args.get("format"):
                state.format = args["format"]
            if State(state.conv_state) != State.BUILDING:
                self._move(state, State.REVISING)
            await self._build(
                state, emit, **({"keep_extra_page": True} if args.get("keep_extra_page") else {})
            )
            return
        if result.revised and can_build(state):
            if State(state.conv_state) != State.BUILDING:
                self._move(state, State.REVISING)
            await self._build(state, emit)
            return
        if not result.notes:
            self._reply(emit, state, rules.AGENT_FALLBACK)

    # -- building ---------------------------------------------------------------

    def _set_format(self, state: SessionState, text: str) -> None:
        found = {m.lower() for m in _FORMAT.findall(text)}
        if found == {"pdf"}:
            state.format = "pdf"
        elif found and found <= {"docx", "word"}:
            state.format = "docx"
        elif len(found) > 1:
            state.format = "both"

    async def _build(self, state: SessionState, emit: Emit, **extra: Any) -> None:
        if state.analysis_only:
            self._reply(emit, state, rules.ANALYSIS_ONLY)
            return
        state.interrupted = {"step": "build", "extra": extra}
        self._move(state, State.BUILDING)
        emit(Event(type="progress", text="Building your CV and checking the layout..."))
        payload = {"format": state.format, "drop_bullets": state.drop_bullets, **extra}
        if state.removed_additions:  # added lines removed after delivery stay removed
            payload["remove"] = sorted(set(state.removed_additions) | set(extra.get("remove", [])))
        out = await self._tool(state, "build_cv", payload)
        state.interrupted = None
        if out.status == "needs_user_choice":
            state.pending = {"kind": "page_budget", "options": out.options}
            options = [
                "Keep the extra page",
                *[f"Remove {o.split('.', 1)[0]}" for o in out.options],
            ]
            self._reply(
                emit, state, " ".join(out.notes) + "\n" + "\n".join(out.options), "additions"
            )
            emit(Event(type="quick_replies", options=options))
            return
        if out.status == "analysis_only":
            state.analysis_only = True
            self._reply(emit, state, rules.ANALYSIS_ONLY)
            return
        if out.status != "ok":
            self._move(state, State.SHOW_RESULT)
            self._reply(emit, state, " ".join(out.notes) or "I couldn't build the file this time.")
            return
        self._move(state, State.DELIVERED)
        state.pending = None
        pages = "page" if out.pages == 1 else "pages"
        note = " ".join(out.notes)
        done = f"Done. Still {out.pages} {pages}. {note}".strip()
        self._reply(emit, state, f"{done} Want a cover letter or an email for this job?")
        if out.preview:
            emit(Event(type="preview", path=out.preview))
        for path in (out.docx, out.pdf):
            if path:
                emit(Event(type="file", path=path))
        emit(Event(type="quick_replies", options=["Cover letter", "Email"]))

    async def _on_choose_option(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        pending = state.pending or {}
        choice = (intent.option or text).lower()
        if pending.get("kind") == "page_budget":
            numbers = [int(n) for n in re.findall(r"\d+", choice)]
            if "keep" in choice:
                await self._build(state, emit, keep_extra_page=True)
            elif numbers:
                await self._build(state, emit, remove=numbers)
            else:
                self._reply(
                    emit,
                    state,
                    "Keep the extra page, or remove one of the new lines (say its number)?",
                )
            return
        if pending.get("kind") == "job_choice":
            self._reply(
                emit, state, "Please paste just the text of the job you want, and I'll start."
            )
            return
        await self._on_confirm(intent, state, text, emit)

    async def _on_export(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        self._set_format(state, text)
        if State(state.conv_state) in (State.DELIVERED, State.REVISING, State.BUILDING):
            await self._build(state, emit)
        else:
            what = "DOCX and PDF" if state.format == "both" else state.format.upper()
            self._reply(emit, state, f"OK, I'll deliver {what} when it's ready.")

    async def _on_choose_format(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        state.format = intent.option if intent.option in ("docx", "pdf", "both") else state.format
        self._set_format(state, text)
        if State(state.conv_state) == State.PROPOSE_ADDITIONS:
            await self._on_approve(intent, state, "approve " + text, emit)
            return
        await self._on_export(intent, state, text, emit)

    # -- letters ----------------------------------------------------------------

    async def _letter(self, state: SessionState, which: str, emit: Emit, company: str = "") -> None:
        emit(
            Event(
                type="progress",
                text=f"Writing the {'cover letter' if which == 'cover_letter' else 'email'}...",
            )
        )
        out = await self._tool(state, which, {"company": company})
        if not out.ok:
            state.pending = {"kind": "letter", "which": which}
            self._reply(emit, state, out.question)
            return
        state.pending = None
        emit(Event(type="reply", text=out.text, kind=which))
        if out.file:
            emit(Event(type="file", path=out.file))

    async def _on_cover_letter(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        await self._letter(state, "cover_letter", emit, company=intent.option)

    async def _on_email(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        await self._letter(state, "email", emit, company=intent.option)

    # -- profile ----------------------------------------------------------------

    async def _on_profile_view(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        out = await self._tool(state, "profile_view")
        emit(Event(type="reply", text=out.summary, kind="profile"))

    async def _on_forget(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        skill = intent.option or re.sub(r"(?i)^\s*forget\s+(about\s+)?", "", text).strip(" .?!")
        state.pending = {"kind": "forget", "skill": skill}
        self._reply(emit, state, f"Forget everything you told me about {skill}?")
        emit(Event(type="quick_replies", options=["Yes", "No"]))

    async def _on_delete_profile(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        state.pending = {"kind": "delete"}
        self._reply(
            emit,
            state,
            "This deletes your stored CV, facts, answers and settings. Delete everything?",
        )
        emit(Event(type="quick_replies", options=["Yes, delete", "No"]))

    async def _on_profile_edit(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        await self._on_correct_fact(intent, state, text, emit)

    async def _on_confirm(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        pending = state.pending or {}
        yes = (intent.option or text).strip().lower().startswith(("y", "ok", "sure", "delete"))
        state.pending = None
        if pending.get("kind") == "forget":
            if yes:
                out = await self._tool(state, "forget", {"skill": pending["skill"]})
                self._reply(
                    emit,
                    state,
                    f"Done, I've forgotten {pending['skill']}."
                    if out.forgotten
                    else f"I had nothing stored about {pending['skill']}.",
                )
            else:
                self._reply(emit, state, "OK, I'll keep it.")
            return
        if pending.get("kind") == "delete":
            if yes:
                await self._tool(state, "delete_profile", {"confirm": True})
                self._move(state, State.WAIT_INPUT)
                self._reply(
                    emit,
                    state,
                    "Your profile is deleted. Upload a CV whenever you want to start again.",
                )
            else:
                self._reply(emit, state, "OK, nothing was deleted.")
            return
        if pending.get("kind") == "letter" and not yes:
            await self._letter(state, pending["which"], emit, company=text)
            return
        self._reply(emit, state, "OK.")

    # -- other ------------------------------------------------------------------

    async def _on_question(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        out = await self._tool(state, "career", {"question": text})
        answer = out.text or "I'd need to know more about your experience to answer that well."
        add_turn(state, "assistant", answer[:300])
        emit(Event(type="reply", text=replies.enforce(answer, "career"), kind="career"))

    async def _on_list_changes(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        if not state.change_list:
            self._reply(emit, state, "I haven't changed anything in your CV yet.")
            return
        emit(
            Event(
                type="reply",
                text="What I changed:\n" + "\n".join(f"- {c}" for c in state.change_list),
                kind="changes",
            )
        )

    async def _on_off_topic(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        self._reply(emit, state, rules.REDIRECT_REPLY)

    async def _on_stop(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        self._reply(emit, state, "Nothing is running right now.")

    async def _on_retry(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        step = state.interrupted
        if state.conv_state == State.PAUSED:
            self._move(state, State(state.paused_from or State.WAIT_INPUT))
        if not step:
            self._reply(emit, state, "There's nothing to try again right now.")
            return
        if step["step"] == "analyze":
            await self._analyze(state, step["jd"], emit)
        elif step["step"] == "answer":
            await self._on_answer(
                Intent(intent="answer", text=step["text"]), state, step["text"], emit
            )
        elif step["step"] == "build":
            await self._build(state, emit, **step.get("extra", {}))
