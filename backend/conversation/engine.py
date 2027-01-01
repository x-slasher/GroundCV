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
import logging
import re
import secrets
import sqlite3
import traceback
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from typing import IO, Any, Literal

from pydantic import BaseModel

import core.tracing as tracing
from conversation import reply as replies
from conversation import rules, wording
from conversation.agent import AGENT_STATES, AgentResult, can_build, cv_bullets, run_loop
from conversation.context import add_turn, rewrite_references
from conversation.router import (
    CONFIRM_KINDS,
    COPY_KIND,
    Intent,
    copy_reply,
    refuses_copy,
    route,
    says_yes,
)
from conversation.states import State
from core.budget import ContextTooLarge
from core.llm import LLMError
from core.store.session import SessionState, StillOpen, lock_session, unlock_session
from core.tools import (
    PreconditionFailed,
    ToolContext,
    bare_reply,
    call_tool,
    copy_limited,
    declines,
    plain_name,
)

log = logging.getLogger(__name__)

BUSY_REPLY = "I'm still working on the last step."
STOPPED_REPLY = "Stopped. Want me to try again?"
FAILED_REPLY = "I couldn't reach the language model just now. Say \"try again\" when you're ready."
TOO_LONG_REPLY = "That message is too long for me to read in one go. Could you send it in parts?"
ERROR_REPLY = 'Something went wrong on my side. Your work is saved; say "try again" to retry.'
FAULT_REPLY = "Something went wrong on my side. Your work is saved; please send your message again."
COUNT_QUICK = "Count them"
NONE_QUICK = "I have none of the missing ones"
BUILD_QUICK = "Go ahead"
COPY_QUICK = ["Yes, use it", "No"]
_DROP = re.compile(r"\b(?:drop|remove|delete)\s+bullet\s+(\d+)", re.I)
_FORMAT = re.compile(r"\b(pdf|docx|word)\b", re.I)
_EDITS = re.compile(r"\b(?:remove|drop|delete|change)\s+\d", re.I)
COMMAND_MAX_WORDS = 40  # a longer message is a text, not a command about tracked changes
NOT_APPROVED_REPLY = (
    "These lines still wait for your OK. Say approve to add them, or tell me what to change."
)
_APPROVAL = (
    r"(?:approved?|go(?:\s+ahead)?|continue|proceed|ok(?:ay)?|yes|yeah|yep|yup|sure|fine|good|"
    r"great|perfect|happy\s+with|do\s+it|"
    r"(?:build|make|create|generate|use|add|keep)\s+(?:it|them|these|those|all|the|my))"
)
_APPROVES = re.compile(rf"\b{_APPROVAL}\b", re.I)
_DISAPPROVES = re.compile(
    rf"(?:\b(?:don'?t|do\s+not|never|not|cannot|can'?t)\s+(?:\w+\s+){{0,2}}{_APPROVAL}\b)"
    r"|\bunhappy\b",
    re.I,
)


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
    message_id: int | None = None  # the saved message, when chats are saved (Stage 14)


class StepFailed(Exception):
    pass


Emit = Callable[[Event], None]


@contextlib.contextmanager
def _not_saved_is_fine() -> Iterator[None]:
    """A chat that can't be written (disk full, database busy) never stops the reply."""
    try:
        yield
    except (OSError, sqlite3.Error) as exc:
        log.warning("chat not saved kind=%s", type(exc).__name__)


def _place(exc: BaseException) -> str:
    """File and line where an error was raised, for the log."""
    frames = traceback.extract_tb(exc.__traceback__)
    return f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"


def _last_message(state: SessionState) -> str:
    """The user's latest message as they sent it."""
    return next((t["text"] for t in reversed(state.turns) if t.get("role") == "user"), "")


def _user_approves(text: str) -> bool:
    """The user's own words accept the lines shown. The model's reading alone never does."""
    text = text.replace("\u2019", "'")
    return bool(_APPROVES.search(text)) and not _DISAPPROVES.search(text)


def _deletes(pending: dict | None) -> bool:
    return (pending or {}).get("kind") in CONFIRM_KINDS


# "Remove only the first": a yes to some of the bullets shown, not to all of them.
_SOME_OF_THEM = re.compile(
    r"\d|\b(?:only|except|other\s+than|apart\s+from|first|second|third|last|one)\b", re.I
)


def _confirmed(pending: dict, text: str) -> bool:
    """The user's own words say yes to the whole question."""
    some = pending.get("kind") == "drop_bullets" and _SOME_OF_THEM.search(text)
    return says_yes(text) and not some


def _confirm_question(pending: dict) -> str:
    if pending["kind"] == "drop_bullets":
        what = "this bullet" if len(pending["lines"]) == 1 else "these bullets"
        return f"This removes {what} of your own CV:\n" + "\n".join(pending["lines"]) + "\nRemove?"
    if pending["kind"] == "forget":
        return f"Forget everything you told me about {pending['skill']}?"
    return (
        "This deletes your stored CV, facts, answers, settings and saved chats. Delete everything?"
    )


def _post(state: SessionState) -> str | None:
    return state.jd_waiting or state.jd_text


class Engine:
    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self._running: dict[str, asyncio.Task] = {}
        self._tasks: set[asyncio.Task] = set()  # a step may outlive its reader (Stage 14)
        self._busy: set[str] = set()
        self._has_jd = self._only = False  # about the message being handled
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
        self,
        session_id: str,
        message: str,
        attachments: Sequence[str] = (),
        new_chat: bool = False,
    ) -> AsyncIterator[Event]:
        """Run one message. The step owns the session's lock, not this reader: when the page is
        closed or reloaded the step still finishes, is saved, and keeps the session busy."""
        queue: asyncio.Queue[Event | None] = asyncio.Queue()
        step = self._step(session_id, message, list(attachments), new_chat, queue.put_nowait)
        task = asyncio.create_task(step)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(lambda _: queue.put_nowait(None))
        while True:
            event = await queue.get()
            if event is None:
                break
            yield event
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _step(
        self, session_id: str, message: str, attachments: list[str], new_chat: bool, emit: Emit
    ) -> None:
        with self._exclusive(session_id) as free:
            if not free:
                emit(Event(type="reply", text=BUSY_REPLY, kind="busy"))
                return
            self._running[session_id] = asyncio.current_task()  # type: ignore[assignment]
            try:
                if new_chat:
                    self._new_chat(session_id, attachments)
                chat_id = self._saved_chat(session_id, message, attachments)
                before = _post(self._load(session_id))
                await self._turn(session_id, message, attachments, self._saving(chat_id, emit))
                post = _post(self._load(session_id))
                if chat_id and post and post != before:  # never a post from an unsaved step
                    with _not_saved_is_fine():
                        self.ctx.history.set_job(chat_id, post)
            finally:
                self._running.pop(session_id, None)

    # -- saved chats (Stage 14) -------------------------------------------------

    def _new_chat(self, session_id: str, attachments: Sequence[str] = ()) -> None:
        """Start the job afresh. The CV and the stored answers stay; the old chat is saved."""
        clear_job = getattr(self.ctx.sessions, "clear_job", None)
        if clear_job is not None:
            clear_job(session_id, keep=[Path(p) for p in attachments])
        state = self._load(session_id)
        new_cv = state.new_cv  # uploaded but not read yet: it is for the next job
        pdf_copy = state.pdf_copy  # the same, and it still needs the user's yes
        state.new_job()
        state.new_cv, state.pdf_copy = new_cv, pdf_copy
        state.chat_id = None
        self._save(state)

    def _saved_chat(self, session_id: str, message: str, attachments: Sequence[str]) -> str | None:
        """The chat this step is saved to, started with its first message. None when chats are
        not saved."""
        history = self.ctx.history
        if history is None or not self.ctx.saves_chats:
            return None
        too_long = len(message) > self.ctx.settings.max_message_chars  # not stored, not read
        names = [Path(p).name for p in attachments]
        with _not_saved_is_fine():
            state = self._load(session_id)
            if not history.exists(state.chat_id):
                state.chat_id = history.start("" if too_long else message or ", ".join(names))
                self._save(state)
            assert state.chat_id is not None
            text = "" if too_long else message
            if text.strip() or names:
                history.add(state.chat_id, "user", text, data={"files": names} if names else None)
            return state.chat_id
        return None

    def _saving(self, chat_id: str | None, emit: Emit) -> Emit:
        """`emit` that also saves. A chat that can't be written never stops the reply."""
        history = self.ctx.history
        if history is None or chat_id is None:
            return emit

        def save(event: Event) -> None:
            with _not_saved_is_fine():
                if event.type == "reply":
                    event.message_id = history.add(
                        chat_id, "assistant", event.text, event.kind, event.data
                    )
                elif event.type in ("file", "preview") and event.path:
                    history.add_file(chat_id, event.type, Path(event.path))
                elif event.type == "quick_replies":
                    history.add(chat_id, "quick_replies", data={"options": event.options})
            emit(event)

        return save

    async def delete_chat(self, chat_id: str, session_id: str = "default") -> bool | None:
        """Delete a saved chat, and the current job when it belongs to it. None when a step is
        running, False when there is no such chat."""
        with self._exclusive(session_id) as free:
            if not free:
                return None
            if self.ctx.history is None or not self.ctx.history.delete(chat_id):
                return False
            if self._load(session_id).chat_id == chat_id:
                self._new_chat(session_id)
            return True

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
            unlock_session(lock)

    def _lock(self, session_id: str) -> IO[bytes] | None:
        """A lock file in the session folder, so the terminal chat and the web server share
        one busy state (R41). None when another process holds it."""
        return lock_session(self.ctx.settings.home_dir / "sessions" / session_id)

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
        asked = state.pending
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
            if not any(i.intent in ("answer", "skip") for i in intents):
                state.asked, state.asked_items = "", []  # a later "yes" answers something else
            self._has_jd = any(i.intent == "new_jd" for i in intents)
            self._only = len(intents) == 1
            if any(i.intent == "pdf_upload" for i in intents):  # the post waits for the copy's yes
                posts = [i.text or message for i in intents if i.intent == "new_jd"]
                state.jd_waiting = posts[-1] if posts else state.jd_waiting
                intents = [i for i in intents if i.intent != "new_jd"]
            if _deletes(state.pending) and not any(i.intent == "confirm" for i in intents):
                state.pending = None  # a later "go ahead" answers something else
            shown = state.conv_state == State.PROPOSE_ADDITIONS
            asked = state.pending
            for intent in intents:
                # What this turn only just asked or showed waits for the user's next message.
                if intent.intent == "confirm" and state.pending != asked:
                    continue
                if (
                    intent.intent in ("approve", "edit_request")
                    and state.conv_state == State.PROPOSE_ADDITIONS
                    and not shown
                ):
                    continue
                await self._dispatch(intent, state, message, emit)
            self._keep_copy_open(state, asked, emit)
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
            self._keep_copy_open(state, asked, emit)
        except StillOpen as exc:
            self._reply(emit, state, str(exc), "short")
        except ContextTooLarge:
            self._reply(emit, state, TOO_LONG_REPLY)
        except Exception as exc:  # R45: the turn never fails
            # The place, but no message: that may hold CV text.
            log.error("turn failed kind=%s at=%s", type(exc).__name__, _place(exc))
            self._reply(emit, state, ERROR_REPLY if state.interrupted else FAULT_REPLY, "failed")
        finally:
            self._save(state)

    async def _dispatch(
        self, intent: Intent, state: SessionState, message: str, emit: Emit
    ) -> None:
        name = intent.intent
        text = intent.text or message
        if (
            name not in ("new_cv", "new_jd", "pdf_upload")
            and not self._has_jd  # the words of a job post are no command
            and len(message.split()) <= COMMAND_MAX_WORDS
            and rules.refuses_tracked_changes(message)
        ):
            state.analysis_only = True
            self._reply(emit, state, rules.TRACKED_NO)
            return
        handler = getattr(self, f"_on_{name}", None)
        if handler is None:
            self._reply(emit, state, rules.REDIRECT_REPLY)
            return
        await handler(intent, state, text, emit)

    # -- inputs -----------------------------------------------------------------

    async def _copy_upload(self, state: SessionState, path: str) -> str:
        """The app's own copy of an uploaded file; the user's file is only read (hard rule 4)."""
        folder = self.ctx.settings.home_dir / "sessions" / state.session_id / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        copy = folder / Path(path).name
        limit = self.ctx.settings.max_upload_mb
        if not await asyncio.to_thread(copy_limited, Path(path), copy, limit * 1024 * 1024):
            # Stops the turn, so a job post sent with it is not scored against an older CV.
            raise PreconditionFailed(f"I can't use that file. A CV can be {limit} MB at most.")
        return str(copy)

    async def _on_new_cv(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        copy = await self._copy_upload(state, intent.path)
        self._drop_pdf_copy(state)
        await self._use_cv(state, copy, emit)

    async def _use_cv(self, state: SessionState, copy: str, emit: Emit) -> None:
        state.new_cv = copy
        state.cv_path = copy
        if self._has_jd:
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
        self._drop_pdf_copy(state)  # a question about an earlier PDF ends here
        if not state.jd_waiting and (state.interrupted or {}).get("step") == "analyze":
            state.jd_waiting = state.interrupted["jd"]  # its analysis never finished
        await self._read_pdf(state, await self._copy_upload(state, intent.path), emit)

    # -- a PDF CV (Stage 19) ------------------------------------------------------

    async def _read_pdf(self, state: SessionState, pdf: str, emit: Emit) -> None:
        """Make the Word copy and show it. Nothing uses it before the user's own yes."""
        state.interrupted = {"step": "read_pdf", "path": pdf}
        emit(Event(type="progress", text="Reading your PDF..."))
        try:
            out = await self._tool(state, "read_pdf", {"path": pdf})
        except PreconditionFailed as exc:
            state.interrupted = None
            if ".docx" in exc.reason:
                raise
            raise PreconditionFailed(f"{exc.reason} {rules.DOCX_INSTEAD}") from None
        state.interrupted = None
        state.pdf_copy = out.docx
        text = rules.copy_made(out.hidden_chars, bool(state.jd_waiting))
        self._ask_about_copy(state, text, emit, preview=out.preview)

    def _ask_about_copy(
        self,
        state: SessionState,
        text: str,
        emit: Emit,
        *,
        show: bool = True,
        preview: str | None = None,
    ) -> None:
        # The id tells a question asked in this turn from the one the user is replying to.
        state.pending = {"kind": COPY_KIND, "id": secrets.token_hex(4), "fresh": True}
        self._reply(emit, state, text)
        if show:
            emit(Event(type="file", path=state.pdf_copy))
        if preview:
            emit(Event(type="preview", path=preview))
        emit(Event(type="quick_replies", options=COPY_QUICK))

    def _drop_pdf_copy(self, state: SessionState) -> None:
        state.pdf_copy = None
        if (state.pending or {}).get("kind") == COPY_KIND:
            state.pending = None

    def _keep_copy_open(self, state: SessionState, asked: dict | None, emit: Emit) -> None:
        """After a message about something else the question about the copy is still open. Before
        the first analysis it is asked again; later the job's own questions come first, so a plain
        "yes" or "go ahead" is theirs and only a reply that names the copy is for the copy."""
        if not state.pdf_copy:
            return
        pending = state.pending or {}
        if pending and (pending.get("kind") != COPY_KIND or pending != asked):
            return  # another question is open, or the copy was asked about in this turn
        if state.view is None:
            self._ask_about_copy(state, rules.COPY_REMINDER, emit, show=False)
        else:
            state.pending = {"kind": COPY_KIND, "id": secrets.token_hex(4), "fresh": False}

    async def _answer_about_copy(self, state: SessionState, text: str, emit: Emit) -> None:
        """Only the user's own words decide; the model's reading alone never does."""
        said = _last_message(state) or text
        answer = copy_reply(said, state)
        copy = state.pdf_copy
        if answer == "yes" and copy:
            self._drop_pdf_copy(state)
            await self._use_cv(state, copy, emit)
        elif answer == "no" or refuses_copy(said, state):
            self._drop_pdf_copy(state)
            stored = state.jd_waiting and self.ctx.profile.load_base_cv() is not None
            more = f" {rules.COPY_NO_POST_WAITS}" if stored else ""
            self._reply(emit, state, rules.COPY_NO + more)
        else:
            self._ask_about_copy(state, rules.COPY_FIX, emit, show=False)

    async def _on_unsupported_file(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        self._reply(emit, state, rules.OTHER_FILE_REPLY)

    async def _on_url_only(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        self._reply(emit, state, rules.URL_REPLY)

    async def _analyze(self, state: SessionState, jd: str, emit: Emit) -> None:
        if state.pdf_copy:  # never scored against an older CV while the copy waits for a yes
            state.jd_waiting = jd
            self._ask_about_copy(state, f"{rules.COPY_JD_WAITS} {rules.COPY_QUESTION}", emit)
            return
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
        # Kept until the whole result is out, so "try again" works if a later part fails.
        state.interrupted = {"step": "analyze", "jd": jd}
        self._move(state, State.SHOW_RESULT)
        # The card shows the score and the list. What it means and what to do next follow as a
        # message, so the questions are not repeated in the card.
        assert out.view is not None
        card = out.view.model_copy(update={"other_question": "", "closing": ""})
        emit(Event(type="reply", text=out.card, kind="results", data=card.model_dump(mode="json")))
        if out.analysis_only:
            state.analysis_only = True
        talk, state.questions = wording.opening(
            out.view,
            out.told_no,
            can_build=not out.analysis_only,
        )
        others = bool(out.view.group("other"))
        extra = [*out.conflicts, talk, *([rules.ANALYSIS_ONLY] if out.analysis_only else [])]
        talk = "\n\n".join(e for e in extra if e)
        add_turn(state, "assistant", talk)
        emit(Event(type="reply", text=talk, kind="results"))
        asked = [n for q in state.questions for n in q.items]
        missing = [n for n in asked if n in {i.number for i in out.view.group("missing")}]
        state.asked = "count" if others else "experience" if missing else ""
        state.asked_items = missing  # a plain "no" is about these, never a partial match
        state.asked_before = asked
        gaps = [i.number for i in out.view.items if i.group in ("partial", "missing")]
        state.last_numbers = gaps
        if gaps:
            self._move(state, State.GAP_QA)
        options = [COUNT_QUICK] if others else []
        if any(i.group == "missing" and i.number not in out.told_no for i in out.view.items):
            options.append(NONE_QUICK)
        if not out.analysis_only:
            options.append(BUILD_QUICK)
        if options:
            emit(Event(type="quick_replies", options=options))
        state.interrupted = None

    # -- gap answers ------------------------------------------------------------

    async def _on_answer(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        if not state.analyzed:
            if state.pending and state.pending.get("kind") == "letter":
                await self._letter(state, state.pending["which"], emit, company=text)
                return
            if state.pdf_copy:
                return  # the question about the copy follows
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
        names = {i.number: plain_name(i.text) for i in state.view.items} if state.view else {}
        skipped = [names[n] for n in out.skipped if n in names]
        if said := wording.noted(out.noted, out.declined, skipped):
            parts.append(said)
        if out.count == "all" or (out.counted and not out.count):
            parts.append(wording.counted(out.counted))
        elif out.count == "none":
            parts.append("OK, I'll leave them out of your score.")
        parts += out.conflicts
        if out.clarification:
            parts.append(out.clarification)
        if out.saved or out.count or out.counted:
            parts.append(wording.score_line(out.score_before, out.score))
        plain = not (out.conflicts or out.clarification or out.count or out.counted or skipped)
        if self.ctx.settings.natural_replies and plain and said and out.saved:
            facts = " ".join(p for p in parts if p)
            yes = [n.split(" at ")[0] for n in out.noted]
            parts = [await replies.acknowledge(self.ctx.llm, facts, yes, out.declined, text)]
        if out.unclear_yes:
            self._move(state, State.GAP_QA)
            state.asked = "experience"
            self._reply(emit, state, "Great. Which one, where did you use it, and what did you do?")
            return
        if out.followup:
            # Built in code: a rephrased question or a chatty lead-in confused the live runs.
            self._move(state, State.GAP_QA)
            text = " ".join([*parts, out.followup])
            self._reply(emit, state, text)
            return
        if not out.remaining and not out.conflicts and not out.clarification:
            self._reply(emit, state, " ".join(parts) or "Thanks.")
            await self._propose(state, emit)
            return
        self._move(state, State.GAP_QA)
        # One question at a time: a conflict or an unclear part comes before the next step.
        if out.remaining and not out.conflicts and not out.clarification:
            assert state.view is not None
            talk, question = wording.next_question(
                state.view, out.remaining, state.asked_before, state.questions
            )
            parts.append(talk)
            if question:
                state.questions = [*state.questions, question]
            asked = [n for q in state.questions if not q.answered for n in q.items]
            missing = {i.number for i in state.view.group("missing")}
            state.asked = "experience" if asked else ""
            state.asked_items = [n for n in asked if n in missing]
            state.asked_before = sorted({*state.asked_before, *asked})
        self._reply(emit, state, " ".join(p for p in parts if p))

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
            f"I'll also {'reorder bullets and ' if out.reorders else ''}use the job's wording "
            "where your CV already says the same thing. OK?"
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
            if not _user_approves(_last_message(state) or text):
                self._reply(emit, state, NOT_APPROVED_REPLY)
                emit(Event(type="quick_replies", options=["Approve", "Edit"]))
                return
            self._set_format(state, text)
            # "remove 2, approve the rest" has its own step for the 2.
            own = "approv" in text.lower() and (self._only or not _EDITS.search(text))
            out = await self._tool(
                state, "approve_additions", {"message": text if own else "approve"}
            )
            if out.problems:
                self._reply(emit, state, " ".join(out.problems))
                return
            await self._build(state, emit)
            return
        self._reply(emit, state, "There's nothing waiting for approval right now.")

    async def _on_edit_request(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        current = State(state.conv_state)
        if current == State.PROPOSE_ADDITIONS:
            before = [(i.number, i.text) for i in state.proposals]
            out = await self._tool(state, "approve_additions", {"message": text})
            same = [(i.number, i.text) for i in out.items] == before
            if same and not out.approved and not out.problems:
                if not rules.tells_experience(text):
                    self._reply(emit, state, rules.HOW_TO_EDIT)
                    return
                known = list(state.answers)  # something new, not a change to these lines
                await self._on_answer(intent, state, text, emit)
                if state.answers == known and state.conv_state == State.GAP_QA:
                    self._move(state, State.PROPOSE_ADDITIONS)  # these lines still wait
                return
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
            said = _last_message(state) or text
            short = len(said.split()) <= COMMAND_MAX_WORDS
            if short and set(drops) <= {int(n) for n in _DROP.findall(said)}:
                await self._rebuild(state, {"drop_bullets": drops}, emit)
            else:  # the model's words, not the user's
                self._ask_to_drop(state, {"drop_bullets": drops}, emit)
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
        user_message = _last_message(state) or text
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
        noted = "I saved what you told me. " if result.saved or result.changed else ""
        if result.end == "decline":
            self._reply(emit, state, noted + DECLINE_REPLIES[result.decline])
            return
        if result.end == "ask":
            self._reply(emit, state, noted + result.question)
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
            if set(result.build.get("drop_bullets", [])) - set(state.drop_bullets):
                self._ask_to_drop(state, result.build, emit, revised=result.revised)
            else:
                await self._rebuild(state, result.build, emit)
            return
        if result.revised and can_build(state):
            if State(state.conv_state) != State.BUILDING:
                self._move(state, State.REVISING)
            await self._build(state, emit)
            return
        if not result.notes:
            self._reply(emit, state, rules.AGENT_FALLBACK)

    def _ask_to_drop(
        self, state: SessionState, args: dict, emit: Emit, *, revised: bool = False
    ) -> None:
        """Show the CV's own bullets a rebuild would take out and wait for a yes. The model
        picked them, and it also reads the job post."""
        new = set(args["drop_bullets"]) - set(state.drop_bullets)
        bullets = cv_bullets(self.ctx.profile.load_fact_bank())
        lines = [f'  {n}. {at + ": " if at else ""}"{text}"' for n, at, text in bullets if n in new]
        if len(lines) < len(new):
            self._reply(emit, state, rules.AGENT_FALLBACK)
            return
        state.pending = {"kind": "drop_bullets", "args": args, "lines": lines, "revised": revised}
        self._reply(emit, state, _confirm_question(state.pending))
        emit(Event(type="quick_replies", options=["Yes", "No"]))

    async def _rebuild(self, state: SessionState, args: dict, emit: Emit) -> None:
        """Build again with the changes of one request."""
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
        if out.base_pages and out.pages != out.base_pages:
            way = "down" if out.pages < out.base_pages else "up"
            done = [f"Done. {out.pages} {pages}, {way} from {out.base_pages}."]
        else:
            done = [f"Done. Still {out.pages} {pages}."]
        if out.change_list or not state.approved:
            done.append(wording.built(out.change_list))
        done += out.notes
        if len(out.change_list) > 1:
            done.append('Ask "what did you change?" to see each one.')
        done.append("Want a cover letter or an email for this job?")
        self._reply(emit, state, " ".join(done))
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
        pending = state.pending or {}
        suggested = pending.get("suggested", "") if pending.get("kind") == "letter" else ""
        if pending.get("kind") == "letter" and declines(company):
            if suggested and bare_reply(company) == "no" and len(company.split()) == 1:
                state.pending = {"kind": "letter", "which": which, "suggested": ""}
                self._reply(emit, state, 'Which company is it, then? Say "skip" to leave it out.')
                return
            state.pending = None
            self._reply(emit, state, "OK, I'll leave it. Ask me any time if you change your mind.")
            return
        if bare := bare_reply(company):  # "yes" to the company offered with the question
            company = suggested if bare == "yes" else ""
        label = "cover letter" if which == "cover_letter" else "email"
        emit(Event(type="progress", text=f"Writing the {label}..."))
        out = await self._tool(state, which, {"company": company, "suggested": suggested})
        if not out.ok:
            state.pending = {"kind": "letter", "which": which, "suggested": out.suggested}
            self._reply(emit, state, out.question)
            if out.suggested:
                emit(Event(type="quick_replies", options=[out.suggested]))
            return
        state.pending = None
        emit(Event(type="reply", text=out.text, kind=which))
        if out.file:
            emit(Event(type="file", path=out.file))
        whom = f" for {out.company}" if out.company else ""
        if which not in state.letters:
            state.letters.append(which)
        other_kind = "email" if which == "cover_letter" else "cover_letter"
        other = other_kind.replace("_", " ")
        offer = "" if other_kind in state.letters else f" Want the {other} too?"
        self._reply(
            emit,
            state,
            f"That's your {label}{whom}. It only uses what your CV and your answers show, so read "
            f"it through and add your own touch.{offer}",
        )
        if offer:
            emit(Event(type="quick_replies", options=[other.capitalize()]))

    async def _on_cover_letter(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        if rules.is_letter_edit(text):
            self._reply(emit, state, rules.OUT_OF_SCOPE_REPLY)
            return
        await self._letter(state, "cover_letter", emit, company=intent.option)

    async def _on_email(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        if rules.is_letter_edit(text):
            self._reply(emit, state, rules.OUT_OF_SCOPE_REPLY)
            return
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
        self._reply(emit, state, _confirm_question(state.pending))
        emit(Event(type="quick_replies", options=["Yes", "No"]))

    async def _on_delete_profile(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        state.pending = {"kind": "delete"}
        self._reply(emit, state, _confirm_question(state.pending))
        emit(Event(type="quick_replies", options=["Yes, delete", "No"]))

    async def _on_profile_edit(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        await self._on_correct_fact(intent, state, text, emit)

    async def _on_confirm(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        pending = state.pending or {}
        if pending.get("kind") == COPY_KIND:
            await self._answer_about_copy(state, text, emit)
            return
        yes = (intent.option or text).strip().lower().startswith(("y", "ok", "sure", "delete"))
        if yes and _deletes(pending) and not _confirmed(pending, _last_message(state) or text):
            self._reply(emit, state, _confirm_question(pending))
            emit(Event(type="quick_replies", options=["Yes", "No"]))
            return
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
        if pending.get("kind") == "drop_bullets":
            args = pending["args"]
            if not yes:
                args = {k: v for k, v in args.items() if k != "drop_bullets"}
                more = bool(args) or pending["revised"]
                done = "OK, I'll keep your bullets."
                self._reply(emit, state, done + (" I'll do the rest." if more else ""))
                if not more:
                    return
            await self._rebuild(state, args, emit)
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

    async def _on_thanks(self, intent: Intent, state: SessionState, text: str, emit: Emit) -> None:
        if State(state.conv_state) == State.DELIVERED:
            nudge = "Good luck with it. I can write a cover letter or an email if you'd like one."
        elif state.view is not None:
            nudge = "When you're ready, say \"go ahead\" and I'll tailor your CV."
        else:
            nudge = "Send me your CV and a job post whenever you're ready."
        self._reply(emit, state, f"You're welcome. {nudge}")

    async def _on_question(
        self, intent: Intent, state: SessionState, text: str, emit: Emit
    ) -> None:
        if state.view is not None and wording.SCORE_QUESTION.search(text):
            told_no = [a.item_number for a in state.answers if a.status == "no" and a.item_number]
            self._reply(emit, state, wording.explain_score(state.view, told_no))
            return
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
        if step["step"] == "read_pdf":
            await self._read_pdf(state, step["path"], emit)
        elif step["step"] == "analyze":
            await self._analyze(state, step["jd"], emit)
        elif step["step"] == "answer":
            await self._on_answer(
                Intent(intent="answer", text=step["text"]), state, step["text"], emit
            )
        elif step["step"] == "build":
            await self._build(state, emit, **step.get("extra", {}))
