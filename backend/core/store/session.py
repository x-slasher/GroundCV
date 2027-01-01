"""Session state and session stores (R42): in memory (tests) and on disk (Stage 5: one folder
per session under GROUNDCV_HOME/sessions/, last-activity time, 24-hour expiry).

A session holds everything about the current job (PLAN 3.4): the JD, requirements, matches,
score, numbered items, session answers, proposals. A new JD replaces it.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Protocol

from pydantic import BaseModel, Field

from core import files
from core.schemas import (
    Answer,
    GapQuestion,
    Match,
    ProposedAddition,
    Requirement,
    ResultsView,
    ScoreResult,
)
from core.store.private import private_dir


class CorrectionRecord(BaseModel):
    fact_id: str
    field: str
    old: str
    new: str
    printed: bool


class Reading(BaseModel):
    """A finished analysis before any answer, kept so that the same CV and post give the same
    score again (core/reuse.py). Job data: deleted with the session, replaced by a new JD."""

    job_key: str
    match_key: str
    requirements: list[Requirement]
    matches: list[Match]
    score: float | None = None
    reason: str = ""


class SessionState(BaseModel):
    session_id: str = "default"
    chat_id: str | None = None  # the saved chat this conversation goes to (Stage 14)
    cv_path: str | None = None  # working copy inside the session folder
    jd_text: str | None = None
    company: str | None = None  # from the JD, for output file names
    reading: Reading | None = None
    requirements: list[Requirement] = Field(default_factory=list)
    original_matches: list[Match] = Field(default_factory=list)  # before any answer
    matches: list[Match] = Field(default_factory=list)
    score: ScoreResult | None = None
    view: ResultsView | None = None
    numbers: dict[str, int] = Field(default_factory=dict)  # requirement id -> item number
    count_other: dict[str, bool] = Field(default_factory=dict)
    count_ids: list[str] = Field(default_factory=list)
    answers: list[Answer] = Field(default_factory=list)  # this session's answers
    pending_followup: str | None = None  # requirement key awaiting a follow-up answer
    # What the last message asked, so a plain "yes" or "no" has a meaning: "count" (the extra
    # requirements) or "experience" (`asked_items`). Every item asked about is in `asked_before`.
    asked: str = ""
    asked_items: list[int] = Field(default_factory=list)
    asked_before: list[int] = Field(default_factory=list)
    questions: list[GapQuestion] = Field(default_factory=list)  # as numbered on screen
    focus: GapQuestion | None = None  # the question asked again after an unclear reply
    corrections: list[CorrectionRecord] = Field(default_factory=list)
    proposals: list[ProposedAddition] = Field(default_factory=list)
    approved: list[ProposedAddition] = Field(default_factory=list)
    removed_keys: list[str] = Field(default_factory=list)  # additions removed at approval
    # Conversation (Stage 5)
    conv_state: str = "WAIT_INPUT"
    paused_from: str | None = None  # state before a stop (R30, R54)
    interrupted: dict | None = None  # the step to rerun on "try again": {"step": ..., "args": ...}
    pending: dict | None = None  # an open question: {"kind": ..., "options": [...]}
    turns: list[dict] = Field(default_factory=list)  # last turns: {"role": ..., "text": ...}
    last_numbers: list[int] = Field(default_factory=list)  # item numbers last shown
    analysis_only: bool = False  # tracked changes refused (R10) or uneditable CV
    delivered: list[str] = Field(default_factory=list)  # files delivered
    drop_bullets: list[int] = Field(default_factory=list)  # CV bullets the user asked to drop
    new_cv: str | None = None  # an uploaded CV not analysed yet (path in the session folder)
    pdf_copy: str | None = None  # the Word copy of an uploaded PDF, waiting for the user's OK
    jd_waiting: str | None = None  # a job post received before the CV
    format: str = "both"  # docx, pdf or both
    skipped: list[int] = Field(default_factory=list)  # items skipped during gap Q&A
    skips_offered: bool = False  # skipped items were offered once more (PLAN 4.5)
    change_list: list[str] = Field(default_factory=list)  # changes in the delivered file
    # Stage 10: approved added lines the user removed after delivery (numbers), and rewordings
    # of approved lines ({"number", "old", "new"}). Both reset when lines are proposed again.
    removed_additions: list[int] = Field(default_factory=list)
    revisions: list[dict] = Field(default_factory=list)
    letters: list[str] = Field(default_factory=list)  # cover_letter, email: written for this job

    @property
    def analyzed(self) -> bool:
        return self.view is not None

    def new_job(self) -> None:
        """A new JD replaces everything about the previous job (PLAN 3.4), the conversation
        included: its turns hold the old job post and answers word for word."""
        keep = {
            "session_id": self.session_id,
            "chat_id": self.chat_id,
            "cv_path": self.cv_path,
            "format": self.format,
        }
        fresh = SessionState(**keep)
        for name in type(self).model_fields:
            setattr(self, name, getattr(fresh, name))


class SessionStore(Protocol):
    def get(self, session_id: str = "default") -> SessionState: ...

    def save(self, state: SessionState) -> None: ...

    def clear(self, session_id: str = "default") -> None: ...

    def readings(self, max_age_s: float) -> list[Reading]: ...


class MemorySessionStore:
    """One process, one active session per install (R41)."""

    def __init__(self) -> None:
        self._states: dict[str, SessionState] = {}

    def get(self, session_id: str = "default") -> SessionState:
        return self._states.setdefault(session_id, SessionState(session_id=session_id))

    def save(self, state: SessionState) -> None:
        self._states[state.session_id] = state

    def clear(self, session_id: str = "default") -> None:
        self._states.pop(session_id, None)

    def readings(self, max_age_s: float) -> list[Reading]:
        return [s.reading for s in self._states.values() if s.reading is not None]


STATE_FILE = "state.json"
BUSY_FILE = ".busy"


class StillOpen(OSError):
    """Stored data could not be deleted, because another program holds a file open."""

    def __init__(self) -> None:
        super().__init__(
            "Not everything could be deleted: one of the files is open in another program. "
            "Close it and try again."
        )


def lock_session(folder: Path) -> IO[bytes] | None:
    """Take the session's busy lock, shared by the web app, the terminal chat and the MCP server
    (R41). None while a step runs in another process."""
    folder.mkdir(parents=True, exist_ok=True)
    return files.try_lock(folder / BUSY_FILE)


def unlock_session(lock: IO[bytes]) -> None:
    files.unlock(lock)


class FileSessionStore:
    """Sessions on disk: GROUNDCV_HOME/sessions/<id>/state.json plus every job artifact
    (uploads, outputs, render folders) in the same folder, so cleanup removes all of it."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        private_dir(self.root)

    def folder(self, session_id: str = "default") -> Path:
        if not session_id.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid session id.")
        path = self.root / session_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get(self, session_id: str = "default") -> SessionState:
        state_file = self.root / session_id / STATE_FILE
        if state_file.is_file():
            return SessionState.model_validate_json(state_file.read_text(encoding="utf-8"))
        return SessionState(session_id=session_id)

    def save(self, state: SessionState) -> None:
        folder = self.folder(state.session_id)
        tmp = folder / (STATE_FILE + ".tmp")
        tmp.write_text(state.model_dump_json(), encoding="utf-8")
        tmp.replace(folder / STATE_FILE)
        touch(folder)

    def clear(self, session_id: str = "default") -> None:
        folder = self.root / session_id
        if folder.is_dir():
            for child in folder.iterdir():
                if child.name != BUSY_FILE:  # held by the step that asks for this
                    files.delete(child)
        shutil.rmtree(folder, ignore_errors=True)

    def readings(self, max_age_s: float) -> list[Reading]:
        """Finished readings in sessions that have not expired, newest first. Looking at one
        does not count as activity, so it never lives longer because of this."""
        now = time.time()
        found: list[tuple[float, Reading]] = []
        for state_file in self.root.glob(f"*/{STATE_FILE}"):
            at = last_activity(state_file.parent)
            if now - at > max_age_s:
                continue  # expired, waiting for the next cleanup
            try:
                raw = json.loads(state_file.read_text(encoding="utf-8")).get("reading")
                if raw:
                    found.append((at, Reading.model_validate(raw)))
            except (OSError, ValueError, AttributeError):
                continue  # deleted a moment ago, or from an older version
        return [r for _, r in sorted(found, key=lambda x: x[0], reverse=True)]

    def clear_job(self, session_id: str = "default", keep: Sequence[Path] = ()) -> None:
        """A new JD: remove everything about the previous job but keep the session, and the
        folders that hold the files in `keep` (just attached)."""
        folder = self.root / session_id
        if not folder.exists():
            return
        for child in folder.iterdir():
            if child.name in (STATE_FILE, ACTIVITY_FILE, "uploads", BUSY_FILE):
                continue
            if any(child in path.parents for path in keep):
                continue
            files.delete(child)


ACTIVITY_FILE = ".last_activity"


def touch(folder: Path) -> None:
    (folder / ACTIVITY_FILE).write_text(json.dumps({"at": time.time()}), encoding="utf-8")


def last_activity(folder: Path) -> float:
    marker = folder / ACTIVITY_FILE
    try:
        return float(json.loads(marker.read_text(encoding="utf-8"))["at"])
    except (OSError, ValueError, KeyError):
        return folder.stat().st_mtime if folder.exists() else 0.0
