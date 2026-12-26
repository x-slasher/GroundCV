"""Saved chats (Stage 14, DECISIONS 49): SQLite at GROUNDCV_HOME/history.db, with copies of the
delivered files in GROUNDCV_HOME/history/<chat id>/.

Kept until the user deletes them; session clean-up never touches them. Everything here is CV and
job text, so the files are owner-only and logs hold ids and counts only (hard rule 6).
"""

from __future__ import annotations

import contextlib
import json
import logging
import secrets
import shutil
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core import files
from core.config import Settings
from core.jd import company_name, role_title
from core.store.private import private_dir, private_file
from core.store.session import StillOpen

log = logging.getLogger(__name__)

DB_NAME = "history.db"
FILES_NAME = "history"
TITLE_MAX = 80
SAVE_SETTING = "save_chats"  # in the profile's settings; on unless the user turned it off
_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT NOT NULL,
  title_from TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
  post TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT,
  chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE, role TEXT NOT NULL,
  kind TEXT NOT NULL, text TEXT NOT NULL, data TEXT, created TEXT NOT NULL,
  rating TEXT NOT NULL DEFAULT '', better TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, id);
"""

Rating = Literal["", "good", "wrong"]
TitleFrom = Literal["message", "job", "user"]
_RANK = {"message": 0, "job": 1, "user": 2}


class ChatInfo(BaseModel):
    id: str
    title: str
    created: str
    updated: str


class SavedMessage(BaseModel):
    id: int
    role: str  # user, assistant, file, preview, quick_replies
    kind: str = ""
    text: str = ""
    data: dict[str, Any] | None = None
    created: str
    rating: Rating = ""
    better: str = ""


class SavedChat(ChatInfo):
    post: str = ""  # the job post, to start the job again
    messages: list[SavedMessage] = Field(default_factory=list)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _short(text: str) -> str:
    line = next((x.strip() for x in text.splitlines() if x.strip()), "")
    return line if len(line) <= TITLE_MAX else line[: TITLE_MAX - 3].rstrip() + "..."


class ChatHistory:
    def __init__(self, settings: Settings) -> None:
        self.home = private_dir(settings.home_dir.expanduser())
        self.files = self.home / FILES_NAME
        # One event loop, sometimes a worker thread; the terminal chat may write as well.
        self.conn = sqlite3.connect(private_file(self.home / DB_NAME), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA secure_delete = ON")  # a deleted chat leaves the disk too
        self.conn.executescript(_SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # -- writing --------------------------------------------------------------

    def start(self, first_message: str) -> str:
        chat_id = secrets.token_hex(8)
        now = _now()
        with self.conn:
            self.conn.execute(
                "INSERT INTO chats (id, title, title_from, created, updated) "
                "VALUES (?, ?, 'message', ?, ?)",
                (chat_id, _short(first_message) or "New chat", now, now),
            )
        return chat_id

    def exists(self, chat_id: str | None) -> bool:
        row = self.conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return row is not None

    def add(
        self, chat_id: str, role: str, text: str = "", kind: str = "", data: dict | None = None
    ) -> int | None:
        """Save one message; its id, or None when the chat was deleted meanwhile."""
        if not self.exists(chat_id):
            return None
        now = _now()
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO messages (chat_id, role, kind, text, data, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (chat_id, role, kind, text, json.dumps(data) if data else None, now),
            )
            self.conn.execute("UPDATE chats SET updated = ? WHERE id = ?", (now, chat_id))
        return cursor.lastrowid

    def add_file(self, chat_id: str, role: str, path: Path) -> int | None:
        """Keep a copy of a delivered file: the session's own copy is temporary."""
        if not self.exists(chat_id):
            return None
        file_id = secrets.token_hex(8)
        folder = private_dir(private_dir(self.files) / chat_id) / file_id
        folder.mkdir()
        shutil.copyfile(path, folder / path.name)
        return self.add(chat_id, role, data={"file_id": file_id, "name": path.name})

    def set_title(self, chat_id: str, title: str, source: TitleFrom) -> bool:
        """The user's own title wins over the job's, and the first job's over a later one."""
        title = _short(title)
        row = self.conn.execute("SELECT title_from FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None or not title:
            return False
        if source != "user" and _RANK[row["title_from"]] >= _RANK[source]:
            return False
        with self.conn:
            self.conn.execute(
                "UPDATE chats SET title = ?, title_from = ? WHERE id = ?", (title, source, chat_id)
            )
        return True

    def set_job(self, chat_id: str, jd: str) -> None:
        """Keep the job post, and name the chat after it: "Backend Engineer at Acme"."""
        with self.conn:
            self.conn.execute("UPDATE chats SET post = ? WHERE id = ?", (jd, chat_id))
        parts = [role_title(jd), company_name(jd) or ""]
        self.set_title(chat_id, " at ".join(p for p in parts if p), "job")

    def rate(self, message_id: int, rating: Rating, better: str = "") -> bool:
        with self.conn:
            changed = self.conn.execute(
                "UPDATE messages SET rating = ?, better = ? WHERE id = ? AND role = 'assistant'",
                (rating, better.strip() if rating == "wrong" else "", message_id),
            ).rowcount
        return bool(changed)

    # -- reading --------------------------------------------------------------

    def chats(self, search: str = "") -> list[ChatInfo]:
        """Newest first. `search` looks in titles and message texts."""
        escaped = plain_like(search.strip())
        rows = self.conn.execute(
            "SELECT id, title, created, updated FROM chats WHERE ? = '' "
            "OR title LIKE ? ESCAPE '\\' OR EXISTS (SELECT 1 FROM messages WHERE "
            "chat_id = chats.id AND text LIKE ? ESCAPE '\\') ORDER BY updated DESC, rowid DESC",
            (escaped, f"%{escaped}%", f"%{escaped}%"),
        ).fetchall()
        return [ChatInfo(**dict(r)) for r in rows]

    def _messages(self, chat_id: str) -> list[SavedMessage]:
        rows = self.conn.execute(
            "SELECT id, role, kind, text, data, created, rating, better FROM messages "
            "WHERE chat_id = ? ORDER BY id",
            (chat_id,),
        ).fetchall()
        return [
            SavedMessage(**{**dict(r), "data": json.loads(r["data"]) if r["data"] else None})
            for r in rows
        ]

    def chat(self, chat_id: str) -> SavedChat | None:
        row = self.conn.execute(
            "SELECT id, title, created, updated, post FROM chats WHERE id = ?", (chat_id,)
        ).fetchone()
        return SavedChat(**dict(row), messages=self._messages(chat_id)) if row else None

    def file(self, chat_id: str, file_id: str) -> Path | None:
        """A saved file, only through the chat that holds it."""
        for message in self._messages(chat_id):
            if message.data and message.data.get("file_id") == file_id:
                path = self.files / chat_id / file_id / message.data["name"]
                return path if path.is_file() else None
        return None

    def checked(self) -> Iterator[dict[str, Any]]:
        """Each reply marked good or wrong, with the conversation before it."""
        for info in reversed(self.chats()):
            before: list[dict[str, str]] = []
            for message in self._messages(info.id):
                if message.role not in ("user", "assistant"):
                    continue
                if message.rating:
                    yield {
                        "chat": info.id,
                        "kind": message.kind,
                        "messages": list(before),
                        "reply": message.text,
                        "rating": message.rating,
                        "better": message.better,
                    }
                before.append({"role": message.role, "content": message.text})

    # -- deleting -------------------------------------------------------------

    def delete(self, chat_id: str) -> bool:
        if not self.exists(chat_id):
            return False
        if not files.delete(self.files / chat_id):  # stays listed, so it can be tried again
            raise StillOpen
        with self.conn:
            self.conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        log.info("chat deleted")
        return True

    def delete_all(self) -> None:
        if not files.delete(self.files):
            raise StillOpen
        with self.conn:
            self.conn.execute("DELETE FROM chats")
        with contextlib.suppress(sqlite3.OperationalError):  # only frees space: secure_delete
            self.conn.execute("VACUUM")
        log.info("all chats deleted")


def plain_like(text: str) -> str:
    """Plain text for LIKE: `%` and `_` are ordinary characters in a search."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def delete_saved_chats(settings: Settings) -> None:
    """For a caller without an open history (the MCP server): "delete my profile" always
    removes the chats too (hard rule 12)."""
    if (settings.home_dir.expanduser() / DB_NAME).is_file():
        history = ChatHistory(settings)
        history.delete_all()
        history.close()
