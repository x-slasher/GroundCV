"""Persistent profile (PLAN 3.1 to 3.3, R1, R61): SQLite at GROUNDCV_HOME/profile.db.

Holds the fact bank, stored answers (keyed by canonical requirement keys, R35, including an
explicit "no"), settings (such as the per-category `count_other` map, R53) and the fact
embedding cache. The cleaned base CV and its region map live in GROUNDCV_HOME/profile/.
Nothing about a job is stored here (hard rule 6).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sqlite3
import struct
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core import files
from core.config import Settings, get_settings
from core.schemas import Answer, Fact, FactBank, Region, TableInfo
from core.store.private import private_dir, private_file
from core.store.session import StillOpen

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
BASE_CV_NAME = "base_cv.docx"
REGION_MAP_NAME = "region_map.json"
MIGRATIONS: dict[int, list[str]] = {
    1: [
        "CREATE TABLE IF NOT EXISTS fact_bank (id INTEGER PRIMARY KEY CHECK (id = 1),"
        " data TEXT NOT NULL, updated TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, status TEXT NOT NULL,"
        " data TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS embeddings (model TEXT NOT NULL, text_hash TEXT NOT NULL,"
        " dim INTEGER NOT NULL, vector BLOB NOT NULL, PRIMARY KEY (model, text_hash))",
    ],
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _answer_text(answer: Answer) -> str:
    """The fact a "yes" stands for: the skill's name and the user's own details."""
    from core.gaps import answer_name

    details = ", ".join(p for p in (answer.what, answer.scale, answer.when) if p)
    return (
        answer_name(answer)
        + (f": {details}" if details else "")
        + (f" ({answer.where})" if answer.where else "")
    )


class Profile:
    """One profile per install (DECISIONS 15)."""

    def __init__(self, settings: Settings | None = None, home: Path | None = None) -> None:
        self.settings = settings or get_settings()
        self.home = (home or self.settings.home_dir).expanduser()
        private_dir(self.home)
        self.db_path = private_file(self.home / "profile.db")
        self.files = self.home / "profile"
        # Used from one event loop, sometimes via worker threads; access is sequential.
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA secure_delete = ON")  # a forgotten answer leaves the disk too
        self._migrate()
        self._refresh_answer_facts()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Profile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- schema -------------------------------------------------------------

    def _migrate(self) -> None:
        with self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)"
            )
            row = self.conn.execute("SELECT version FROM schema_version").fetchone()
            current = row[0] if row else 0
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for statement in MIGRATIONS[version]:
                    self.conn.execute(statement)
            if row is None:
                self.conn.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,))
            elif current < SCHEMA_VERSION:
                self.conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))

    @property
    def version(self) -> int:
        return int(self.conn.execute("SELECT version FROM schema_version").fetchone()[0])

    # -- fact bank ----------------------------------------------------------

    def save_fact_bank(self, bank: FactBank) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO fact_bank (id, data, updated) VALUES (1, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated = excluded.updated",
                (bank.model_dump_json(), _now()),
            )

    def load_fact_bank(self) -> FactBank | None:
        row = self.conn.execute("SELECT data FROM fact_bank WHERE id = 1").fetchone()
        return FactBank.model_validate_json(row[0]) if row else None

    def replace_fact_bank(self, new: FactBank) -> list[tuple[Answer, str]]:
        """Replace the CV facts and keep answers (DECISIONS 14). Returns (answer, reason)
        pairs where a stored answer contradicts the new CV, for the caller to ask about."""
        from core.gaps import answer_conflicts_with_cv

        old = self.load_fact_bank()
        kept = [f for f in (old.facts if old else []) if f.source == "user_answer"]
        self.save_fact_bank(FactBank(facts=[*new.facts, *kept], uncertain=new.uncertain))
        conflicts = []
        for answer in self.answers():
            reason = answer_conflicts_with_cv(answer, new)
            if reason:
                conflicts.append((answer, reason))
        return conflicts

    # -- answers ------------------------------------------------------------

    def save_answer(self, answer: Answer) -> None:
        if not answer.key:
            raise ValueError("An answer needs a requirement key.")
        now = _now()
        with self.conn:
            self.conn.execute(
                "INSERT INTO answers (key, status, data, created, updated) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET status = excluded.status, data = excluded.data, "
                "updated = excluded.updated",
                (answer.key, answer.status, answer.model_dump_json(), now, now),
            )

        self._sync_answer_fact(answer)

    def _sync_answer_fact(self, answer: Answer) -> None:
        """A complete "yes" answer is kept as a fact (source `user_answer`, PLAN 3.1) so later
        jobs can match it; any other answer removes that fact."""
        bank = self.load_fact_bank() or FactBank()
        facts = [
            f for f in bank.facts if not (f.source == "user_answer" and f.answer_key == answer.key)
        ]
        if answer.status == "yes" and not answer.needs():
            used = [int(f.id[1:]) for f in facts if re.fullmatch(r"U\d+", f.id)]
            number = 1 + max(used, default=0)
            facts.append(
                Fact(
                    id=f"U{number:03d}",
                    kind="skill"
                    if answer.level == "familiar" or answer.kind == "skill"
                    else "bullet",
                    text=_answer_text(answer),
                    source="user_answer",
                    answer_key=answer.key,
                    where=answer.where or None,
                    what=answer.what or None,
                    scale=answer.scale or None,
                    when=answer.when or None,
                    level=answer.level,
                )
            )
        if facts != bank.facts:
            self.save_fact_bank(FactBank(facts=facts, uncertain=bank.uncertain))

    def _refresh_answer_facts(self) -> None:
        """Facts from answers that an earlier version stored in the job post's own words."""
        bank = self.load_fact_bank()
        if bank is None or not any(f.source == "user_answer" for f in bank.facts):
            return
        texts = {a.key: _answer_text(a) for a in self.answers() if a.status == "yes"}
        facts = [
            f.model_copy(update={"text": texts[f.answer_key]})
            if f.source == "user_answer" and f.answer_key in texts
            else f
            for f in bank.facts
        ]
        if facts != bank.facts:
            self.save_fact_bank(FactBank(facts=facts, uncertain=bank.uncertain))

    def get_answer(self, key: str) -> Answer | None:
        row = self.conn.execute("SELECT data FROM answers WHERE key = ?", (key,)).fetchone()
        return Answer.model_validate_json(row[0]) if row else None

    def answers(self) -> list[Answer]:
        rows = self.conn.execute("SELECT data FROM answers ORDER BY created, key").fetchall()
        return [Answer.model_validate_json(r[0]) for r in rows]

    def forget(self, key: str) -> bool:
        """Remove the answer for `key` and any fact that came from it."""
        with self.conn:
            removed = self.conn.execute("DELETE FROM answers WHERE key = ?", (key,)).rowcount
        bank = self.load_fact_bank()
        if bank is not None:
            kept = [
                f for f in bank.facts if not (f.source == "user_answer" and f.answer_key == key)
            ]
            if len(kept) != len(bank.facts):
                self.save_fact_bank(FactBank(facts=kept, uncertain=bank.uncertain))
                removed = removed or 1
        return bool(removed)

    # -- settings -----------------------------------------------------------

    def set_setting(self, key: str, value: Any) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def count_other(self) -> dict[str, bool]:
        return dict(self.get_setting("count_other", {}) or {})

    def update_count_other(self, choices: dict[str, bool]) -> None:
        """The last choice per category becomes the default next time (R53)."""
        merged = self.count_other() | choices
        self.set_setting("count_other", merged)

    # -- embedding cache ----------------------------------------------------

    def get_embeddings(self, model: str, texts: Sequence[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for text in dict.fromkeys(texts):
            row = self.conn.execute(
                "SELECT dim, vector FROM embeddings WHERE model = ? AND text_hash = ?",
                (model, text_hash(text)),
            ).fetchone()
            if row:
                out[text] = list(struct.unpack(f"<{row[0]}f", row[1]))
        return out

    def put_embeddings(self, model: str, vectors: dict[str, list[float]]) -> None:
        with self.conn:
            for text, vector in vectors.items():
                self.conn.execute(
                    "INSERT OR REPLACE INTO embeddings (model, text_hash, dim, vector) "
                    "VALUES (?, ?, ?, ?)",
                    (model, text_hash(text), len(vector), struct.pack(f"<{len(vector)}f", *vector)),
                )

    # -- base CV ------------------------------------------------------------

    def save_base_cv(
        self, docx: Path, regions: Sequence[Region], tables: Sequence[TableInfo]
    ) -> Path:
        """Keep the cleaned base DOCX and its region map (R1, R61); replaces any earlier one."""
        self.files.mkdir(parents=True, exist_ok=True)
        target = self.files / BASE_CV_NAME
        shutil.copyfile(docx, target)
        data = {
            "regions": [r.model_dump(mode="json") for r in regions],
            "tables": [t.model_dump(mode="json") for t in tables],
        }
        (self.files / REGION_MAP_NAME).write_text(json.dumps(data), encoding="utf-8")
        return target

    def load_base_cv(self) -> tuple[Path, list[Region], list[TableInfo]] | None:
        docx = self.files / BASE_CV_NAME
        region_map = self.files / REGION_MAP_NAME
        if not docx.is_file() or not region_map.is_file():
            return None
        data = json.loads(region_map.read_text(encoding="utf-8"))
        regions = [Region.model_validate(r) for r in data["regions"]]
        tables = [TableInfo.model_validate(t) for t in data["tables"]]
        return docx, regions, tables

    # -- everything ---------------------------------------------------------

    def delete_profile(self) -> None:
        """Remove every row and the stored base CV; leaves an empty database."""
        with self.conn:
            for table in ("fact_bank", "answers", "settings", "embeddings"):
                self.conn.execute(f"DELETE FROM {table}")  # noqa: S608 - fixed table names
        self.conn.execute("VACUUM")
        if self.files.exists() and not files.delete(self.files):
            raise StillOpen
        log.info("profile deleted")
