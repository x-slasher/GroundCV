"""The same CV and job post give the same score (DECISIONS 45).

A model can read the same text slightly differently from one call to the next, also at
temperature 0. So a finished reading stays with its session (`SessionState.reading`) and is used
again when the same post comes back, in that session or in another one that still exists. It is
deleted with the session's other job data (hard rule 6), and it is only used when everything
that decides the result is the same: the post, the facts, the settings, the month and the app's
own code, prompts and word lists.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date
from functools import lru_cache
from pathlib import Path

from core.config import Settings
from core.jd import sanitise
from core.match import MatchConfig
from core.schemas import FactBank
from core.store.session import Reading, SessionState, SessionStore

CORE = Path(__file__).parent


def _sha(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def code_version() -> str:
    """Changes with any rule, prompt or word list, so an update never shows an old result."""
    found = hashlib.sha256()
    for path in sorted(p for p in CORE.rglob("*") if p.suffix in (".py", ".md", ".yaml")):
        found.update(path.relative_to(CORE).as_posix().encode("utf-8") + b"\0")
        found.update(path.read_bytes() + b"\0")
    return found.hexdigest()


def job_key(jd_text: str, settings: Settings) -> str:
    """What decides the requirements read from a post."""
    return _sha(sanitise(jd_text), settings.model_dump_json(), code_version())


def match_key(job: str, bank: FactBank, config: MatchConfig, today: date) -> str:
    """What decides the matches, given the requirements. Years of work count up to today, so the
    month is part of it."""
    values = {k: v for k, v in vars(config).items() if k not in ("reranker", "today")}
    return _sha(
        job,
        bank.model_dump_json(),
        json.dumps(values, sort_keys=True, default=str),
        type(config.reranker).__name__,
        today.strftime("%Y-%m"),
    )


def earlier(
    job: str, state: SessionState, sessions: SessionStore, settings: Settings
) -> list[Reading]:
    """Finished readings of this post, the current session's first, then the newest."""
    own = [state.reading] if state.reading is not None else []
    others = sessions.readings(settings.session_ttl_hours * 3600)
    return [r for r in [*own, *others] if r.job_key == job]


def pick(readings: Sequence[Reading], key: str) -> Reading | None:
    """The reading made with the same facts, if any."""
    return next((r for r in readings if r.match_key == key), None)
