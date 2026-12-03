"""Session cleanup (PLAN 3.4, hard rule 6): a session folder inactive for 24 hours is deleted
with everything in it (JD, results, drafts, generated files, render folders, LibreOffice
profiles, session log). The profile is never touched. Runs at startup and every 30 minutes."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path

from core.config import Settings, get_settings
from core.store.session import last_activity

log = logging.getLogger(__name__)

INTERVAL_S = 30 * 60


def sessions_root(settings: Settings | None = None) -> Path:
    return (settings or get_settings()).home_dir / "sessions"


def cleanup(settings: Settings | None = None, now: float | None = None) -> list[str]:
    """Delete expired session folders; returns their ids."""
    settings = settings or get_settings()
    root = sessions_root(settings)
    if not root.exists():
        return []
    limit = settings.session_ttl_hours * 3600
    now = now if now is not None else time.time()
    removed = []
    for folder in root.iterdir():
        if folder.is_dir() and now - last_activity(folder) > limit:
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder.name)
    if removed:
        log.info("sessions expired count=%d", len(removed))
    return removed


async def cleanup_loop(settings: Settings | None = None) -> None:
    """Cleanup now and then every 30 minutes until cancelled."""
    while True:
        cleanup(settings)
        await asyncio.sleep(INTERVAL_S)
