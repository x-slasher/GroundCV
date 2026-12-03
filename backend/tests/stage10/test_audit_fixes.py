"""Whole-system audit after Stage 10: fixes found by the requirements check (AUDIT10-n)."""

from __future__ import annotations

import threading

import pytest

from core import build
from core.build import build_cv
from core.config import Settings
from tests.stage4.helpers import build_llm, job_for


class _Stop(Exception):
    pass


async def test_audit10_1_font_check_runs_off_the_event_loop(
    cv_fixtures, tmp_path, monkeypatch
) -> None:
    """AUDIT10-1 (R43): the font check (blocking fc-match calls) runs in a worker thread, not
    on the event loop thread, so a build never blocks the loop."""
    job = await job_for(cv_fixtures, tmp_path, "cv_single_column")
    seen: dict[str, bool] = {}

    def font_note(baseline, work_dir) -> str:
        seen["on_loop_thread"] = threading.current_thread() is threading.main_thread()
        raise _Stop

    monkeypatch.setattr(build, "_font_note", font_note)
    with pytest.raises(_Stop):
        await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "out")
    assert seen == {"on_loop_thread": False}
