"""The same CV and job post give the same score (S13-T27 to T30, DECISIONS 45)."""

from __future__ import annotations

import json
import logging
import time

import pytest

from core import reuse
from core.config import Settings
from core.match import MatchConfig
from core.store.cleanup import cleanup
from core.store.profile import Profile
from core.store.session import ACTIVITY_FILE, FileSessionStore, last_activity
from core.tools import ToolContext, call_tool
from tests.stage3.helpers import TODAY, scripted

READING = ("extract_cv", "jd_check", "extract_jd", "match_judge", "score_reason")


def _ctx(tmp_path, fake=None) -> ToolContext:
    settings = Settings(home=tmp_path / "home")
    return ToolContext(
        llm=fake or scripted(),
        settings=settings,
        profile=Profile(settings, home=settings.home_dir),
        sessions=FileSessionStore(settings.home_dir / "sessions"),
        today=TODAY,
        match_config=MatchConfig(),
    )


async def _analyze(ctx: ToolContext, fixtures, session: str, extra: str = "", cv: bool = True):
    data = {"jd_text": (fixtures.dir / "jd_reference.txt").read_text() + extra}
    if cv:
        data["cv_path"] = str(fixtures.path("cv_reference"))
    out = await call_tool("analyze", ctx, data, session_id=session)
    assert out.ok
    return out


def _counts(fake) -> dict[str, int]:
    return {name: len(fake.calls_for(name)) for name in READING}


def _unsure(fake) -> None:
    """From now on the model splits the post differently and finds nothing in the CV."""
    one = {"text": "Something else entirely", "type": "must", "category": "skill"}
    fake.respond("extract_jd", lambda m: {"requirements": [one]})
    fake.respond("match_judge", lambda m: {"results": []})


async def test_s13_t27_same_post_and_cv_same_score(cv_fixtures, tmp_path, caplog) -> None:
    """S13-T27: the same CV and post in another chat, or again in the same one, give the same
    list, score and reason with no model call, whatever the model would say now."""
    ctx = _ctx(tmp_path)
    first = await _analyze(ctx, cv_fixtures, "one")
    before = _counts(ctx.llm)
    _unsure(ctx.llm)
    with caplog.at_level(logging.INFO):
        for session in ("two", "one"):
            again = await _analyze(ctx, cv_fixtures, session)
            assert again.view == first.view and again.text == first.text
        assert (await _analyze(ctx, cv_fixtures, "three", cv=False)).view == first.view
    assert _counts(ctx.llm) == before
    assert "Kafka" not in caplog.text


async def test_s13_t28_anything_that_decides_the_score_is_read_again(
    cv_fixtures, tmp_path, monkeypatch
) -> None:
    """S13-T28: other facts are matched again; another post, setting or app version is read
    again. An old result never hides a change."""
    ctx = _ctx(tmp_path)
    await _analyze(ctx, cv_fixtures, "one")
    before = _counts(ctx.llm)

    bank = ctx.profile.load_fact_bank()
    bank.facts = [f for f in bank.facts if f.kind != "skill"]
    ctx.profile.save_fact_bank(bank)
    await _analyze(ctx, cv_fixtures, "two", cv=False)
    after = _counts(ctx.llm)
    assert after["match_judge"] > before["match_judge"]
    assert after["extract_jd"] == before["extract_jd"]

    async def read_again(extra: str = "") -> bool:
        start = _counts(ctx.llm)["extract_jd"]
        await _analyze(ctx, cv_fixtures, "three", extra, cv=False)
        return _counts(ctx.llm)["extract_jd"] == start + 1

    assert await read_again("\nThe office has a green door.\n")
    ctx.settings = ctx.settings.model_copy(update={"model": "another-model"})
    assert await read_again()
    monkeypatch.setattr(reuse, "code_version", lambda: "an update")
    assert await read_again()


async def test_s13_t29_job_data_lives_no_longer(cv_fixtures, tmp_path) -> None:
    """S13-T29 (hard rule 6): a reading goes with its session. An expired one is not used, also
    before the cleanup ran; using one does not extend its session; a new post replaces it."""
    ctx = _ctx(tmp_path)
    await _analyze(ctx, cv_fixtures, "one")
    folder = ctx.sessions.folder("one")
    hour = 3600
    (folder / ACTIVITY_FILE).write_text(json.dumps({"at": time.time() - 23 * hour}))
    at = last_activity(folder)
    calls = _counts(ctx.llm)["extract_jd"]
    await _analyze(ctx, cv_fixtures, "two")
    assert _counts(ctx.llm)["extract_jd"] == calls and last_activity(folder) == at

    ctx.sessions.clear("two")
    (folder / ACTIVITY_FILE).write_text(json.dumps({"at": time.time() - 25 * hour}))
    assert ctx.sessions.readings(24 * hour) == []
    await _analyze(ctx, cv_fixtures, "three")
    assert _counts(ctx.llm)["extract_jd"] == calls + 1
    assert cleanup(ctx.settings) == ["one"] and not folder.exists()

    old = ctx.sessions.get("three").reading
    await _analyze(ctx, cv_fixtures, "three", "\nThe office has a green door.\n")
    kept = ctx.sessions.readings(24 * hour)
    assert old is not None and [r.job_key for r in kept] != [old.job_key] and len(kept) == 1


@pytest.mark.parametrize("damage", ["{", '{"reading": {"job_key": 1}}', "[]"])
async def test_s13_t30_answers_and_damage_do_not_leak(cv_fixtures, tmp_path, damage: str) -> None:
    """S13-T30: what happens to a job after it was read (matches changed by answers or a
    correction) is not reused, and an unreadable session file is skipped."""
    ctx = _ctx(tmp_path)
    first = await _analyze(ctx, cv_fixtures, "one")
    state = ctx.sessions.get("one")
    for match in [*state.matches, *state.original_matches]:
        match.status = "missing"
    ctx.sessions.save(state)
    (ctx.sessions.folder("broken") / "state.json").write_text(damage)
    assert (await _analyze(ctx, cv_fixtures, "two")).view == first.view
