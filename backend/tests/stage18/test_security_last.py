"""The last two fixes from the security scan report of 2026-12-31: the user's own CV bullets go
only after a yes (F37), and a data folder that is not private is shown in the app (F38)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from api import app as api_app
from conversation import rules
from core.config import Settings
from core.store import private
from core.store.private import is_private, private_dir
from tests.stage5.helpers import replies, say, state_of
from tests.stage10.helpers import delivered, route_as, skill_item, step

# -- F37: removing the user's own bullets needs their yes ---------------------


async def _ask(engine, text: str, *steps: dict) -> list:
    route_as(engine, "edit_request", text)
    engine.ctx.llm.queue("agent_step", *steps)
    return await say(engine, text)


@pytest.fixture
async def chat(tmp_path, cv_fixtures, monkeypatch):
    return await delivered(tmp_path, cv_fixtures, monkeypatch)


def _bullet(engine, number: int) -> str:
    from conversation.agent import cv_bullets

    return cv_bullets(engine.ctx.profile.load_fact_bank())[number - 1][2]


async def test_f37_bullets_are_shown_and_wait_for_a_yes(chat) -> None:
    engine, jobs = chat
    events = await _ask(
        engine,
        "take out the skill you added",
        step(tool="build_cv", remove=[1], drop_bullets=[1, 2]),
    )
    got = replies(events)[-1]
    assert _bullet(engine, 1) in got and _bullet(engine, 2) in got and got.endswith("?")
    assert len(jobs) == 1 and state_of(engine).drop_bullets == []
    await say(engine, "yes")
    assert len(jobs) == 2 and state_of(engine).drop_bullets == [1, 2]
    assert state_of(engine).removed_additions == [1]
    assert state_of(engine).pending is None


async def test_f37_no_keeps_the_bullets_and_does_the_rest(chat) -> None:
    """The user asked for the skill to go; the bullets were the model's idea."""
    engine, jobs = chat
    skill = skill_item(engine).number
    await _ask(
        engine, "take out the skill", step(tool="build_cv", remove=[skill], drop_bullets=[1])
    )
    await say(engine, "no")
    assert len(jobs) == 2 and list(jobs[-1].remove_numbers) == [skill]
    assert state_of(engine).drop_bullets == []


async def test_f37_no_with_nothing_else_builds_nothing(chat) -> None:
    engine, jobs = chat
    await _ask(engine, "drop the last point", step(tool="build_cv", drop_bullets=[1]))
    assert "keep" in replies(await say(engine, "no"))[-1]
    assert len(jobs) == 1 and state_of(engine).drop_bullets == []


@pytest.mark.parametrize(
    "reply", ["what would that change?", "remove only the first", "yes, but not 2"]
)
async def test_f37_model_cannot_say_yes(chat, reply) -> None:
    """The model reads the reply as a yes; the user's words do not say it for every line."""
    engine, jobs = chat
    await _ask(engine, "make it shorter", step(tool="build_cv", drop_bullets=[1, 2]))
    engine.ctx.llm.queue(
        "route", {"intents": [{"intent": "confirm", "text": reply, "items": [], "option": "yes"}]}
    )
    await say(engine, reply)
    assert len(jobs) == 1 and state_of(engine).drop_bullets == []


async def test_f37_question_expires(chat) -> None:
    engine, jobs = chat
    await _ask(engine, "make it shorter", step(tool="build_cv", drop_bullets=[1]))
    route_as(engine, "thanks", "thanks")
    await say(engine, "thanks a lot for that")
    assert state_of(engine).pending is None
    await say(engine, "yes")
    assert len(jobs) == 1 and state_of(engine).drop_bullets == []


async def test_f37_command_inside_a_long_text(chat) -> None:
    """ "drop bullet 2" is done at once as a command, not as words inside a pasted text."""
    engine, jobs = chat
    text = "Here is more about the team and the work they do every day. " * 4 + "Drop bullet 2."
    route_as(engine, "edit_request", text)
    got = replies(await say(engine, text))[-1]
    assert _bullet(engine, 2) in got
    assert len(jobs) == 1 and state_of(engine).drop_bullets == []


async def test_f37_other_changes_do_not_ask(chat) -> None:
    engine, jobs = chat
    skill = skill_item(engine).number
    events = await _ask(engine, "take out the skill", step(tool="build_cv", remove=[skill]))
    assert len(jobs) == 2 and rules.AGENT_FALLBACK not in replies(events)


# -- F38: a data folder others can open ---------------------------------------

posix = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX permissions")


@posix
def test_f38_private_folder(tmp_path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o755)
    assert not is_private(home)
    assert is_private(private_dir(home))
    assert is_private(tmp_path / "not-there-yet")


@posix
def test_f38_chmod_ignored_is_logged(tmp_path, monkeypatch, caplog) -> None:
    """Some file systems accept chmod and do nothing."""
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o755)
    monkeypatch.setattr(Path, "chmod", lambda self, mode: None)
    private_dir(home)
    assert "could not make stored data private" in caplog.text and str(home) not in caplog.text


@posix
def test_f38_someone_elses_folder(tmp_path, monkeypatch) -> None:
    home = private_dir(tmp_path / "home")
    monkeypatch.setattr(private.os, "getuid", lambda: home.stat().st_uid + 1)
    assert not is_private(home)


@posix
def test_f38_health_warns(tmp_path, monkeypatch) -> None:
    """The warning does not say the app is broken: it works, the data is just not private."""
    monkeypatch.setattr(api_app, "ollama_status", lambda s: (False, set()))
    home = tmp_path / "home"
    settings = Settings(home=home)
    private_dir(home)
    before = api_app.health_report(settings)
    assert before["warnings"] == []
    home.chmod(0o755)
    after = api_app.health_report(settings)
    assert len(after["warnings"]) == 1 and "private" in after["warnings"][0]
    assert after["problems"] == before["problems"] and str(home) not in after["warnings"][0]
