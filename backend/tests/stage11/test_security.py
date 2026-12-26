"""Fixes from the security review of 2026-12-20 (SEC-1 to SEC-4)."""

from __future__ import annotations

import asyncio
import stat
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import core.tools as tools
from api.app import create_app
from conversation.context import add_turn
from conversation.engine import TOO_LONG_REPLY
from conversation.rules import refuses_tracked_changes
from core.budget import ContextTooLarge
from core.config import Settings
from core.jd import is_url_only, sanitise
from core.store.profile import Profile
from core.store.session import FileSessionStore, SessionState
from tests.conftest import not_on_windows
from tests.stage5.helpers import make_engine

LOCAL = "http://127.0.0.1:8080"
MARKER = "SYNTHETICMARKER"


@pytest.fixture
def client():
    with TestClient(create_app(Settings()), base_url=LOCAL) as c:
        yield c


async def _replies(engine, text: str) -> list:
    return [e async for e in engine.handle("default", text) if e.type == "reply"]


# -- SEC-1: only this machine's own pages may use the API ---------------------


@pytest.mark.parametrize(
    "host", ["evil.example:8080", "evil.example", "127.0.0.1.evil.example", "[", ""]
)
def test_sec1_foreign_host_is_refused(client, host) -> None:
    """SEC-1: DNS rebinding sends the attacker's host name; nothing is served to it."""
    for method, path in (("POST", "/api/sessions"), ("GET", "/api/health"), ("GET", "/")):
        assert client.request(method, path, headers={"Host": host}).status_code == 403


@pytest.mark.parametrize(
    "origin",
    ["http://evil.example", "null", "http://127.0.0.1:9999", "https://127.0.0.1:8080"],
)
def test_sec1_foreign_origin_cannot_upload_or_stop(client, origin) -> None:
    """SEC-1: a page of any other origin cannot plant a file or stop a step."""
    headers = {"Origin": origin}
    files = {"file": ("cv.docx", b"x")}
    got = client.post("/api/sessions/default/files", headers=headers, files=files)
    assert got.status_code == 403
    assert client.post("/api/sessions/default/stop", headers=headers).status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1:8080", "localhost:8080", "127.0.0.1:5173"])
def test_sec1_own_pages_still_work(client, host) -> None:
    """SEC-1: the app's own page works, on both local names and behind the dev server."""
    headers = {"Host": host, "Origin": f"http://{host}"}
    assert client.post("/api/sessions", headers=headers).json() == {"session_id": "default"}
    files = {"file": ("cv.docx", b"x")}
    got = client.post("/api/sessions/default/files", headers=headers, files=files)
    assert got.status_code == 200


def test_sec1_only_the_active_session_exists(client) -> None:
    """SEC-1: made-up session names are 404 and create no folders (R41)."""
    files = {"file": ("cv.docx", b"x")}
    assert client.post("/api/sessions/a1/files", files=files).status_code == 404
    assert client.post("/api/sessions/a1/messages", json={"text": "hi"}).status_code == 404
    assert client.post("/api/sessions/a1/stop").status_code == 404
    assert client.get("/api/files/x", params={"session": "a1"}).status_code == 404
    assert not (client.app.state.groundcv.settings.home_dir / "sessions" / "a1").exists()


def test_sec1_security_headers_on_every_response(client) -> None:
    """SEC-1: the page cannot be framed and loads nothing from elsewhere."""
    for got in (
        client.get("/api/health"),
        client.get("/api/files/none", params={"session": "default"}),
        client.get("/", headers={"Host": "evil.example"}),
    ):
        policy = got.headers["content-security-policy"]
        assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy
        assert got.headers["x-frame-options"] == "DENY"
        assert got.headers["x-content-type-options"] == "nosniff"


# -- SEC-2: deleted text is really deleted ------------------------------------


async def test_sec2_delete_profile_leaves_no_conversation_text(tmp_path) -> None:
    """SEC-2 (hard rule 6): after "delete my profile" no earlier message is on disk."""
    engine = make_engine(tmp_path)
    home = engine.ctx.settings.home_dir
    engine.ctx.sessions = FileSessionStore(home / "sessions")
    state = engine.ctx.sessions.get("default")
    add_turn(state, "user", f"{MARKER} job post")
    state.pending = {"kind": "delete"}
    engine.ctx.sessions.save(state)
    replies = await _replies(engine, "Yes, delete")
    assert "deleted" in replies[-1].text
    left = [p for p in home.rglob("*") if p.is_file() and MARKER.encode() in p.read_bytes()]
    assert left == []


async def test_sec2_new_job_post_removes_the_previous_conversation(cv_fixtures, tmp_path) -> None:
    """SEC-2 (hard rule 6): a new job post removes earlier turns but keeps the message that
    brought it, so the conversation still makes sense."""
    engine = make_engine(tmp_path)
    state = engine.ctx.sessions.get("default")
    add_turn(state, "user", f"{MARKER} previous job post")
    engine.ctx.sessions.save(state)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    cv = str(cv_fixtures.path("cv_reference"))
    events = [e async for e in engine.handle("default", jd, [cv])]
    assert any(e.kind == "results" for e in events)
    turns = engine.ctx.sessions.get("default").turns
    assert not any(MARKER in t["text"] for t in turns)
    assert turns[0] == {"role": "user", "text": jd}


def test_sec2_new_job_clears_turns_for_every_caller() -> None:
    """SEC-2: the rule is in the session itself, so an MCP client gets it too (hard rule 12)."""
    state = SessionState()
    add_turn(state, "user", MARKER)
    state.new_job()
    assert state.turns == []


# -- SEC-3: crafted input cannot freeze the server ----------------------------

N = 50_000
HOSTILE = {
    "comment": "<!--" * (N // 4),
    "hidden tags": "<a hidden >" * (N // 11),
    "hidden names": "".join(f"<a{i} hidden >" for i in range(N // 14)),
    "hidden attrs": "<a" + " hidden" * (N // 7),
    "long tag name": "<" + "a" * N,
    "open tag": "<a ",
    "hyphens": "a-" * (N // 2),
    "dots": "a." * (N // 2),
    "leading dots": "." * N,
    "display": "<a display" + " " * N,
    "closers": "</a" + " " * N,
}


@pytest.mark.parametrize("name", HOSTILE)
def test_sec3_cleaning_hostile_text_is_fast(name) -> None:
    """SEC-3: 50,000 crafted characters took over 20 s; linear patterns take milliseconds.
    The 2 s bound is far above that and far below the old time."""
    start = time.perf_counter()
    is_url_only(sanitise(HOSTILE[name]))
    assert time.perf_counter() - start < 2


def test_sec3_cleaning_gives_the_same_results() -> None:
    """SEC-3: the faster code still removes hidden markup and finds links."""
    assert sanitise("a<!-- x -->b<!-- open") == "a b<!-- open"
    assert sanitise('a <DIV STYLE="display : none">x <b>y</b></div > b') == "a b"
    assert sanitise('a <p style="visibility:hidden">x</p> b <p>c</p>') == "a b c"
    assert sanitise("a <span hidden>x</span> b") == "a b"
    assert sanitise('a <span hidden="">x</span> b') == "a b"
    assert sanitise('a <i style="display:none">never closed') == "a never closed"
    for link in ("https://x.example/a", "www.x.example", "jobs.x-y.example/123?a=b"):
        assert is_url_only(link) and is_url_only(f"see this: {link} please")
    assert not is_url_only("node.js and ci/cd")


def test_sec3_tracked_changes_rule_is_fast_and_unchanged() -> None:
    """SEC-3: this rule reads every message before anything else does."""
    start = time.perf_counter()
    assert not refuses_tracked_changes("no keep " * (N // 8))
    assert time.perf_counter() - start < 2
    assert refuses_tracked_changes("Please don't accept the tracked changes")
    assert refuses_tracked_changes("hi\nno, do not keep my tracked changes, tracked changes stay")
    assert not refuses_tracked_changes("accept the tracked changes, no problem")
    assert not refuses_tracked_changes("no\naccept the tracked changes")


async def test_sec3_message_length_is_capped(tmp_path) -> None:
    """SEC-3: a very long message gets a plain reply and is not stored."""
    engine = make_engine(tmp_path)
    text = "word " * (engine.ctx.settings.max_message_chars // 5 + 1)
    replies = await _replies(engine, text)
    assert [r.text for r in replies] == [TOO_LONG_REPLY]
    assert not any("word word" in t["text"] for t in engine.ctx.sessions.get("default").turns)


async def test_sec3_tool_refuses_a_too_long_job_post(tmp_path) -> None:
    """SEC-3: the cap is inside the tool as well (hard rule 12, MCP callers)."""
    ctx = make_engine(tmp_path).ctx
    with pytest.raises(ContextTooLarge):
        await tools.call_tool(
            "analyze", ctx, {"jd_text": "x" * (ctx.settings.max_message_chars + 1)}
        )


async def test_sec3_reading_a_cv_does_not_block_the_server(
    cv_fixtures, tmp_path, monkeypatch
) -> None:
    """SEC-3: the CV is read outside the event loop, so Stop and other requests still work."""
    used: list[int] = []
    real = tools.ingest

    def recording(*args, **kwargs):
        used.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(tools, "ingest", recording)
    engine = make_engine(tmp_path)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    cv = str(cv_fixtures.path("cv_reference"))
    assert [e async for e in engine.handle("default", jd, [cv])]
    assert used and threading.get_ident() not in used


async def test_sec3_stop_waits_for_the_reader_before_cleaning_up(tmp_path) -> None:
    """SEC-3 (hard rule 6): a cancelled read ends before its temporary folder is removed, so
    the thread cannot write a CV copy back after the clean-up."""
    from core.aio import in_thread

    started, finish, done = threading.Event(), threading.Event(), threading.Event()

    def work() -> None:
        started.set()
        finish.wait(5)
        done.set()

    task = asyncio.create_task(in_thread(work))
    while not started.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.sleep(0.05)
    task.cancel()  # a second Stop does not cut the wait short
    await asyncio.sleep(0.05)
    assert not task.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert done.is_set()


# -- SEC-4: stored data is readable by its owner only -------------------------


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@not_on_windows  # there: S16-T05, T18
def test_sec4_app_folder_is_private(tmp_path) -> None:
    """SEC-4: new and existing app folders end up owner-only."""
    for name, existing in (("new", False), ("old", True)):
        home = tmp_path / name
        if existing:
            (home / "sessions").mkdir(parents=True)
            (home / "profile.db").touch()
            home.chmod(0o775)
            (home / "sessions").chmod(0o775)
            (home / "profile.db").chmod(0o644)
        FileSessionStore(home / "sessions")
        Profile(Settings(), home=home).close()
        assert _mode(home) == 0o700
        assert _mode(home / "sessions") == 0o700
        assert _mode(home / "profile.db") == 0o600
