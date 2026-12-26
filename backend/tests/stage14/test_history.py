"""S14-T01 to T12: saved chats (docs/stages/STAGE-14.md). All text here is invented."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sqlite3
import stat
import sys
import time

import pytest

from core.store.cleanup import cleanup
from core.store.history import SAVE_SETTING, ChatHistory
from core.store.session import ACTIVITY_FILE
from tests.stage5.helpers import make_engine, say, state_of
from tests.stage6.test_api import _client, _events, _upload

SEND = "/api/sessions/default/messages"
MARKER = "zebrafishmarker"


@pytest.fixture
def web(tmp_path):
    client, state = _client(tmp_path)
    yield client, state
    client.__exit__(None, None, None)


@pytest.fixture
def job(cv_fixtures) -> str:
    return (cv_fixtures.dir / "jd_reference.txt").read_text()


def _send(client, text, **more):
    return _events(client.post(SEND, json={"text": text, **more}))


def _chats(client, q=""):
    return client.get("/api/chats", params={"q": q}).json()


def _on_disk(home, word: str) -> list:
    return [p for p in home.rglob("*") if p.is_file() and word.encode() in p.read_bytes()]


def test_s14_t01_a_conversation_reads_back(web, cv_fixtures, job) -> None:
    client, state = web
    file_id = _upload(client, cv_fixtures.path("cv_reference"))
    sent = _send(client, job, file_id=file_id)
    replies = [d for name, d in sent if name == "reply"]
    assert all(isinstance(d["message_id"], int) for d in replies)
    live = _chats(client)["live"]
    state.sessions.clear("default")  # the session is gone, the chat is not
    got = client.get(f"/api/chats/{live}")
    assert got.headers["cache-control"] == "no-store"
    messages = got.json()["messages"]
    assert messages[0]["role"] == "user" and messages[0]["text"] == job
    assert messages[0]["data"]["files"] == ["cv_reference.docx"]
    saved = [m for m in messages if m["role"] == "assistant"]
    assert [m["text"] for m in saved] == [d["text"] for d in replies]
    assert saved[0]["kind"] == "results" and saved[0]["data"]["items"]
    assert _chats(client)["live"] is None and len(_chats(client)["chats"]) == 1


def test_s14_t02_a_new_chat_is_a_fresh_job(web, cv_fixtures, job) -> None:
    client, state = web
    _send(client, job, file_id=_upload(client, cv_fixtures.path("cv_reference")))
    first = _chats(client)["live"]
    assert state.sessions.get("default").analyzed
    facts = state.profile.load_fact_bank()
    _send(client, "what's the weather?", new_chat=True)
    now = _chats(client)
    assert now["live"] != first and len(now["chats"]) == 2
    session = state.sessions.get("default")
    assert not session.analyzed and session.jd_text is None and session.cv_path
    assert state.profile.load_fact_bank() == facts
    assert client.get(f"/api/chats/{first}").json()["messages"][0]["text"] == job
    # A CV attached to the first message of a new chat is not lost with the old job's files.
    events = _send(
        client, job, file_id=_upload(client, cv_fixtures.path("cv_reference")), new_chat=True
    )
    assert any(d.get("kind") == "results" for _, d in events)


def test_s14_t03_title(web, cv_fixtures) -> None:
    client, _ = web
    _send(client, "hello there")
    chat = _chats(client)["chats"][0]
    assert chat["title"] == "hello there"
    history = web[1].history
    assert history.set_title(chat["id"], "Backend Engineer at Acme", "job")
    assert not history.set_title(chat["id"], "Another Job", "job")  # the first job names it
    renamed = client.post(f"/api/chats/{chat['id']}/rename", json={"title": "My favourite"})
    assert renamed.status_code == 200
    assert not history.set_title(chat["id"], "Backend Engineer", "job")
    assert _chats(client)["chats"][0]["title"] == "My favourite"
    assert client.post("/api/chats/nope/rename", json={"title": "x"}).status_code == 404


def test_s14_t03_title_comes_from_the_job_post(web, cv_fixtures, job) -> None:
    from core.jd import company_name, role_title

    client, _ = web
    _send(client, job, file_id=_upload(client, cv_fixtures.path("cv_reference")))
    title = _chats(client)["chats"][0]["title"]
    wanted = [p for p in (role_title(job), company_name(job)) if p]
    assert wanted and all(p in title for p in wanted)


def test_s14_t04_files_only_through_their_chat(web, tmp_path) -> None:
    client, state = web
    made = tmp_path / "Sam_Acme.docx"
    made.write_bytes(b"docx bytes")
    a, b = state.history.start("a"), state.history.start("b")
    state.history.add_file(a, "file", made)
    made.unlink()  # the session's copy is temporary
    file_id = client.get(f"/api/chats/{a}").json()["messages"][0]["data"]["file_id"]
    got = client.get(f"/api/chats/{a}/files/{file_id}")
    assert got.content == b"docx bytes" and "Sam_Acme.docx" in got.headers["content-disposition"]
    assert client.get(f"/api/chats/{b}/files/{file_id}").status_code == 404
    assert client.get(f"/api/chats/{a}/files/..%2F..").status_code == 404


async def test_s14_t04_the_engine_saves_what_it_delivers(tmp_path) -> None:
    from conversation.engine import Event

    engine = make_engine(tmp_path)
    engine.ctx.history = history = ChatHistory(engine.ctx.settings)
    made = tmp_path / "cv.pdf"
    made.write_bytes(b"pdf")
    seen = []
    chat = history.start("x")
    engine._saving(chat, seen.append)(Event(type="file", path=str(made)))
    assert len(seen) == 1 and history.chat(chat).messages[0].data["name"] == "cv.pdf"


def test_s14_t05_delete_one_chat(web, tmp_path) -> None:
    client, state = web
    home = state.settings.home_dir
    _send(client, f"{MARKER} first")
    old = _chats(client)["live"]
    made = tmp_path / "out.docx"
    made.write_bytes(MARKER.encode())
    state.history.add_file(old, "file", made)
    _send(client, "another weather question", new_chat=True)
    live = _chats(client)["live"]
    assert client.post(f"/api/chats/{old}/delete", json={}).status_code == 400
    assert len(_chats(client)["chats"]) == 2
    assert client.post(f"/api/chats/{old}/delete", json={"confirm": True}).status_code == 200
    assert _on_disk(home, MARKER) == []
    assert _chats(client)["live"] == live  # the current job is not touched
    assert client.post(f"/api/chats/{old}/delete", json={"confirm": True}).status_code == 404
    client.post(f"/api/chats/{live}/delete", json={"confirm": True})
    assert _chats(client)["live"] is None and state.sessions.get("default").turns == []


@pytest.mark.parametrize("where", ["page", "chat"])
def test_s14_t06_delete_everything_takes_the_chats(web, where) -> None:
    client, state = web
    _send(client, f"{MARKER} weather")
    _send(client, f"{MARKER} again", new_chat=True)
    if where == "page":
        client.post("/api/my-data/delete", json={"confirm": True})
    else:
        session = state.sessions.get("default")
        session.pending = {"kind": "delete"}
        state.sessions.save(session)
        assert any("deleted" in d.get("text", "") for _, d in _send(client, "Yes, delete"))
    assert _chats(client)["chats"] == [] and _chats(client)["live"] is None
    assert _on_disk(state.settings.home_dir, MARKER) == []


def test_s14_t07_saving_off(web) -> None:
    client, state = web
    _send(client, "kept weather")
    assert client.post("/api/saving", json={"on": False}).json() == {"saving": False}
    events = _send(client, f"{MARKER} weather", new_chat=True)
    assert all(d.get("message_id") is None for _, d in events)
    assert _chats(client)["saving"] is False
    assert [c["title"] for c in _chats(client)["chats"]] == ["kept weather"]
    assert MARKER.encode() not in (state.settings.home_dir / "history.db").read_bytes()
    client.post("/api/my-data/delete", json={"confirm": True})
    assert state.profile.get_setting(SAVE_SETTING, True) is False


def test_s14_t08_only_checked_replies_are_exported(web) -> None:
    client, _ = web
    assert client.get("/api/checked-replies").text == ""
    ids = [
        d["message_id"]
        for text in ("weather one", "weather two")
        for name, d in _send(client, text)
        if name == "reply"
    ]
    body = {"rating": "wrong", "better": "Please ask me about your CV."}
    assert client.post(f"/api/messages/{ids[-1]}/check", json=body).status_code == 200
    got = client.get("/api/checked-replies")
    assert "attachment" in got.headers["content-disposition"]
    (line,) = [json.loads(x) for x in got.text.splitlines()]
    assert line["rating"] == "wrong" and line["better"] == body["better"]
    assert [m["content"] for m in line["messages"] if m["role"] == "user"] == [
        "weather one",
        "weather two",
    ]
    client.post(f"/api/messages/{ids[-1]}/check", json={"rating": ""})  # taken back
    assert client.get("/api/checked-replies").text == ""
    chat = client.get(f"/api/chats/{_chats(client)['live']}").json()
    user = next(m["id"] for m in chat["messages"] if m["role"] == "user")
    assert client.post(f"/api/messages/{user}/check", json={"rating": "good"}).status_code == 404
    assert client.post(f"/api/messages/{ids[0]}/check", json={"rating": "x"}).status_code == 422


async def test_s14_t09_a_step_outlives_its_reader(tmp_path) -> None:
    engine = make_engine(tmp_path)
    engine.ctx.history = history = ChatHistory(engine.ctx.settings)
    gate = asyncio.Event()
    real = engine.ctx.llm.chat

    async def slow(*args, **kwargs):
        await gate.wait()
        return await real(*args, **kwargs)

    engine.ctx.llm.chat = slow
    reader = asyncio.create_task(say(engine, "what's the weather?"))
    await asyncio.sleep(0.05)
    reader.cancel()  # the page was reloaded
    await asyncio.gather(reader, return_exceptions=True)
    assert engine.is_busy()
    assert [e.kind for e in await say(engine, "hello?")] == ["busy"]
    assert await engine.delete_chat(state_of(engine).chat_id) is None
    gate.set()
    for _ in range(100):
        if not engine.is_busy():
            break
        await asyncio.sleep(0.02)
    assert not engine.is_busy()
    roles = [m.role for m in history.chat(state_of(engine).chat_id).messages]
    assert roles[:2] == ["user", "assistant"]


def test_s14_t10_private(web, caplog) -> None:
    client, state = web
    with caplog.at_level(logging.DEBUG):
        _send(client, f"{MARKER} weather")
        chat = _chats(client)["live"]
        client.get(f"/api/chats/{chat}")
        client.post(f"/api/chats/{chat}/rename", json={"title": f"{MARKER} title"})
    ours = [r for r in caplog.records if r.name.split(".")[0] in ("core", "api", "conversation")]
    assert not any(MARKER in r.getMessage() for r in ours)
    if sys.platform != "win32":  # there: S16-T18
        mode = stat.S_IMODE(os.stat(state.settings.home_dir / "history.db").st_mode)
        assert mode == 0o600
    evil = {"origin": "http://evil.example"}
    assert client.get("/api/chats", headers=evil).status_code == 403
    assert client.get("/api/checked-replies", headers=evil).status_code == 403
    gone = client.post(f"/api/chats/{chat}/delete", json={"confirm": True}, headers=evil)
    assert gone.status_code == 403 and _chats(client)["chats"]


def test_s14_t11_cleanup_leaves_chats(web) -> None:
    client, state = web
    _send(client, "weather")
    marker = state.settings.home_dir / "sessions" / "default" / ACTIVITY_FILE
    marker.write_text(json.dumps({"at": time.time() - 48 * 3600}))
    assert cleanup(state.settings) == ["default"]
    got = _chats(client)
    assert got["live"] is None and [c["title"] for c in got["chats"]] == ["weather"]


def test_s14_t12_search(web) -> None:
    client, state = web
    a, b = state.history.start("Backend role"), state.history.start("Teaching role")
    state.history.add(a, "user", "I know Kafka 100%")
    state.history.add(b, "user", "snake_case")

    def found(q: str) -> list[str]:
        return [c["id"] for c in _chats(client, q)["chats"]]

    assert found("") == [b, a] or set(found("")) == {a, b}
    assert found("kafka") == [a] and found("teaching") == [b]
    assert found("100%") == [a] and found("%") == [a] and found("_") == [b]
    assert found("nothing like it") == []


def test_s14_t17_a_chat_keeps_its_job_post(web, cv_fixtures, job) -> None:
    """S14-T17: the post can start the job again, with the same CV and no upload."""
    client, state = web
    _send(client, "what's the weather?", file_id=_upload(client, cv_fixtures.path("cv_reference")))
    first = _chats(client)["live"]
    assert client.get(f"/api/chats/{first}").json()["post"] == ""
    _send(client, job)
    post = client.get(f"/api/chats/{first}").json()["post"]
    assert "Kafka" in post
    sent = _send(client, post, new_chat=True)
    assert [d["kind"] for name, d in sent if name == "reply"][0] == "results"
    assert _chats(client)["live"] != first


def test_s14_t18_an_uploaded_cv_is_kept_by_a_new_chat(web, cv_fixtures, job) -> None:
    client, state = web
    _send(client, job, file_id=_upload(client, cv_fixtures.path("cv_reference")))
    _send(client, "", file_id=_upload(client, cv_fixtures.path("cv_single_column")), new_chat=True)
    _send(client, job, new_chat=True)
    assert state.profile.get_setting("cv_name") == "cv_single_column.docx"


def test_s14_t18_an_unsaved_post_is_not_saved_later(web, cv_fixtures, job) -> None:
    client, state = web
    client.post("/api/saving", json={"on": False})
    _send(client, job, file_id=_upload(client, cv_fixtures.path("cv_reference")))
    client.post("/api/saving", json={"on": True})
    _send(client, "what's the weather?")
    saved = state.history.chat(_chats(client)["live"])
    assert saved.post == "" and "Kafka" not in saved.model_dump_json()


async def test_s14_t18_a_locked_database_never_stops_the_reply(tmp_path) -> None:
    engine = make_engine(tmp_path)
    engine.ctx.history = history = ChatHistory(engine.ctx.settings)
    history.conn.execute("PRAGMA busy_timeout=50")
    other = sqlite3.connect(history.home / "history.db")
    other.execute("BEGIN IMMEDIATE")
    assert await say(engine, "what's the weather?")
    other.close()


def test_s14_t18_delete_all_takes_the_files_first(tmp_path) -> None:
    history = ChatHistory(make_engine(tmp_path).ctx.settings)
    file = tmp_path / "a.docx"
    file.write_bytes(b"x")
    history.add_file(history.start("a"), "file", file)
    history.conn.execute("PRAGMA busy_timeout=50")
    other = sqlite3.connect(history.home / "history.db")
    other.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError):
        history.delete_all()
    assert not list(history.files.rglob("*.docx"))
    other.close()
    history.delete_all()
    assert history.chats() == []


async def test_s14_t18_ctrl_c_stops_the_step_only(tmp_path) -> None:
    from core.cli import _ctrl_c_stops

    stopped = asyncio.Event()
    before = signal.getsignal(signal.SIGINT)
    with _ctrl_c_stops(stopped.set):
        signal.raise_signal(signal.SIGINT)
        await asyncio.wait_for(stopped.wait(), 5)
    assert signal.getsignal(signal.SIGINT) is before
