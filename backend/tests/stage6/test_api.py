"""S6-T01 to T06, T11, T12: the web API (FastAPI TestClient, FakeLLM)."""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api.app as api_app
from api.app import create_app
from core.config import Settings
from core.match import MatchConfig
from tests.stage5.helpers import make_engine

LOCAL = "http://127.0.0.1:8080"  # the server answers only to its own address (SEC-1)


def _client(tmp_path):
    app = create_app(Settings())
    client = TestClient(app, base_url=LOCAL)
    client.__enter__()
    state = app.state.groundcv
    scripted = make_engine(tmp_path)  # a FakeLLM wired like the Stage 5 tests
    state.engine.ctx.llm = scripted.ctx.llm
    state.engine.ctx.match_config = MatchConfig()
    state.engine.ctx.today = scripted.ctx.today
    return client, state


def _events(response) -> list[tuple[str, dict]]:
    out = []
    name = None
    for line in response.text.splitlines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and name:
            out.append((name, json.loads(line.split(":", 1)[1].strip() or "{}")))
            name = None
    return out


def _upload(client, path, name=None):
    with open(path, "rb") as handle:
        got = client.post(
            "/api/sessions/default/files", files={"file": (name or path.name, handle)}
        )
    assert got.status_code == 200, got.text
    return got.json()["file_id"]


def test_s6_t01_binds_loopback_only(monkeypatch) -> None:
    """S6-T01: the server binds 127.0.0.1; another host raises an error."""
    assert Settings().api_host == "127.0.0.1" and Settings().api_port == 8080
    monkeypatch.setenv("GROUNDCV_API_HOST", "0.0.0.0")
    with pytest.raises(ValidationError, match="127.0.0.1"):
        Settings()


def test_s6_t02_message_streams_progress_then_reply(cv_fixtures, tmp_path) -> None:
    """S6-T02: POST messages streams progress events, then a reply."""
    client, _ = _client(tmp_path)
    session = client.post("/api/sessions").json()["session_id"]
    file_id = _upload(client, cv_fixtures.path("cv_reference"))
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    response = client.post(
        f"/api/sessions/{session}/messages", json={"text": jd, "file_id": file_id}
    )
    events = _events(response)
    kinds = [name for name, _ in events]
    assert kinds[0] == "progress" and "reply" in kinds and kinds[-1] == "done"
    results = next(data for name, data in events if name == "reply" and data["kind"] == "results")
    assert results["text"].startswith("Your match is 6.7/10")
    assert results["data"]["score"] == 6.7 and results["data"]["items"]
    client.__exit__(None, None, None)


def test_s6_t03_large_upload_rejected(tmp_path, cv_fixtures) -> None:
    """S6-T03: an upload over 10 MB gets 413 before the body is stored."""
    client, state = _client(tmp_path)
    big = tmp_path / "big.docx"
    big.write_bytes(b"0" * (11 * 1024 * 1024))
    with open(big, "rb") as handle:
        got = client.post("/api/sessions/default/files", files={"file": ("big.docx", handle)})
    assert got.status_code == 413
    incoming = state.session_dir("default") / "incoming"
    assert not incoming.exists() or list(incoming.iterdir()) == []
    client.__exit__(None, None, None)


def test_s6_t04_other_sessions_files_are_404(cv_fixtures, tmp_path) -> None:
    """S6-T04: a file of another session cannot be downloaded."""
    client, state = _client(tmp_path)
    file_id = _upload(client, cv_fixtures.path("cv_reference"))
    ok = client.get(f"/api/files/{file_id}", params={"session": "default"})
    assert ok.status_code == 200 and ok.content[:2] == b"PK"
    state.session_dir("other")
    assert client.get(f"/api/files/{file_id}", params={"session": "other"}).status_code == 404
    assert client.get("/api/files/nothere", params={"session": "default"}).status_code == 404
    assert client.get(f"/api/files/{file_id}", params={"session": "../default"}).status_code == 404
    client.__exit__(None, None, None)


def test_s6_t05_scripted_session_only_talks_to_localhost(
    cv_fixtures, tmp_path, socket_guard
) -> None:
    """S6-T05: with the socket guard on, a full scripted session connects to nothing but
    127.0.0.1."""
    from tests.stage3.helpers import answer, parse_reply

    client, state = _client(tmp_path)
    file_id = _upload(client, cv_fixtures.path("cv_reference"))
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    _events(client.post("/api/sessions/default/messages", json={"text": jd, "file_id": file_id}))
    state.engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(10, "no"), answer(11, "no"), answer(12, "no"))
    )
    _events(client.post("/api/sessions/default/messages", json={"text": "10 no, 11 no, 12 no"}))
    client.__exit__(None, None, None)
    from tests.conftest import _is_local

    # The guard raises on any other host; every attempt it saw was local.
    assert all(_is_local(address) for address in socket_guard.attempts)


def test_s6_t06_health_reports(tmp_path, monkeypatch) -> None:
    """S6-T06: /api/health reports missing Ollama, a missing model and missing LibreOffice."""
    client, state = _client(tmp_path)
    monkeypatch.setattr(api_app, "ollama_status", lambda s: (False, set()))
    got = client.get("/api/health").json()
    assert got["ollama"] is False and not got["ok"] and "ollama serve" in got["problems"][0]
    monkeypatch.setattr(api_app, "ollama_status", lambda s: (True, {state.settings.embed_model}))
    monkeypatch.setattr(api_app.programs, "libreoffice", lambda: None)
    got = client.get("/api/health").json()
    assert got["missing_models"] == [state.settings.model]
    assert any(f"ollama pull {state.settings.model}" in p for p in got["problems"])
    assert got["libreoffice"] is False and any("LibreOffice" in p for p in got["problems"])
    client.__exit__(None, None, None)


def test_s6_t11_clients_share_one_session(cv_fixtures, tmp_path) -> None:
    """S6-T11 (R41): two web clients, or the CLI and a web client, get the same active session
    and see the same conversation."""
    client, state = _client(tmp_path)
    second = TestClient(client.app, base_url=LOCAL)
    a = client.post("/api/sessions").json()["session_id"]
    b = second.post("/api/sessions").json()["session_id"]
    assert a == b == "default"
    file_id = _upload(client, cv_fixtures.path("cv_reference"))
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    _events(client.post(f"/api/sessions/{a}/messages", json={"text": jd, "file_id": file_id}))
    events = _events(
        second.post(f"/api/sessions/{b}/messages", json={"text": "what's the weather?"})
    )
    assert any(name == "reply" for name, _ in events)
    # The terminal chat reads the same session folder.
    from core.store.session import FileSessionStore

    shared = FileSessionStore(state.settings.home_dir / "sessions").get("default")
    texts = [t["text"] for t in shared.turns]
    assert any("weather" in t for t in texts) and shared.view is not None
    client.__exit__(None, None, None)


def test_s6_t12_stop_ends_stream_and_session_stays_usable(cv_fixtures, tmp_path) -> None:
    """S6-T12: POST /stop during a running step ends the stream with a stopped event; the
    session stays usable."""
    import asyncio

    client, state = _client(tmp_path)
    file_id = _upload(client, cv_fixtures.path("cv_reference"))
    real_chat = state.engine.ctx.llm.chat
    slow = {"on": True}

    async def chat(name, *args, **kwargs):
        if name == "extract_jd" and slow["on"]:
            slow["on"] = False
            await asyncio.sleep(20)
        return await real_chat(name, *args, **kwargs)

    state.engine.ctx.llm.chat = chat
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    result = {}

    def send():
        result["events"] = _events(
            client.post("/api/sessions/default/messages", json={"text": jd, "file_id": file_id})
        )

    thread = threading.Thread(target=send)
    thread.start()
    deadline = time.time() + 10
    stopped = False
    while time.time() < deadline and not stopped:
        time.sleep(0.2)
        stopped = client.post("/api/sessions/default/stop").json()["stopped"]
    thread.join(15)
    assert stopped
    kinds = [data.get("kind") for name, data in result["events"] if name == "reply"]
    assert kinds[-1] == "stopped" and result["events"][-1][0] == "done"
    retry = _events(client.post("/api/sessions/default/messages", json={"text": "try again"}))
    assert any(data.get("kind") == "results" for name, data in retry if name == "reply")
    client.__exit__(None, None, None)


def test_upload_keeps_the_users_file_name(cv_fixtures, tmp_path) -> None:
    """DECISIONS 33: output names start with the user's own file name, also for a returning
    user whose CV comes from the profile."""
    from core.tools import _cv_name

    client, state = _client(tmp_path)
    file_id = _upload(client, cv_fixtures.path("cv_reference"), name="Jamie Patel CV.docx")
    path = state.lookup("default", file_id)
    assert path.name == "Jamie Patel CV.docx"
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    _events(client.post("/api/sessions/default/messages", json={"text": jd, "file_id": file_id}))
    session = state.sessions.get("default")
    assert _cv_name(state.engine.ctx, session) == "Jamie Patel CV.docx"
    session.cv_path = None  # a returning user: no upload in this session
    assert _cv_name(state.engine.ctx, session) == "Jamie Patel CV.docx"
    client.__exit__(None, None, None)


def test_new_job_keeps_the_lock_file(tmp_path) -> None:
    """A new JD clears the previous job's files but never the lock of a running step (R41)."""
    from core.store.session import FileSessionStore

    store = FileSessionStore(tmp_path / "sessions")
    folder = store.folder("default")
    for name in (".busy", "uploads", "output", "files.json"):
        (folder / name).mkdir() if "." not in name else (folder / name).write_text("x")
    store.clear_job("default")
    assert sorted(p.name for p in folder.iterdir()) == [".busy", "uploads"]
