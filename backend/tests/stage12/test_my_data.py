"""S12-T01 to T09: the "My data" API (FastAPI TestClient, FakeLLM). No model call."""

from __future__ import annotations

import fcntl
import json
import logging

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from conversation.rules import NEED_CV_REPLY
from core.config import Settings
from core.match import MatchConfig
from core.schemas import Answer, Fact, FactBank, Region
from core.store.session import SessionState
from tests.stage5.helpers import make_engine

LOCAL = "http://127.0.0.1:8080"
MARKER = "Zanzibar"


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings())
    with TestClient(app, base_url=LOCAL) as client:
        client.state = app.state.groundcv
        scripted = make_engine(tmp_path)
        ctx = client.state.engine.ctx
        ctx.llm, ctx.today = scripted.ctx.llm, scripted.ctx.today
        ctx.match_config = MatchConfig()
        yield client


def _seed(client) -> None:
    profile = client.state.profile
    profile.save_fact_bank(
        FactBank(
            facts=[
                Fact(id="F001", kind="contact", text="sam@example.com", address="body/p[0]"),
                Fact(
                    id="F002",
                    kind="role",
                    text="Backend Engineer, Acme",
                    title="Backend Engineer",
                    company="Acme",
                    start="2021",
                    end="Present",
                ),
                Fact(id="F003", kind="bullet", text=f"Built {MARKER} APIs.", role_id="F002"),
                Fact(id="F004", kind="bullet", text="A line under no role."),
                Fact(id="F005", kind="skill", text="Python", label="Languages"),
                Fact(id="F006", kind="project", text="Route planner"),
                Fact(id="F007", kind="bullet", text="Planned 40 routes.", role_id="F006"),
            ]
        )
    )
    profile.save_answer(
        Answer(
            key="kafka",
            requirement_text="Kafka",
            level="production",
            where="Acme",
            what="order events",
            text="yes, kafka at Acme for order events",
        )
    )
    profile.save_answer(Answer(key="terraform", requirement_text="Terraform", status="no"))
    profile.set_setting("count_other", {"degree": True, "years": False})
    profile.set_setting("cv_name", "sam_cv.docx")


def _group(data: dict, title: str) -> dict:
    return next(g for g in data["groups"] if g["title"] == title)


def test_s12_t01_shows_everything_stored_in_plain_groups(client) -> None:
    """S12-T01: roles with their lines, skills, answers in the user's words and score choices;
    no ids, addresses or paths; the browser is told to keep no copy."""
    _seed(client)
    got = client.get("/api/my-data")
    assert got.status_code == 200 and got.headers["cache-control"] == "no-store"
    data = got.json()
    assert data["empty"] is False and data["cv_name"] == "sam_cv.docx"
    role = _group(data, "Work experience")["entries"][0]
    assert role["text"] == "Backend Engineer at Acme, 2021 to Present"
    assert role["lines"] == [f"Built {MARKER} APIs."]
    assert _group(data, "Skills")["entries"][0]["text"] == "Languages: Python"
    assert _group(data, "Contact details")["entries"][0]["text"] == "sam@example.com"
    assert _group(data, "Projects")["entries"] == [
        {"text": "Route planner", "lines": ["Planned 40 routes."]}
    ]
    assert _group(data, "Other lines")["entries"] == [
        {"text": "A line under no role.", "lines": []}
    ]
    kafka, terraform = data["answers"]
    assert (kafka["name"], kafka["status"]) == ("Kafka", "yes")
    assert "order events" in kafka["detail"] and "Acme" in kafka["detail"]
    assert kafka["words"] == "yes, kafka at Acme for order events"
    assert (terraform["name"], terraform["status"]) == ("Terraform", "no")
    assert data["score_choices"] == [
        {"name": "degree", "counted": True},
        {"name": "years", "counted": False},
    ]
    # An answer is also kept as a fact; it is shown once, as the answer.
    assert "Kafka: order events" not in json.dumps(data["groups"])
    assert not any(hidden in got.text for hidden in ("F001", "U001", "body/p[0]", "/home", "/tmp"))


def test_s12_t02_empty_profile(client) -> None:
    """S12-T02: nothing stored is a normal reply."""
    data = client.get("/api/my-data").json()
    assert data["empty"] is True and data["groups"] == [] and data["answers"] == []


def test_s12_t03_every_fact_from_a_real_cv_appears(client, cv_fixtures) -> None:
    """S12-T03: nothing read from the CV is left out of the screen."""
    with cv_fixtures.path("cv_reference").open("rb") as handle:
        got = client.post("/api/sessions/default/files", files={"file": ("cv.docx", handle)})
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    body = {"text": jd, "file_id": got.json()["file_id"]}
    assert client.post("/api/sessions/default/messages", json=body).status_code == 200
    facts = client.state.profile.load_fact_bank().facts
    assert len(facts) > 5
    data = client.get("/api/my-data").json()
    shown = [
        text for g in data["groups"] for e in g["entries"] for text in (e["text"], *e["lines"])
    ]
    for fact in facts:
        wanted = fact.title or fact.text if fact.kind == "role" else fact.text
        assert any(wanted in text for text in shown), (fact.id, fact.kind)
    assert data["cv_name"] == "cv.docx"


@pytest.mark.parametrize(
    "key",
    ["kafka", "ci/cd", "language:german", "education:bsc in computer science",
     "experience_years:5+ years of backend experience", "location:berlin (hybrid)"],
)  # fmt: skip
def test_s12_t04_forget_one_answer_whatever_its_kind(client, key) -> None:
    """S12-T04: the answer and the fact from it go; everything else stays."""
    profile = client.state.profile
    profile.save_answer(Answer(key="redis", requirement_text="Redis", status="no"))
    profile.save_answer(Answer(key=key, requirement_text="X", level="used", where="Acme"))
    assert any(f.answer_key == key for f in profile.load_fact_bank().facts)
    session = SessionState(session_id="default", answers=[Answer(key=key, level="used")])
    client.state.sessions.save(session)

    got = client.post("/api/my-data/forget", json={"key": key})
    assert got.status_code == 200, got.text
    assert [a.key for a in profile.answers()] == ["redis"]
    assert not any(f.answer_key == key for f in profile.load_fact_bank().facts)
    assert client.state.sessions.get("default").answers == []
    assert [a["key"] for a in client.get("/api/my-data").json()["answers"]] == ["redis"]
    assert client.post("/api/my-data/forget", json={"key": key}).status_code == 404


def test_s12_t05_forgotten_text_leaves_the_disk(client) -> None:
    """S12-T05 (hard rule 6): the words of a forgotten answer are not left in the file."""
    profile = client.state.profile
    for n in range(40):  # enough rows that the space is not simply reused
        profile.save_answer(Answer(key=f"skill{n}", status="no", text=f"{MARKER} words {n} " * 20))
    assert MARKER.encode() in profile.db_path.read_bytes()
    for n in range(40):
        assert client.post("/api/my-data/forget", json={"key": f"skill{n}"}).status_code == 200
    assert MARKER.encode() not in profile.db_path.read_bytes()


def test_s12_t06_delete_everything_needs_confirm(client, cv_fixtures) -> None:
    """S12-T06: without confirm nothing goes; with it, nothing is left on disk."""
    _seed(client)
    profile, home = client.state.profile, client.state.settings.home_dir
    region = Region(
        address="body/p[0]", part="word/document.xml", region="body", section="contact", text=MARKER
    )
    profile.save_base_cv(cv_fixtures.path("cv_single_column"), [region], [])
    client.state.sessions.save(SessionState(session_id="default", jd_text=f"{MARKER} job post"))
    upload = client.state.session_dir("default") / "incoming"
    upload.mkdir()
    (upload / "cv.docx").write_text(MARKER)

    for body in ({}, {"confirm": False}):
        assert client.post("/api/my-data/delete", json=body).status_code == 400
        assert len(profile.answers()) == 2 and profile.load_base_cv() is not None

    got = client.post("/api/my-data/delete", json={"confirm": True})
    assert got.status_code == 200 and got.json() == {"deleted": True}
    assert client.get("/api/my-data").json()["empty"] is True
    assert profile.load_base_cv() is None
    left = [p for p in home.rglob("*") if p.is_file() and MARKER.encode() in p.read_bytes()]
    assert left == []
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    reply = client.post("/api/sessions/default/messages", json={"text": jd})
    assert NEED_CV_REPLY in reply.text


def test_s12_t07_refused_while_a_step_is_running(client) -> None:
    """S12-T07: the same lock as a chat message (R41), in this process and across processes."""
    _seed(client)
    engine = client.state.engine

    def refused() -> None:
        for path, body in (("forget", {"key": "kafka"}), ("delete", {"confirm": True})):
            got = client.post(f"/api/my-data/{path}", json=body)
            assert got.status_code == 409 and "working" in got.json()["detail"]
        assert len(client.state.profile.answers()) == 2
        assert client.get("/api/my-data").status_code == 200

    engine._busy.add("default")  # a step in another tab
    refused()
    engine._busy.discard("default")

    lock = client.state.session_dir("default") / ".busy"  # the terminal chat
    with lock.open("w") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        refused()
    assert client.post("/api/my-data/forget", json={"key": "kafka"}).status_code == 200
    assert not engine.is_busy("default")
    assert client.post("/api/my-data/delete", json={"confirm": True}).status_code == 200


def test_s12_t08_other_pages_are_refused(client) -> None:
    """S12-T08: a page from another address can neither read nor change the data."""
    _seed(client)
    evil = {"origin": "http://evil.example"}
    assert client.get("/api/my-data", headers=evil).status_code == 403
    assert client.get("/api/my-data", headers={"host": "evil.example"}).status_code == 403
    for path, body in (("forget", {"key": "kafka"}), ("delete", {"confirm": True})):
        got = client.post(f"/api/my-data/{path}", json=body, headers=evil)
        assert got.status_code == 403
    assert len(client.state.profile.answers()) == 2


def test_s12_t09_logs_hold_no_personal_text(client, caplog) -> None:
    """S12-T09 (hard rule 6): ids, counts and timings only."""
    _seed(client)
    with caplog.at_level(logging.DEBUG):
        client.get("/api/my-data")
        client.post("/api/my-data/forget", json={"key": "kafka"})
        client.post("/api/my-data/delete", json={"confirm": True})
    text = caplog.text.lower()
    assert not any(w in text for w in (MARKER.lower(), "kafka", "terraform", "sam@example", "acme"))
