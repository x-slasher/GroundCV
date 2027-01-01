"""Fixes from the security scan report of 2026-12-31: F2, F4, F5, F6."""

from __future__ import annotations

import http.server
import json
import threading
import time

import pytest

from api.app import ollama_status
from core.config import Settings
from core.gaps import answer_name
from core.jd import _first_line, company_name, role_title
from core.jd_lines import _slash_lists
from core.letters import LetterReply, _verify
from core.llm import OllamaClient
from core.schemas import Answer, Fact, FactBank
from core.store.profile import Profile

FAST = 1.0  # seconds; the slow patterns needed from many seconds to years


def _timed(call):
    start = time.perf_counter()
    result = call()
    assert time.perf_counter() - start < FAST
    return result


# -- F2: nothing goes to a proxy ----------------------------------------------


@pytest.fixture
def servers():
    """A stand-in for Ollama and one for a proxy; each records the paths it was asked for."""
    started = []

    def start():
        seen: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def _answer(self):
                seen.append(self.path)
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.dumps({"models": [], "embeddings": [[1.0]]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _answer

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return f"http://127.0.0.1:{server.server_port}", seen

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


async def test_f2_ollama_calls_ignore_proxy_settings(servers, monkeypatch) -> None:
    """F2 (hard rule 5): CV text goes to Ollama on this machine, never to a configured proxy."""
    ollama, asked = servers()
    proxy, leaked = servers()
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(ollama_host=ollama)
    assert ollama_status(settings)[0]
    async with OllamaClient(settings) as client:
        await client.embed(["a CV line"])
    assert leaked == []
    assert asked == ["/api/tags", "/api/embed"]


# -- F4, F6: crafted job posts cannot freeze the server -----------------------


@pytest.mark.parametrize(
    "first",
    [
        "Backend Engineer (" + "remote, " * 40 + "x)",
        "Backend Engineer - " + "remote/" * 40 + "x",
        "Backend Engineer (" + "remote " * 40 + "x)",
        "Backend Engineer (" + "remote, " * 6000 + "x)",
        "X " + "- " * 20000 + "y,",
        "Engineer" + ", a" * 15000,
    ],
)
def test_f4_crafted_first_line_is_read_quickly(first) -> None:
    """F4: a first line made of repeated work modes or separators costs no noticeable time."""
    post = f"{first}\n\nWe build things in a"
    _timed(lambda: (role_title(post), company_name(post)))


@pytest.mark.parametrize(
    ("first", "title"),
    [
        ("Backend Engineer (Remote)", "Backend Engineer"),
        ("Backend Engineer ( fully remote / full-time )", "Backend Engineer"),
        ("Backend Engineer - 100% remote, permanent", "Backend Engineer"),
        ("Backend Engineer (remote or hybrid)", "Backend Engineer"),
        ("Backend Engineer (Hybrid role & contract)", "Backend Engineer"),
        ("Backend Engineer (Payments)", "Backend Engineer (Payments)"),
    ],
)
def test_f4_work_modes_are_still_removed(first, title) -> None:
    """F4: the usual work modes after a title are read as before."""
    assert _first_line(f"{first}\nWe build things.") == title


@pytest.mark.parametrize(
    "line",
    ["A." * 25000, "a." + "A." * 25000 + "/b", "A/" * 25000, "A+" * 25000, "A / " * 12000 + "b"],
)
def test_f6_long_runs_are_read_quickly(line) -> None:
    """F6: a long unbroken run of names in one line costs no noticeable time."""
    _timed(lambda: _slash_lists(line))


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ("Java/Kotlin", ["Java/Kotlin"]),
        ("Redis / RabbitMQ / Celery queues", ["Redis / RabbitMQ / Celery"]),
        ("the .NET/Java stack", ["NET/Java"]),
        ("C#/C++ and Node.js/Deno", ["C#/C++", "Node.js/Deno"]),
        ("java/Kotlin/Go", ["Kotlin/Go"]),
        ("our skills.Java/Kotlin", ["Java/Kotlin"]),
        ("Java/kotlin and and/or", []),
    ],
)
def test_f6_slash_lists_are_still_found(line, found) -> None:
    """F6: names joined by a slash are found as before."""
    assert _slash_lists(line) == found


# -- F5: the job post's wording is not the user's -----------------------------


@pytest.mark.parametrize(
    ("asked", "name"),
    [
        ("Strong proficiency in Kotlin", "Kotlin"),
        ("Deep Kubernetes expertise running clusters of 500 nodes", "Kubernetes"),
        ("5+ years of Python", "Python"),
        ("At least 5 years of experience with Python", "Python"),
        ("Expert in Terraform", "Terraform"),
        ("Extensive experience with Kafka handling 10,000 events per second", "Kafka"),
        ("Kafka", "Kafka"),
        ("ISO 27001 audits", "ISO 27001 audits"),
        ("Amazon S3", "Amazon S3"),
        ("Microsoft 365 tools", "Microsoft 365 tools"),
        ("Lead generation", "Lead generation"),
        ("Testing frameworks for 5 teams", "Testing frameworks"),
        ("Stakeholder management", "Stakeholder management"),
    ],
)
def test_f5_name_carries_no_claim_of_the_post(asked, name) -> None:
    """F5 (hard rule 1): depth and numbers the job post wrote are left out of the name."""
    assert answer_name(Answer(key="k", requirement_text=asked, text="yes, at Company B")) == name


def test_f5_a_yes_to_a_kind_of_tool_is_cleaned_too() -> None:
    """F5: the kind of tool in a list of examples is the post's wording as well."""
    answer = Answer(key="k", about="Deep cloud expertise with 40 regions", text="yes")
    assert answer_name(answer) == "cloud"
    named = Answer(key="k", about="SOAP, XML", named=["SOAP", "XML"], text="SOAP, XML")
    assert answer_name(named) == "SOAP, XML"


@pytest.mark.parametrize(
    "asked",
    [
        "running " * 6000 + "x 500 nodes",
        "Kafka " + "of " * 15000 + "500 nodes",
        "5 years of " * 4000,
        "1" * 50000,
        "deep " * 10000,
    ],
)
def test_f5_crafted_requirement_is_named_quickly(asked) -> None:
    """F5: naming a crafted requirement costs no noticeable time."""
    _timed(lambda: answer_name(Answer(key="k", requirement_text=asked, text="yes")))


def test_f5_what_the_user_said_stays() -> None:
    """F5: a number or word the user gave is theirs and is kept."""
    answer = Answer(
        key="k",
        requirement_text="Deep Kubernetes expertise running clusters of 500 nodes",
        text="yes, deep expertise, I ran 500 nodes",
    )
    assert "500 nodes" in answer_name(answer) and "Deep" in answer_name(answer)


def _answer(**changes) -> Answer:
    base = Answer(
        key="kubernetes",
        requirement_text="Deep Kubernetes expertise running clusters of 500 nodes",
        where="Company B",
        level="used",
        text="used it at Company B",
    )
    return base.model_copy(update=changes)


def test_f5_stored_fact_is_the_users_claim(tmp_path) -> None:
    """F5: a yes to a job post's line stores the skill, not the post's sentence."""
    with Profile(Settings(), home=tmp_path / "home") as profile:
        profile.save_answer(_answer())
        (fact,) = profile.load_fact_bank().facts
        assert fact.text == "Kubernetes (Company B)" and fact.level == "used"


def test_f5_facts_stored_before_the_fix_are_corrected(tmp_path) -> None:
    """F5: opening an older profile replaces the job post's wording and keeps everything else."""
    home = tmp_path / "home"
    old = "Deep Kubernetes expertise running clusters of 500 nodes (Company B)"
    cv = Fact(id="F001", kind="bullet", text="Built APIs.")
    with Profile(Settings(), home=home) as profile:
        profile.save_answer(_answer())
        (fact,) = profile.load_fact_bank().facts
        profile.save_fact_bank(FactBank(facts=[cv, fact.model_copy(update={"text": old})]))
    with Profile(Settings(), home=home) as profile:
        assert profile.load_fact_bank().facts == [
            cv, fact.model_copy(update={"text": "Kubernetes (Company B)"})
        ]  # fmt: skip


def test_f5_answer_facts_have_their_own_ids(tmp_path) -> None:
    """F5: saving an answer again never gives two facts one ID, so a letter cites the right one."""
    with Profile(Settings(), home=tmp_path / "home") as profile:
        profile.save_answer(_answer())
        profile.save_answer(_answer(key="kafka", requirement_text="Kafka"))
        profile.save_answer(_answer())
        ids = [f.id for f in profile.load_fact_bank().facts]
        assert len(set(ids)) == 2


class _Yes:
    """A checker that accepts everything, so only the code checks can refuse."""

    def probabilities(self, premise: str, hypothesis: str) -> dict[str, float]:
        return {"entailment": 1.0, "neutral": 0.0, "contradiction": 0.0}


async def _kept(facts: list[Fact], text: str) -> list[str]:
    sentence = {"text": text, "about": "user", "fact_ids": [f.id for f in facts]}
    reply = LetterReply.model_validate({"paragraphs": [{"sentences": [sentence]}]})
    kept, _ = await _verify(reply, FactBank(facts=facts), None, Settings(), _Yes())
    return [k.text for paragraph in kept for k in paragraph]


async def test_f5_letter_stays_within_the_answers_level() -> None:
    """F5: a letter cannot say "led" on the strength of an answer that says "used"."""
    used = Fact(
        id="U001",
        kind="bullet",
        text="Leading Kubernetes migrations (Company B)",
        source="user_answer",
        level="used",
    )
    led = Fact(id="F001", kind="bullet", text="Led the platform team at Company B.")
    claim = "I was leading Kubernetes migrations at Company B."
    assert await _kept([used], claim) == []
    assert await _kept([used.model_copy(update={"level": "led"})], claim) == [claim]
    plain = "I worked on Kubernetes migrations at Company B."
    assert await _kept([used], plain) == [plain]
    both = "I led the platform team and used Kubernetes at Company B."
    assert await _kept([used, led], both) == [both]
