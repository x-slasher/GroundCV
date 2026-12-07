"""Stage 10 Part B: the MCP server (fast, FakeLLM, the SDK's in-process client)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests.stage3.helpers import answer, make_ctx, parse_reply, scripted

pytestmark = pytest.mark.needs_mcp

EXPECTED_TOOLS = {
    "analyze",
    "record_answers",
    "correct_fact",
    "propose_additions",
    "approve_additions",
    "revise_addition",
    "build_cv",
    "cover_letter",
    "email",
    "career",
    "profile_view",
    "forget",
}
KAFKA = answer(
    10,
    where="Company B",
    what="order events",
    scale="about 50k a day",
    level="production",
    text="10 yes, order events at Company B, about 50k a day",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake():
    fake = scripted()
    line = "Processed order events on Kafka, about 50k a day."
    fake.respond("draft_addition", lambda m: {"text": line})
    fake.respond("verify_line", lambda m: {"supported": True})
    fake.respond(
        "rewrite_summary",
        lambda m: {"text": "Backend engineer.", "fact_ids": []},
    )
    return fake


def _client(ctx):
    from mcp import Client

    from mcp_server.server import build_server

    return Client(build_server(ctx))


async def test_s10_t12_tool_list(tmp_path) -> None:
    """S10-T12: exactly the tools in build 12; delete_profile absent; forget needs
    confirm: true; each input schema matches its Pydantic model."""
    from core.tools import REGISTRY
    from mcp_server.server import ForgetConfirmed

    ctx = make_ctx(tmp_path, _fake())
    async with _client(ctx) as client:
        listed = (await client.list_tools()).tools
        names = {t.name for t in listed}
        assert names == EXPECTED_TOOLS and "delete_profile" not in names
        for tool in listed:
            model = ForgetConfirmed if tool.name == "forget" else REGISTRY[tool.name].input_model
            assert tool.input_schema == model.model_json_schema(), tool.name
            assert tool.description
        forget = next(t for t in listed if t.name == "forget")
        assert "confirm" in forget.input_schema["required"]
        approve = next(t for t in listed if t.name == "approve_additions")
        assert "user's own approval words" in approve.description
        for args in ({"skill": "Kafka"}, {"skill": "Kafka", "confirm": False}):
            result = await client.call_tool("forget", args)
            assert result.is_error and "confirm" in result.content[0].text
        result = await client.call_tool("forget", {"skill": "Kafka", "confirm": True})
        assert not result.is_error and result.structured_content["key"] == "kafka"
        result = await client.call_tool("delete_profile", {"confirm": True})
        assert result.is_error


async def test_s10_t13_rules_inside_tools(tmp_path, cv_fixtures) -> None:
    """S10-T13: build_cv before approval returns the precondition reason; analyze refuses a
    missing, non-.docx, symlinked or oversized path; a full synthetic session through
    analyze, answers, propose, approve and build works and never changes the uploaded file."""
    ctx = make_ctx(tmp_path, _fake())
    upload = tmp_path / "my_cv.docx"
    upload.write_bytes(cv_fixtures.path("cv_reference").read_bytes())
    before = _sha(upload)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    link = tmp_path / "link.docx"
    link.symlink_to(upload)
    big = tmp_path / "big.docx"
    big.write_bytes(b"0" * (ctx.settings.max_upload_mb * 1024 * 1024 + 1))
    text_file = tmp_path / "cv.txt"
    text_file.write_text("not a docx")
    async with _client(ctx) as client:
        result = await client.call_tool("build_cv", {})
        assert result.is_error and "paste a job post" in result.content[0].text
        for path, words in (
            (tmp_path / "missing.docx", "can't find"),
            (text_file, ".docx"),
            (link, "link"),
            (big, "too large"),
            (tmp_path, ".docx"),
        ):
            result = await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(path)})
            assert result.is_error and words in result.content[0].text, path
        result = await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(upload)})
        assert not result.is_error and result.structured_content["ok"]
        assert "Your match is" in result.content[0].text
        ctx.llm.queue("parse_answers", parse_reply(answer(9, "no"), KAFKA, answer(11, "no")))
        result = await client.call_tool(
            "record_answers",
            {"message": "9 no, 10 yes order events at Company B about 50k a day, 11 no"},
        )
        assert result.structured_content["saved"]
        result = await client.call_tool("propose_additions", {})
        assert "show them to the user" in result.content[0].text
        items = result.structured_content["items"]
        assert items
        result = await client.call_tool("build_cv", {})
        assert result.is_error and "approve" in result.content[0].text
        result = await client.call_tool("approve_additions", {"message": "approve"})
        assert len(result.structured_content["approved"]) == len(items)
    copy = ctx.settings.home_dir / "sessions" / "default" / "uploads" / "my_cv.docx"
    assert copy.is_file() and _sha(upload) == before
    assert ctx.sessions.get("default").approved  # the one shared session (R41)


@pytest.mark.needs_lo
async def test_s10_t13_full_build(tmp_path, cv_fixtures) -> None:
    """S10-T13: the full MCP session builds a DOCX whose added lines pass the verifier, and
    the uploaded file's SHA-256 is unchanged."""
    from docx import Document

    from core.verify import code_check

    ctx = make_ctx(tmp_path, _fake())
    upload = tmp_path / "my_cv.docx"
    upload.write_bytes(cv_fixtures.path("cv_reference").read_bytes())
    before = _sha(upload)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    async with _client(ctx) as client:
        await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(upload)})
        ctx.llm.queue("parse_answers", parse_reply(answer(9, "no"), KAFKA, answer(11, "no")))
        await client.call_tool("record_answers", {"message": "9 no, 10 yes at Company B, 11 no"})
        await client.call_tool("propose_additions", {})
        await client.call_tool("approve_additions", {"message": "approve"})
        result = await client.call_tool("build_cv", {"format": "docx"})
    out = result.structured_content
    assert not result.is_error and out["status"] == "ok" and out["docx"], out
    text = "\n".join(p.text for p in Document(out["docx"]).paragraphs)
    line = "Processed order events on Kafka, about 50k a day."
    assert line in text
    sources = [KAFKA["text"], KAFKA["what"], KAFKA["scale"], KAFKA["where"], "Kafka"]
    assert code_check(line, sources, level="production") == []
    assert _sha(upload) == before


async def test_s10_t14_local_and_quiet(
    tmp_path, cv_fixtures, socket_guard, monkeypatch, caplog, capfd
) -> None:
    """S10-T14: a session makes no connection except to 127.0.0.1 and opens no listening
    socket; a marker string in the CV and JD never appears in the logs."""
    from docx import Document

    def no_listen(self, *args):  # type: ignore[no-untyped-def]
        raise AssertionError("the MCP server opened a listening socket")

    monkeypatch.setattr(socket.socket, "listen", no_listen)
    marker = "ZQXMARKER7731"
    cv = tmp_path / "marked_cv.docx"
    doc = Document(str(cv_fixtures.path("cv_reference")))
    doc.paragraphs[-1].add_run(f" {marker}")
    doc.save(str(cv))
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text() + f"\nAbout us: {marker}\n"
    ctx = make_ctx(tmp_path, _fake())
    caplog.set_level(logging.DEBUG)
    async with _client(ctx) as client:
        await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(cv)})
        ctx.llm.queue("parse_answers", parse_reply(answer(9, "no"), KAFKA, answer(11, "no")))
        await client.call_tool("record_answers", {"message": "9 no, 10 yes at Company B, 11 no"})
        await client.call_tool("propose_additions", {})
        await client.call_tool("profile_view", {})
        await client.call_tool("career", {"question": "What should I stress?"})
    assert all(socket_guard.allow_local for _ in [0])  # any other connection would fail
    logged = caplog.text + capfd.readouterr().err
    assert "mcp tool ok name=analyze" in logged
    assert marker not in logged


def test_s10_t14_stdout_only_mcp(tmp_path) -> None:
    """S10-T14: `groundcv mcp` as a subprocess writes only MCP (JSON-RPC) messages to stdout;
    logs go to stderr."""
    script = tmp_path / "fake.yaml"
    script.write_text("defaults: {}\n")
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("GROUNDCV_") and k != "OLLAMA_HOST"
    }
    env |= {
        "GROUNDCV_HOME": str(tmp_path / "home"),
        "GROUNDCV_TESTING": "1",
        "GROUNDCV_LLM": f"fake:{script}",
    }
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "profile_view", "arguments": {}},
        },
    ]
    proc = subprocess.Popen(
        [sys.executable, "-m", "core.cli", "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    killer = threading.Timer(60, proc.kill)
    killer.start()
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write("".join(json.dumps(m) + "\n" for m in messages))
        proc.stdin.flush()
        replies = []
        while not any(r.get("id") == 3 for r in replies):  # keep stdin open until answered
            line = proc.stdout.readline()
            if not line:
                break
            if line.strip():
                replies.append(json.loads(line))  # every stdout line is a JSON-RPC message
        # communicate() closes stdin itself; closing it first makes some Python 3.12 builds
        # raise "I/O operation on closed file" when communicate() flushes it.
        rest, stderr = proc.communicate(timeout=30)
    finally:
        killer.cancel()
    replies += [json.loads(line) for line in rest.splitlines() if line.strip()]
    assert all(r.get("jsonrpc") == "2.0" for r in replies)
    by_id = {r.get("id"): r for r in replies}
    assert 3 in by_id, stderr[-2000:]
    assert {t["name"] for t in by_id[2]["result"]["tools"]} == EXPECTED_TOOLS
    assert "CV yet" in by_id[3]["result"]["content"][0]["text"]
    assert "mcp server started" in stderr


def test_s10_t15_packaging(monkeypatch, capsys) -> None:
    """S10-T15: importing core, conversation, api and the CLI loads no mcp module; `groundcv
    mcp` without the extra exits with the install hint; the licence check passes with the
    extra installed."""
    code = (
        "import sys, core.cli, core.tools, conversation.engine, conversation.agent, api.app;"
        "print([m for m in sys.modules if m == 'mcp' or m.startswith(('mcp.', 'mcp_'))])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    )
    assert out.stdout.strip() == "[]"
    import importlib.util

    import typer

    from core import cli

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "mcp" else real(name, *a)
    )
    with pytest.raises(typer.Exit) as exc:
        cli.mcp_command()
    assert exc.value.exit_code == 1
    assert "uv sync --extra mcp" in capsys.readouterr().err
    licences = subprocess.run(
        [sys.executable, "scripts/check_licenses.py"], capture_output=True, text=True, timeout=120
    )
    assert licences.returncode == 0, licences.stdout[-2000:]
    assert importlib.util.find_spec("mcp_types") is not None  # checked with the extra installed


async def test_s10_t13_long_inputs_get_plain_replies(tmp_path) -> None:
    """S10-T13 (R45, hard rule 11): an over-long rewording instruction is refused by its input
    model, and a message too long for num_ctx gets the plain "too long" reply."""
    ctx = make_ctx(tmp_path, _fake())
    async with _client(ctx) as client:
        result = await client.call_tool("revise_addition", {"number": 1, "instruction": "x" * 401})
        assert result.is_error and "instruction" in result.content[0].text
        result = await client.call_tool("career", {"question": "word " * 6000})
        assert result.is_error and "too long" in result.content[0].text


async def test_s10_r41_one_session_and_busy_lock(tmp_path) -> None:
    """R41 (resolution over build 14): MCP attaches to the one active session per install and
    takes the engine's busy lock, so a call while a web or terminal step runs gets the busy
    reply and runs nothing."""
    import fcntl

    from conversation.engine import BUSY_REPLY as ENGINE_BUSY
    from mcp_server.server import BUSY_REPLY, SESSION

    assert SESSION == "default" and BUSY_REPLY == ENGINE_BUSY
    ctx = make_ctx(tmp_path, _fake())
    folder = ctx.settings.home_dir / "sessions" / SESSION
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".busy").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a step is running elsewhere
        async with _client(ctx) as client:
            result = await client.call_tool("profile_view", {})
        assert result.is_error and result.content[0].text == BUSY_REPLY
        fcntl.flock(held, fcntl.LOCK_UN)
    async with _client(ctx) as client:
        result = await client.call_tool("profile_view", {})
    assert not result.is_error
