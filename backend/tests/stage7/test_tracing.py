"""Stage 7 tracing: S7-T01 to S7-T08 (S7-T08 needs LibreOffice)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from core import tracing
from core.cli import app
from core.config import Settings
from core.ingest.pipeline import ingest
from core.llm import OllamaClient, build_messages
from core.store.cleanup import cleanup
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import make_engine, replies, say, state_of

ROOT = Path(__file__).resolve().parents[2]
MARKER_JD = "ZEBRAQUARTZ71"
MARKER_CHAT = "MARMOTLANTERN42"


@pytest.fixture
def traced(monkeypatch):
    """Tracing on, with a fresh private tracer provider."""
    monkeypatch.setenv("GROUNDCV_TRACE", "1")
    monkeypatch.setattr(tracing, "_tracer", None)
    yield
    tracing._tracer = None


def _jd(cv_fixtures, marker: str = "") -> str:
    text = (cv_fixtures.dir / "jd_reference.txt").read_text()
    if marker:
        text += f"\nAbout us: {marker} builds freight software for small shops.\n"
    return text


async def _short_session(engine, cv_fixtures, marker: str = "") -> None:
    """Results, then bulk answers (no LibreOffice needed)."""
    await say(engine, _jd(cv_fixtures, marker), [str(cv_fixtures.path("cv_reference"))])
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(10, "no"), answer(11, "no"), answer(12, "no"))
    )
    await say(engine, f"10 no, 11 no, 12 no. {MARKER_CHAT} is my old team name.")


def _trace_path(engine, session: str = "default") -> Path:
    return tracing.session_trace(engine.ctx.settings.home_dir, session)


def _spans(engine) -> list[dict]:
    return tracing.read_trace(_trace_path(engine))


# ---------------------------------------------------------------------------


async def test_s7_t01_tracing_off_by_default(cv_fixtures, tmp_path, monkeypatch) -> None:
    """S7-T01: tracing is off by default: a full scripted session makes no spans and no trace
    file, and the app never imports the OpenTelemetry SDK. (The OpenTelemetry API package is
    a FastAPI dependency and is imported by FastAPI itself; GroundCV turns FastAPI's own
    telemetry off, see S7-T04.)"""
    assert not tracing.enabled()

    def refuse() -> None:
        raise AssertionError("the tracer was built while tracing is off")

    monkeypatch.setattr(tracing, "_get_tracer", refuse)
    engine = make_engine(tmp_path)
    await _short_session(engine, cv_fixtures)
    assert state_of(engine).view is not None
    home = engine.ctx.settings.home_dir
    assert not list(home.rglob(tracing.TRACE_FILE))
    assert not list(tmp_path.rglob(tracing.TRACE_FILE))
    # A fresh interpreter that loads the whole app does not import opentelemetry.
    code = (
        "import sys, core.cli, core.tools, conversation.engine, api.app, core.llm\n"
        "from core import tracing\n"
        "with tracing.span('turn'): pass\n"
        "bad = sorted(m for m in sys.modules if m.startswith('opentelemetry.sdk'))\n"
        "print(','.join(bad))\n"
    )
    env = {k: v for k, v in __import__("os").environ.items() if k != "GROUNDCV_TRACE"}
    out = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.strip() == ""


async def test_s7_t02_spans_per_turn_tool_and_llm_call(cv_fixtures, tmp_path, traced) -> None:
    """S7-T02: with GROUNDCV_TRACE=1 a scripted session writes one JSONL trace with a span per
    turn, per tool run and per LLM call, correctly nested."""
    engine = make_engine(tmp_path)
    await _short_session(engine, cv_fixtures)
    spans = _spans(engine)
    by_id = {s["span_id"]: s for s in spans}
    names = [s["name"] for s in spans]
    turns = [s for s in spans if s["name"] == "turn"]
    assert len(turns) == 2
    assert all(t["parent_id"] is None for t in turns)
    tools = [s for s in spans if s["name"].startswith("tool.")]
    assert {"tool.analyze", "tool.record_answers"} <= {t["name"] for t in tools}
    llm = [s for s in spans if s["name"] == "llm.chat"]
    # One span per model call the session made.
    assert len(llm) == len(engine.ctx.llm.calls)
    assert {"route", "parse_answers"} <= {s["attrs"]["prompt"] for s in llm}
    assert "route" in names and "extract" in names and "match" in names

    def ancestors(span: dict) -> list[str]:
        out = []
        while span["parent_id"] is not None:
            span = by_id[span["parent_id"]]
            out.append(span["name"])
        return out

    for tool in tools:
        assert ancestors(tool)[-1] == "turn", tool["name"]
    for call in llm:
        chain = ancestors(call)
        assert chain[-1] == "turn"
        assert any(n.startswith("tool.") or n == "route" for n in chain), chain
    assert all(s["attrs"].get("status") in ("ok", "precondition") for s in tools)
    assert all(s["seconds"] >= 0 for s in spans)


async def test_s7_t03_no_content_in_traces(cv_fixtures, tmp_path, traced) -> None:
    """S7-T03: markers in the JD and in the user's messages, every CV line and every JD line
    are absent from the trace; every attribute key is allowlisted and every value is a number,
    boolean or allowed identifier."""
    engine = make_engine(tmp_path)
    await _short_session(engine, cv_fixtures, MARKER_JD)
    raw = _trace_path(engine).read_text(encoding="utf-8")
    assert MARKER_JD not in raw and MARKER_CHAT not in raw
    cv = ingest(cv_fixtures.path("cv_reference"), tmp_path / "cvcheck")
    cv_lines = [r.text.strip() for r in cv.region_map.regions if len(r.text.strip()) >= 6]
    jd_lines = [
        line.strip() for line in _jd(cv_fixtures, MARKER_JD).splitlines() if len(line.strip()) >= 6
    ]
    assert cv_lines and jd_lines
    for line in cv_lines + jd_lines:
        assert line not in raw, "content found in the trace"
    for span in tracing.read_trace(_trace_path(engine)):
        assert span["name"] in tracing.SPAN_NAMES or span["name"].startswith("tool.")
        assert set(span) == {
            "name",
            "trace_id",
            "span_id",
            "parent_id",
            "start",
            "seconds",
            "attrs",
        }
        for key, value in span["attrs"].items():
            assert key in tracing.ALLOWED_ATTRS, key
            assert tracing.clean_value(key, value) == value, key
            assert isinstance(value, (int, float, bool)) or (
                isinstance(value, str) and " " not in value
            )


def test_s7_t03_free_text_attributes_are_dropped(tmp_path, traced) -> None:
    """S7-T03 (defence): a caller passing free text or an unknown key gets it dropped."""
    target = tmp_path / "t.jsonl"
    with tracing.bind(target), tracing.span("llm.chat") as span:
        span.set(prompt="Led a team of five engineers", note="secret", count="3", model="x y")
    (record,) = tracing.read_trace(target)
    assert record["attrs"] == {"status": "ok"}
    assert "Led a team" not in target.read_text() and "secret" not in target.read_text()


def test_s7_t03_exception_messages_never_recorded(tmp_path, traced) -> None:
    """S7-T03 (defence): a failing step records only the exception class name."""
    target = tmp_path / "t.jsonl"
    with pytest.raises(ValueError), tracing.bind(target), tracing.span("extract"):
        raise ValueError("Senior Backend Engineer at Company B")
    raw = target.read_text()
    (record,) = tracing.read_trace(target)
    assert record["attrs"] == {"status": "error", "error": "ValueError"}
    assert "Company B" not in raw


async def test_s7_t04_no_network_and_otel_env_ignored(
    cv_fixtures, tmp_path, traced, socket_guard, monkeypatch
) -> None:
    """S7-T04: a traced session connects only to 127.0.0.1; OTEL_* settings change nothing and
    no OTLP exporter package is installed."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector.example.com:4318")
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "otlp,console")
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "leak")
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "0")
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    from api.app import create_app

    assert not create_app(Settings())._native_telemetry.enabled()
    engine = make_engine(tmp_path)
    await _short_session(engine, cv_fixtures)
    spans = _spans(engine)
    assert spans, "the always_off sampler from the environment must be ignored"
    assert any(s["attrs"] for s in spans), "the attribute limit from the environment is ignored"
    assert "leak" not in _trace_path(engine).read_text()
    from tests.conftest import _is_local

    assert all(_is_local(address) for address in socket_guard.attempts)
    assert importlib.util.find_spec("opentelemetry.exporter") is None


async def test_s7_t05_llm_span_carries_ollama_stats(tmp_path, traced) -> None:
    """S7-T05: the LLM span records prompt name, token counts, prompt-eval, eval and load
    seconds and retries from Ollama's response."""
    replies_iter = iter(['{"ok": tru', '{"ok": true}'])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": next(replies_iter)},
                "prompt_eval_count": 120,
                "prompt_eval_duration": 1_500_000_000,
                "eval_count": 8,
                "eval_duration": 400_000_000,
                "load_duration": 250_000_000,
            },
        )

    settings = Settings()
    client = OllamaClient(settings, transport=httpx.MockTransport(handler))
    target = tmp_path / "t.jsonl"
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "title": "Ok"}
    with tracing.bind(target):
        await client.chat("ping", build_messages("ping"), schema)
    await client.aclose()
    (span,) = tracing.read_trace(target)
    attrs = span["attrs"]
    assert span["name"] == "llm.chat"
    assert attrs["prompt"] == "ping" and attrs["model"] == settings.model
    assert attrs["attempts"] == 2 and attrs["retries"] == 1
    assert attrs["prompt_tokens"] == 240 and attrs["output_tokens"] == 16
    assert attrs["prompt_eval_s"] == 3.0 and attrs["eval_s"] == 0.8 and attrs["load_s"] == 0.5
    assert attrs["prompt_tokens_est"] > 0 and attrs["schema_call"] is True
    assert attrs["status"] == "ok"


async def test_s7_t06_trace_deleted_with_the_session(cv_fixtures, tmp_path, traced) -> None:
    """S7-T06: trace files go with the session: on a new JD, on profile deletion and after
    24 hours of inactivity."""
    engine = make_engine(tmp_path)
    await _short_session(engine, cv_fixtures)
    first = {s["span_id"] for s in _spans(engine)}
    assert first
    # A new JD: the previous job's spans are gone.
    await say(engine, _jd(cv_fixtures).replace("Senior", "Lead"))
    after_jd = {s["span_id"] for s in _spans(engine)}
    assert not first & after_jd
    # Profile deletion: earlier spans are gone.
    await say(engine, "delete my profile")
    await say(engine, "yes, delete")
    after_delete = {s["span_id"] for s in _spans(engine)} if _trace_path(engine).exists() else set()
    assert not after_jd & after_delete
    # 24 hours of inactivity: the session folder, trace included, is deleted.
    await _short_session(make_engine(tmp_path / "again"), cv_fixtures)
    assert _trace_path(engine).exists()
    cleanup(engine.ctx.settings, now=time.time() + 25 * 3600)
    assert not _trace_path(engine).exists()


def test_s7_t07_trace_report(tmp_path) -> None:
    """S7-T07: `groundcv trace report` prints count, total, median and p95 per step and tokens
    per prompt; content smuggled into a trace file is never printed."""
    target = tmp_path / "trace.jsonl"
    rows = []
    for i, seconds in enumerate([1.0, 2.0, 3.0, 4.0, 10.0]):
        rows.append(
            {
                "name": "llm.chat",
                "trace_id": "0" * 32,
                "span_id": f"{i:016x}",
                "parent_id": None,
                "start": 0.0,
                "seconds": seconds,
                "attrs": {"prompt": "judge", "prompt_tokens": 100, "output_tokens": 10},
            }
        )
    rows.append(
        {
            "name": "Led a team of five",
            "trace_id": "0" * 32,
            "span_id": "f" * 16,
            "parent_id": None,
            "start": 0.0,
            "seconds": 0.5,
            "attrs": {"prompt": "Senior Backend Engineer at Company B"},
        }
    )
    target.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = CliRunner().invoke(app, ["trace", "report", str(target)])
    assert result.exit_code == 0, result.output
    out = result.stdout
    line = next(x for x in out.splitlines() if x.startswith("llm.chat"))
    assert line.split()[1:] == ["5", "20.00", "3.000", "10.000"]
    assert next(x for x in out.splitlines() if x.startswith("judge")).split()[1:4] == [
        "5",
        "500",
        "50",
    ]
    assert "Led a team" not in out and "Company B" not in out
    summary = json.loads(CliRunner().invoke(app, ["trace", "report", str(target), "--json"]).stdout)
    assert summary["steps"]["other"]["count"] == 1
    missing = CliRunner().invoke(app, ["trace", "report", str(tmp_path / "none.jsonl")])
    assert missing.exit_code == 1


@pytest.mark.needs_lo
async def test_s7_t08_tracing_changes_no_behaviour(cv_fixtures, tmp_path, monkeypatch) -> None:
    """S7-T08: the same scripted session with tracing off and on gives the same replies and a
    byte-identical DOCX."""
    from tests.stage5.test_session_lo import _reference_session

    async def run(folder: Path) -> tuple[list[list[str]], bytes]:
        monkeypatch.setenv("GROUNDCV_HOME", str(folder / "home"))
        engine = make_engine(folder)
        shape = await _reference_session(engine, cv_fixtures)
        pdf = Path(next(p for p in state_of(engine).delivered if p.endswith(".pdf")))
        docx = pdf.with_suffix(".docx")  # written next to the delivered PDF
        return [replies(events) for _, events in shape], docx.read_bytes()

    monkeypatch.delenv("GROUNDCV_TRACE", raising=False)
    off = await run(tmp_path / "off")
    monkeypatch.setenv("GROUNDCV_TRACE", "1")
    monkeypatch.setattr(tracing, "_tracer", None)
    try:
        on = await run(tmp_path / "on")
    finally:
        tracing._tracer = None
    assert off[0] == on[0]
    assert off[1] == on[1]
    assert tracing.session_trace(tmp_path / "on" / "home").is_file()
    assert not tracing.session_trace(tmp_path / "off" / "home").exists()
