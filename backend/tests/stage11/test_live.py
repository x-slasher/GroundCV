"""Stage 11 live tests: traced live session (S11-L01) and the parallel decision (S11-L02).
Synthetic data only. Timings are informational (R48)."""

from __future__ import annotations

import json

import pytest

from conversation.states import State
from core import tracing
from core.config import Settings
from evals.metrics import REPORTS_DIR
from tests.stage5.helpers import replies, say, state_of

pytestmark = pytest.mark.live


@pytest.mark.needs_lo
async def test_s11_l01_traced_live_session(cv_fixtures, tmp_path, monkeypatch) -> None:
    """S11-L01: the S7-L01 session (results, answers, approval, delivery), traced, with the
    Stage 11 changes. The trace report, timings only, is written for PROGRESS.md."""
    from conversation.engine import Engine
    from core.app_context import build_app_context
    from core.store.profile import Profile
    from core.store.session import FileSessionStore
    from core.tools import ToolContext
    from tests.stage5.test_session_lo import BULK, _jd

    monkeypatch.setenv("GROUNDCV_TRACE", "1")
    monkeypatch.setattr(tracing, "_tracer", None)
    app = build_app_context()
    ctx = ToolContext(
        app.llm,
        app.settings,
        Profile(app.settings, home=tmp_path / "home"),
        FileSessionStore(app.settings.home_dir / "sessions"),
    )
    engine = Engine(ctx)
    steps = [
        (_jd(cv_fixtures), [str(cv_fixtures.path("cv_reference"))]),
        (BULK, []),
        ("company B", []),
        ("11: only locally", []),
        ("go ahead", []),
        ("approve, give me pdf", []),
    ]
    try:
        for message, files in steps:
            events = await say(engine, message, files)
            print(replies(events)[-1][:100] if replies(events) else "")
            if state_of(engine).conv_state == State.DELIVERED:
                break
    finally:
        await app.aclose()
        tracing._tracer = None
    assert state_of(engine).conv_state == State.DELIVERED
    path = tracing.session_trace(app.settings.home_dir)
    spans = tracing.read_trace(path)
    summary = tracing.summarise(spans)
    report = tracing.render_report(summary)
    print(report)
    (REPORTS_DIR / "stage11_trace.txt").write_text(report + "\n")
    (REPORTS_DIR / "stage11_trace.json").write_text(json.dumps(summary, indent=1) + "\n")
    assert {"turn", "tool.analyze", "tool.build_cv", "render"} <= set(summary["steps"])
    raw = path.read_text()
    assert "Company B" not in raw and "Kafka" not in raw  # no content in a live trace either


def test_s11_l02_parallel_decision() -> None:
    """S11-L02: first-analysis time with `llm_parallel` 1 and 2 (3 runs each) against Ollama
    with OLLAMA_NUM_PARALLEL=2; the default follows the 15% rule."""
    from scripts import bench_parallel as bp

    assert bp.main(["--runs", "3"]) == 0
    data = json.loads(bp.REPORT.read_text())
    assert len(data["seconds"]["1"]) == len(data["seconds"]["2"]) == 3
    gain, decision = bp.decide(data["median"]["1"], data["median"]["2"])
    assert decision == data["decision"]
    assert Settings().llm_parallel == decision, data["reason"]
