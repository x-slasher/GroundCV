"""Stage 7 live tests: traced live session (S7-L01), quantization study (S7-L02) and the
OpenVINO benchmark (S7-L03). Synthetic data only. Timings are informational (R48)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from conversation.states import State
from core import tracing
from evals.metrics import REPORTS_DIR, load_baseline
from tests.stage5.helpers import replies, say, state_of

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[2]
Q8_TAG = "gemma4:e4b-it-q8_0"
OPENVINO_HF_ID = "OpenVINO/gemma-4-E4B-it-int4-ov"


@pytest.mark.needs_lo
async def test_s7_l01_traced_live_session(cv_fixtures, tmp_path, monkeypatch) -> None:
    """S7-L01: a traced live session on a synthetic CV and JD (results, answers, approval,
    delivery). The trace report, timings only, is written for PROGRESS.md."""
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
    path = tracing.session_trace(app.settings.home_dir)
    spans = tracing.read_trace(path)
    summary = tracing.summarise(spans)
    report = tracing.render_report(summary)
    print(report)
    (REPORTS_DIR / "stage7_trace.txt").write_text(report + "\n")
    (REPORTS_DIR / "stage7_trace.json").write_text(json.dumps(summary, indent=1) + "\n")
    llm = [s for s in spans if s["name"] == "llm.chat"]
    assert llm and all(s["attrs"].get("prompt_tokens", 0) > 0 for s in llm)
    assert any(s["attrs"].get("prompt_eval_s", 0) > 0 for s in llm)
    assert {"turn", "tool.analyze", "tool.build_cv", "render"} <= set(summary["steps"])
    raw = path.read_text()
    assert "Company B" not in raw and "Kafka" not in raw  # no content in a live trace either


def test_s7_l02_quantization_study() -> None:
    """S7-L02: the study runs on the default model and its Q8_0 build; PERFORMANCE.md is
    written and the recommendation follows the rule (passes every gate and is faster or
    smaller, else the default stays)."""
    from core.config import get_settings
    from scripts import quant_study as qs

    settings = get_settings()
    tags = [settings.model, Q8_TAG]
    missing = [t for t in tags if t not in qs.installed_tags(settings)]
    assert not missing, f"pull first (asks before downloading): {missing}"
    assert qs.main(["--tags", ",".join(tags)]) == 0
    rows = json.loads(qs.REPORT_JSON.read_text())
    assert [r["tag"] for r in rows] == tags
    results = [qs.TagResult(**r) for r in rows]
    tag, _ = qs.recommend(results, settings.model, load_baseline())
    text = qs.DEFAULT_OUT.read_text()
    assert f"`{tag}`:" in text.split("## Recommendation", 1)[1]
    assert all(not r.error for r in results), [r.error for r in results]


def test_s7_l03_openvino_benchmark() -> None:
    """S7-L03: the OpenVINO benchmark runs against Ollama on the same eval; the adoption
    decision and its numbers are recorded."""
    if importlib.util.find_spec("openvino_genai") is None:
        pytest.fail("OpenVINO GenAI is not installed: uv sync --extra openvino")
    from scripts import bench_openvino as bo

    assert bo.main(["--hf-id", OPENVINO_HF_ID, "--device", "CPU", "--yes"]) == 0
    report = json.loads(bo.REPORT.read_text())
    assert "adopt" in report and report["reasons"] is not None
    assert report["openvino"] or report["openvino_error"]
    text = bo.PERFORMANCE.read_text()
    assert "## OpenVINO" in text and "Decision:" in text
