"""Stage 10 live tests S10-L01 to S10-L03 (Ollama with the configured model). S10-L01 reads
the adoption report written by `uv run python -m evals.change_requests --adoption`."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from conversation.states import State
from core.config import Settings, get_settings
from core.llm import OllamaClient
from evals import change_requests as cr

pytestmark = pytest.mark.live


def test_s10_l01_adoption_decision_matches_default() -> None:
    """S10-L01: the change-request eval ran 3 times with the agent on and 3 times off on the
    test split; the decision follows build 8 and the default for GROUNDCV_AGENT matches it."""
    assert cr.ADOPTION_PATH.is_file(), "no report: run python -m evals.change_requests --adoption"
    report = json.loads(cr.ADOPTION_PATH.read_text())
    assert len(report["on"]["success"]) == len(report["off"]["success"]) == cr.ADOPTION_RUNS
    adopt, _ = cr.decide(
        report["on"]["success"], report["off"]["success"], report["on"]["violations"]
    )
    assert adopt == report["adopt"]
    assert Settings.model_fields["agent"].default is report["adopt"]


@pytest.mark.needs_lo
async def test_s10_l02_free_form_changes_after_delivery(cv_fixtures, tmp_path) -> None:
    """S10-L02: a live session on a synthetic CV, then three free-form change requests after
    delivery (reword an added line, remove one and keep one page, add a described new fact and
    approve it). Every delivered line passes the final check and job titles are unchanged."""
    from docx import Document

    from core.verify import code_check

    base = get_settings().model_copy(update={"agent": True})
    engine = cr._engine(tmp_path / "home", True, base)
    spec = cr.SituationSpec(conv_state="DELIVERED", answers=["kafka", "kubernetes"])
    await cr.setup(engine, spec, cv_fixtures.dir)  # scripted set-up, with a recorded build
    bank = engine.ctx.profile.load_fact_bank()
    titles = [r.title for r in bank.roles()]
    async with OllamaClient(base) as client:
        engine.ctx.llm = client
        for request in (
            "make the Kafka line you added shorter",
            "take out the Kubernetes skill you added and keep it to one page",
            "also add that I used Terraform at Company B for the CI setup",
        ):
            events = await cr._say(engine, request)
            assert any(e.type == "reply" for e in events), request
        state = engine.ctx.sessions.get("default")
        if state.conv_state == State.PROPOSE_ADDITIONS:
            await cr._say(engine, "approve")
        state = engine.ctx.sessions.get("default")
        assert state.delivered, state.conv_state
    docx = next(p for p in state.delivered if p.endswith(".docx"))
    text = "\n".join(p.text for p in Document(docx).paragraphs)
    for item in state.approved:
        if item.kind not in ("bullet", "project") or item.number in state.removed_additions:
            continue
        sources, level = cr._sources(engine, state, item)
        if item.text in text:
            assert code_check(item.text, sources, level=level) == [], item.text
    after = engine.ctx.profile.load_fact_bank()
    assert [r.title for r in after.roles()] == titles
    for title in titles:
        if title:
            assert title in text


@pytest.mark.needs_lo
@pytest.mark.needs_mcp
async def test_s10_l03_mcp_over_stdio(cv_fixtures, tmp_path) -> None:
    """S10-L03: `groundcv mcp` as a subprocess with the real model: analyze to build on a
    synthetic fixture over stdio; the DOCX passes the render checks (inside build_cv)."""
    from mcp import Client, StdioServerParameters

    env = dict(os.environ) | {"GROUNDCV_HOME": str(tmp_path / "home")}
    env.pop("GROUNDCV_LLM", None)
    env.pop("GROUNDCV_TESTING", None)
    real_models = Path(os.environ.get("GROUNDCV_HOME", "~/.groundcv")).expanduser() / "models"
    if real_models.is_dir():
        (tmp_path / "home").mkdir()
        (tmp_path / "home" / "models").symlink_to(real_models, target_is_directory=True)
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "core.cli", "mcp"], env=env, cwd=str(Path.cwd())
    )
    upload = tmp_path / "cv.docx"
    upload.write_bytes(cv_fixtures.path("cv_reference").read_bytes())
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    async with Client(params, read_timeout_seconds=900) as client:
        result = await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(upload)})
        assert not result.is_error and result.structured_content["ok"]
        message = (
            "Kafka: yes, at Company B I ran order events on Kafka in production, about 50k a "
            "day. Kubernetes: no. Terraform: no. Team leadership: no."
        )
        result = await client.call_tool("record_answers", {"message": message})
        assert not result.is_error
        result = await client.call_tool("propose_additions", {})
        assert not result.is_error
        if result.structured_content["items"]:
            result = await client.call_tool("approve_additions", {"message": "approve"})
            assert not result.is_error
        result = await client.call_tool("build_cv", {"format": "docx", "keep_extra_page": True})
    out = result.structured_content
    assert not result.is_error and out["status"] == "ok", result.content[0].text
    assert out["docx"] and Path(out["docx"]).is_file()
