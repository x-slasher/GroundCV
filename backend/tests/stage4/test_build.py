"""S4-T18, T19, T23: analysis-only, page budget choices, verification cannot be skipped."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from core import build
from core.build import BuildInput, build_cv
from core.config import Settings
from core.docx_package import DocxPackage
from core.ingest.pipeline import ingest
from core.ingest.region_map import build_region_map
from core.render import LayoutReport
from core.schemas import ProposedAddition
from core.tools import BuildInput as ToolInput
from core.verify import Verdict
from tests.stage4.helpers import TODAY, build_llm, job_for
from tests.stage18.helpers import grouped


def _text(path: Path, tmp: Path) -> str:
    return " ".join(r.text for r in build_region_map(DocxPackage.open(path, tmp)).regions)


@pytest.fixture
def fake_render(monkeypatch, tmp_path):
    """Renders without LibreOffice: 1 page, or 2 pages while the document holds `long_line`."""
    state = {"long_line": None, "calls": 0}

    async def render(docx, folder, settings):
        state["calls"] += 1
        folder.mkdir(parents=True, exist_ok=True)
        pdf = folder / "out.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        tailored = docx.name.startswith("trial")
        has_line = state["long_line"] and state["long_line"] in _text(docx, folder / "t")
        pages = 2 if tailored and has_line else 1
        return pdf, pages

    async def layout(*args, **kwargs):
        return LayoutReport()

    monkeypatch.setattr(build, "_render", render)
    monkeypatch.setattr(build, "layout_check", layout)
    return state


async def test_s4_t18_grouped_shapes_are_analysis_only(cv_fixtures, tmp_path) -> None:
    """S4-T18: a CV that cannot be edited returns analysis-only with a reason and writes no file.
    Until Stage 18 that was cv_canva_style; now it is the same CV with grouped shapes."""
    cv = grouped(cv_fixtures.path("cv_canva_style"), tmp_path / "grouped.docx")
    result = ingest(cv, tmp_path / "in")
    from core.schemas import FactBank

    job = BuildInput(
        baseline=result.baseline,
        original_name="cv.docx",
        bank=FactBank(),
        requirements=[],
        matches=[],
        approved=[],
        answers=[],
    )
    out = tmp_path / "out"
    got = await build_cv(job, build_llm(), Settings(), tmp_path / "w", out)
    assert got.status == "analysis_only" and got.docx is None and got.notes
    assert "can't make a tailored file" in got.notes[0]
    assert not out.exists() or list(out.iterdir()) == []


async def test_s4_t19_page_budget_choice(cv_fixtures, tmp_path, fake_render) -> None:
    """S4-T19: over the page budget with nothing to drop gives needs_user_choice listing the
    new lines; "remove 2" builds without it; "keep" delivers the longer file."""
    job = await job_for(cv_fixtures, tmp_path, "cv_single_column")
    second = job.approved[0].model_copy(
        update={"number": 2, "text": "Used Kafka for order events at about 50k a day."}
    )
    job.approved.append(second)
    fake_render["long_line"] = second.text
    # Every bullet is evidence, so none may be dropped.
    for match in job.matches:
        match.fact_ids = [b.id for b in job.bank.by_kind("bullet")]
    got = await build_cv(
        job, build_llm(), Settings(), tmp_path / "w1", tmp_path / "o1", today=TODAY
    )
    assert got.status == "needs_user_choice" and got.docx is None
    assert got.options == [f"1. {job.approved[0].text}", f"2. {second.text}"]

    removed = await build_cv(
        BuildInput(**{**job.__dict__, "remove_numbers": [2]}),
        build_llm(),
        Settings(),
        tmp_path / "w2",
        tmp_path / "o2",
        today=TODAY,
    )
    assert removed.status == "ok" and removed.pages == 1
    text = _text(removed.docx, tmp_path / "c2")
    assert job.approved[0].text in text and second.text not in text
    assert removed.docx.name == "cv_single_column_Example_Freight.docx"

    kept = await build_cv(
        BuildInput(**{**job.__dict__, "keep_extra_page": True}),
        build_llm(),
        Settings(),
        tmp_path / "w3",
        tmp_path / "o3",
        today=TODAY,
    )
    assert (
        kept.status == "ok" and kept.pages == 2 and second.text in _text(kept.docx, tmp_path / "c3")
    )


async def test_page_budget_drops_lowest_relevance_first(cv_fixtures, tmp_path, fake_render) -> None:
    job = await job_for(cv_fixtures, tmp_path, "cv_single_column")
    victim = min(
        (b for b in job.bank.by_kind("bullet") if b.role_id == job.bank.roles()[2].id),
        key=lambda b: b.address,
    )
    fake_render["long_line"] = victim.text

    async def scores(bank, requirements, matches, llm, cache):
        from core.plan_edits import BulletScore

        return {
            b.id: BulletScore(
                b.id, b.address, b.role_id, 0.1 if b.id == victim.id else 0.6, False, False
            )
            for b in bank.by_kind("bullet")
        }

    import core.build as b

    original = b.score_bullets
    b.score_bullets = scores
    try:
        got = await build_cv(
            job, build_llm(), Settings(), tmp_path / "w", tmp_path / "o", today=TODAY
        )
    finally:
        b.score_bullets = original
    assert got.status == "ok" and victim.text not in _text(got.docx, tmp_path / "c")
    assert any(op.op == "drop" for op in got.applied)
    assert "removed 1 less relevant" in " ".join(got.notes)


async def test_s4_t23_build_cannot_skip_checks(
    cv_fixtures, tmp_path, fake_render, monkeypatch
) -> None:
    """S4-T23: no parameter skips verification or render checks; a patched verifier failure
    keeps the unverified lines out; a failing layout check stops the build."""
    for target in (build_cv, BuildInput, ToolInput):
        names = set(inspect.signature(target).parameters) if callable(target) else set()
        names |= set(getattr(target, "model_fields", {})) | set(
            getattr(target, "__dataclass_fields__", {})
        )
        assert not any(w in n for n in names for w in ("skip", "verify", "check", "render", "no_"))

    job = await job_for(cv_fixtures, tmp_path, "cv_single_column")

    async def refuse(*args, **kwargs):
        return Verdict(False, "code", "patched failure")

    monkeypatch.setattr(build, "verify_line", refuse)
    got = await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "o", today=TODAY)
    text = _text(got.docx, tmp_path / "c")
    assert job.approved[0].text not in text
    assert all(op.op in ("move", "drop", "reorder_skills") for op in got.applied)
    assert any("left out" in n for n in got.notes)

    async def broken(*args, **kwargs):
        return LayoutReport(problems=["header on page 1 looks different"])

    monkeypatch.setattr(build, "layout_check", broken)
    failed = await build_cv(
        job, build_llm(), Settings(), tmp_path / "w2", tmp_path / "o2", today=TODAY
    )
    assert failed.status == "failed" and failed.docx is None and "layout" in failed.notes[-1]


async def test_failed_skill_add_is_reported(cv_fixtures, tmp_path, fake_render) -> None:
    """S4-T26 (build part): a skill that does not fit its text box is reported."""
    job = await job_for(cv_fixtures, tmp_path, "cv_textbox_sidebar", insert=False)
    line = next(f for f in job.bank.by_kind("skill") if f.text == "Kubernetes")
    job.approved = [
        ProposedAddition(
            number=1,
            kind="skill",
            location="Skills",
            approved=True,
            text="Terraform, Ansible, Prometheus and Grafana",
            answer_key="kafka",
            target_address=line.address,
        )
    ]
    job.answers[0] = job.answers[0].model_copy(
        update={
            "requirement_text": "Terraform, Ansible, Prometheus and Grafana",
            "level": "familiar",
        }
    )
    got = await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "o", today=TODAY)
    assert got.status == "ok"
    assert any("couldn't add" in n and "text box" in n for n in got.notes)
