"""S2-T05, S2-T06, S2-T12, S2-T14: fact extraction."""

from __future__ import annotations

from datetime import date

from core.budget import estimate_messages, estimate_tokens
from core.config import Settings
from core.extract import extract_facts, skill_items
from core.ingest.pipeline import ingest
from core.results import build_view
from core.schemas import FactBank, ScoreResult
from tests.stage2.helpers import cv_lines, extract_responder, fake_extractor

TODAY = date(2026, 11, 1)


async def test_s2_t05_extraction_addresses_resolve(cv_fixtures, tmp_path) -> None:
    """S2-T05: the result validates; every fact address resolves in the region map; a fact
    with an address that was not in the input is dropped."""
    result = ingest(cv_fixtures.path("cv_single_column"), tmp_path)
    fake = fake_extractor()

    def with_invented(messages):
        reply = extract_responder(messages)
        reply["facts"].append({"address": "body/p[999]", "kind": "bullet"})
        return reply

    fake.queue("extract_cv", with_invented)
    bank = await extract_facts(result.region_map, fake, Settings(), TODAY)
    FactBank.model_validate(bank.model_dump())
    inputs = set()
    for call in fake.calls_for("extract_cv"):
        inputs |= {address for address, _ in cv_lines(call.messages)[1]}
    known = {r.address for r in result.region_map.regions}
    for f in bank.facts:
        assert f.address in known
        result.region_map.resolve(f.address)
        assert f.text and f.text in " ".join(result.region_map.get(f.address).text.split())
    assert "body/p[999]" not in {f.address for f in bank.facts}
    assert inputs <= known

    roles = bank.roles()
    assert [r.title for r in roles] == [
        "Senior Backend Engineer",
        "Backend Engineer",
        "Junior Developer",
    ]
    assert [r.company for r in roles] == [
        "Northwind Logistics",
        "Bluefin Analytics",
        "Harbor Web Studio",
    ]
    assert roles[0].start == "Mar 2021" and roles[0].end == "Present"
    assert len(bank.bullets_for(roles[1].id)) == 4  # includes the fragmented bullet
    skills = [f.text for f in bank.by_kind("skill")]
    assert skills == ["Python", "Go", "TypeScript", "SQL", "Docker", "Git"]
    assert bank.by_kind("skill")[0].label == "Languages"
    assert bank.uncertain == []


async def test_s2_t06_data_table_rows_without_model(cv_fixtures, tmp_path) -> None:
    """S2-T06: education data table rows become structured facts with no model call."""
    result = ingest(cv_fixtures.path("cv_data_tables"), tmp_path)
    fake = fake_extractor()
    bank = await extract_facts(result.region_map, fake, Settings(), TODAY)
    table_addresses = {r.address for r in result.region_map.regions if r.region == "data_table"}
    for call in fake.calls:
        sent = {address for address, _ in cv_lines(call.messages)[1]}
        assert not sent & table_addresses
        assert cv_lines(call.messages)[0] == "experience"
    expected = cv_fixtures.expected["cv_data_tables.docx"]["education_rows"]
    education = bank.by_kind("education")
    got = [{k: getattr(f, k) for k in ("institute", "degree", "result", "year")} for f in education]
    assert got == expected
    skills = bank.by_kind("skill")
    assert [s.text for s in skills][:3] == ["Python", "SQL", "Scala"]
    assert skills[0].label == "Languages" and len(skills) == 9


async def test_s2_t12_role_without_dates_becomes_question(cv_fixtures, tmp_path) -> None:
    """S2-T12: a role without dates appears as a question in the results view."""
    result = ingest(cv_fixtures.path("cv_single_column"), tmp_path)
    fake = fake_extractor()

    def no_dates(messages):
        reply = extract_responder(messages)
        for item in reply["facts"]:
            item["start"] = item["end"] = ""
        return reply

    first = result.region_map.get("body/p[5]")
    first.text = "Senior Backend Engineer, Northwind Logistics"  # dates removed from the CV line
    fake.queue("extract_cv", no_dates)
    bank = await extract_facts(result.region_map, fake, Settings(), TODAY)
    (item,) = bank.uncertain
    assert item.kind == "role_without_dates" and item.fact_id == bank.roles()[0].id
    view = build_view([], [], ScoreResult(score=None, reason="x"), bank)
    assert len(view.questions) == 1
    assert "Senior Backend Engineer, Northwind Logistics" in view.questions[0]
    assert "When did you start" in view.questions[0]


async def test_s2_t14_long_cv_one_call_per_role_within_budget(cv_fixtures, tmp_path) -> None:
    """S2-T14: a long CV makes one call per section or role, and no call exceeds the budget."""
    result = ingest(cv_fixtures.path("cv_long"), tmp_path)
    settings = Settings()
    fake = fake_extractor(num_ctx=settings.num_ctx)
    bank = await extract_facts(result.region_map, fake, settings, TODAY)
    roles = cv_fixtures.expected["cv_long.docx"]["roles"]
    calls = fake.calls_for("extract_cv")
    sections = [cv_lines(c.messages)[0] for c in calls]
    assert sections.count("experience") == roles
    assert sections.count("education") == 1
    assert len(calls) == roles + 1  # projects, certifications, skills, summary: no call
    for call in calls:
        assert call.prompt_tokens + 1024 <= settings.num_ctx
    # The whole CV in one call would not fit: text + prompt + output budget > num_ctx.
    whole_cv = "\n".join(f"{r.address} | {r.text}" for r in result.region_map.regions)
    overhead = estimate_messages(calls[0].messages[:1], settings.chars_per_token)
    assert estimate_tokens(whole_cv, settings.chars_per_token) + overhead + 1024 > settings.num_ctx
    assert len(bank.roles()) == roles
    assert all(len(bank.bullets_for(r.id)) == 7 for r in bank.roles())


def test_skill_line_splitting() -> None:
    assert skill_items("Languages: Python, Go, TypeScript") == (
        "Languages",
        ["Python", "Go", "TypeScript"],
    )
    assert skill_items("Python (Django, Flask) | Docker") == (
        None,
        ["Python (Django, Flask)", "Docker"],
    )
    assert skill_items("Experienced in building large systems with many moving parts.") is None
