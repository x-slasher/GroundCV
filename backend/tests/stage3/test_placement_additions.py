"""S3-T04, T05, T09, T10, T21: placement, drafting with level checks, approval."""

from __future__ import annotations

import pytest

from core.additions import approve, propose, template_sentence
from core.config import Settings
from core.extract import extract_facts
from core.ingest.pipeline import ingest
from core.llm_fake import FakeLLM
from core.placement import place
from core.schemas import Answer, FactBank, ProposedAddition
from core.verify import level_violations
from tests.stage2.helpers import fake_extractor, req
from tests.stage3.helpers import TODAY


async def _cv(cv_fixtures, tmp_path, name: str):
    result = ingest(cv_fixtures.path(name), tmp_path / name)
    bank = await extract_facts(result.region_map, fake_extractor(), Settings(), TODAY)
    return bank, result.region_map.regions


async def test_s3_t04_familiar_goes_to_skills_only(cv_fixtures, tmp_path) -> None:
    """S3-T04: level familiar places the skill in the skills section and never creates a
    bullet (no drafting call)."""
    bank, regions = await _cv(cv_fixtures, tmp_path, "cv_single_column")
    fake = FakeLLM()
    answer = Answer(
        key="kafka",
        requirement_text="Kafka",
        level="familiar",
        where="Northwind Logistics",
        what="tried it in a workshop",
    )
    proposal = await propose([answer], [req("R1", "Kafka")], bank, regions, fake)
    assert [i.kind for i in proposal.items] == ["skill"]
    assert proposal.items[0].section == "skills" and proposal.items[0].text == "Kafka"
    assert fake.calls == []


async def test_s3_t05_redraft_then_template_then_drop(cv_fixtures, tmp_path) -> None:
    """S3-T05 (R9): a draft with a forbidden word is redrafted once; failing again falls back
    to a template sentence from the answer fields; if that fails too the item is dropped."""
    bank, regions = await _cv(cv_fixtures, tmp_path, "cv_single_column")
    answer = Answer(
        key="kafka",
        requirement_text="Kafka",
        level="used",
        where="Northwind Logistics",
        what="order events",
        scale="about 50k a day",
    )
    fake = FakeLLM()
    fake.queue("draft_addition", {"text": "Led the Kafka migration for order events."})
    fake.queue("draft_addition", {"text": "Architected Kafka order events for 2 million users."})
    proposal = await propose([answer], [req("R1", "Kafka")], bank, regions, fake)
    calls = fake.calls_for("draft_addition")
    assert len(calls) == 2
    assert (
        "<problems>" in calls[1].messages[1]["content"] and "led" in calls[1].messages[1]["content"]
    )
    bullet = next(i for i in proposal.items if i.kind == "bullet")
    assert bullet.text == template_sentence(answer, "Kafka")
    assert bullet.text == "Used Kafka for order events, about 50k a day."
    assert level_violations(bullet.text, "used") == []

    good = FakeLLM().queue(
        "draft_addition", {"text": "Processed order events on Kafka, about 50k a day."}
    )
    ok = await propose([answer], [req("R1", "Kafka")], bank, regions, good)
    assert next(i for i in ok.items if i.kind == "bullet").text.startswith("Processed")

    # The template itself fails when the user's own words carry a forbidden term for the level.
    bad = answer.model_copy(update={"what": "led the order events team"})
    failing = FakeLLM()
    failing.queue("draft_addition", {"text": "Led order events."})
    failing.queue("draft_addition", {"text": "Led order events again."})
    dropped = await propose([bad], [req("R1", "Kafka")], bank, regions, failing)
    assert [i.kind for i in dropped.items] == ["skill"] or dropped.items == []
    assert dropped.dropped and dropped.dropped[0][0] == "Kafka"


async def test_s3_t09_placement_table(cv_fixtures, tmp_path) -> None:
    """S3-T09: every row of the PLAN 4.6 table; a certification without a certifications
    section goes to the closest existing section or ask_user, never a new section."""
    single, single_regions = await _cv(cv_fixtures, tmp_path, "cv_single_column")
    long_, long_regions = await _cv(cv_fixtures, tmp_path, "cv_long")

    skill_only = place(Answer(key="k", level="familiar"), "Kafka", single, single_regions)
    assert skill_only.kind == "skill" and skill_only.section == "skills"
    no_context = place(Answer(key="k", level="used", kind="skill"), "Kafka", single, single_regions)
    assert no_context.kind == "skill"

    work = place(
        Answer(key="k", level="production", where="Bluefin Analytics"),
        "Kafka",
        single,
        single_regions,
    )
    role = next(r for r in single.roles() if r.company == "Bluefin Analytics")
    assert work.kind == "bullet" and work.role_id == role.id
    assert work.target_address == single.bullets_for(role.id)[-1].address
    assert work.skill_address is not None  # Kafka is not listed yet
    listed = place(
        Answer(key="p", level="used", where="Bluefin Analytics"), "Python", single, single_regions
    )
    assert listed.kind == "bullet" and listed.skill_address is None

    project = place(
        Answer(key="k", level="used", kind="project", where="personal project"),
        "Rust",
        long_,
        long_regions,
    )
    assert project.kind == "project" and project.section == "projects"
    assert (
        place(Answer(key="k", level="used", kind="project"), "Rust", single, single_regions).kind
        == "ask_user"
    )

    cert = place(
        Answer(key="c", level="used", kind="certification", what="AWS Certified Developer"),
        "AWS",
        long_,
        long_regions,
    )
    assert cert.kind == "certification" and cert.section == "certifications"
    closest = place(
        Answer(key="c", level="used", kind="certification"), "AWS", single, single_regions
    )
    assert closest.kind == "certification" and closest.section == "education"
    no_edu = [r for r in single_regions if r.section != "education"]
    assert (
        place(Answer(key="c", level="used", kind="certification"), "AWS", single, no_edu).kind
        == "ask_user"
    )

    unknown_role = place(
        Answer(key="k", level="used", where="Some Other Ltd"), "Kafka", single, single_regions
    )
    assert unknown_role.kind == "ask_user"
    sections = {r.section for r in single_regions}
    for p in (skill_only, work, closest):
        assert p.section in sections


def test_s3_t10_approval_commands() -> None:
    """S3-T10: items are numbered; "change 1 to ..." replaces item 1 (after the level check);
    "remove 2" drops item 2; only approved items are returned."""
    items = [
        ProposedAddition(
            number=1,
            kind="bullet",
            location="Company B, new bullet",
            text="Used Kafka for order events.",
            answer_key="kafka",
        ),
        ProposedAddition(
            number=2,
            kind="skill",
            location="Skills line: add Terraform",
            text="Terraform",
            answer_key="terraform",
        ),
        ProposedAddition(
            number=3,
            kind="skill",
            location="Skills line: add Kafka",
            text="Kafka",
            answer_key="kafka",
        ),
    ]
    answers = [Answer(key="kafka", level="used", what="order events", scale="50k a day")]
    edited = approve(
        items, "change 1 to Processed order events on Kafka, 50k a day. remove 2", answers
    )
    assert [i.number for i in edited.items] == [1, 3] and edited.approved == []
    assert edited.items[0].text == "Processed order events on Kafka, 50k a day"
    assert [i.number for i in edited.removed] == [2]

    refused = approve(items, "change 1 to Led the Kafka platform team", answers)
    assert refused.items[0].text == "Used Kafka for order events." and refused.problems

    done = approve(edited.items, "approve", answers)
    assert [i.number for i in done.approved] == [1, 3] and all(i.approved for i in done.approved)
    assert approve(items, "remove 9", answers).problems == ["There is no item 9."]


async def test_s3_t21_skill_goes_to_existing_skills_line(cv_fixtures, tmp_path) -> None:
    """S3-T21: placement for a skill returns an existing skills line address; with no skills
    line it returns ask_user."""
    bank, regions = await _cv(cv_fixtures, tmp_path, "cv_single_column")
    lines = {f.address: f.label for f in bank.by_kind("skill")}
    go_lang = place(Answer(key="r", level="familiar"), "Rust", bank, regions)
    assert go_lang.target_address in lines and lines[go_lang.target_address] == "Languages"
    tool = place(Answer(key="t", level="familiar"), "Terraform", bank, regions)
    assert lines[tool.target_address] == "Tools"
    no_skills = FactBank(facts=[f for f in bank.facts if f.kind != "skill"])
    assert place(Answer(key="r", level="familiar"), "Rust", no_skills, regions).kind == "ask_user"


@pytest.mark.parametrize(
    ("text", "level", "bad"),
    [
        ("Led a team of 4 on Kafka.", "used", ["led"]),
        ("Architected the event platform.", "familiar", ["architected"]),
        ("Managed Kafka clusters in production.", "production", ["managed"]),
        ("Led a team of 4 on Kafka.", "led", []),
    ],
)
def test_level_words(text, level, bad) -> None:
    assert level_violations(text, level) == bad


async def test_s13_t47_a_duty_or_certificate_makes_a_proper_line(cv_fixtures, tmp_path) -> None:
    """S13-T47: without a usable draft, a duty is written in the user's own words or left out
    with a question, never as "Used plan the ..."; "I got my ..." is no certificate line."""
    bank, regions = await _cv(cv_fixtures, tmp_path, "cv_single_column")
    duty = req("R1", "Plan the delivery routes", "nice").model_copy(
        update={"duty": True, "key": "plan"}
    )
    yes = Answer(key="plan", level="used", where="Northwind Logistics", text="yes at Northwind")
    bad = {"text": "Led 400 people."}
    fake = FakeLLM().queue("draft_addition", bad).queue("draft_addition", bad)
    proposal = await propose([yes], [duty], bank, regions, fake)
    assert not proposal.items and "what you did" in proposal.dropped[0][1]
    fake = FakeLLM().queue("draft_addition", bad).queue("draft_addition", bad)
    said = yes.model_copy(update={"what": "drew the van routes for the north depot"})
    proposal = await propose([said], [duty], bank, regions, fake)
    assert [i.text for i in proposal.items] == ["Drew the van routes for the north depot."]
    cert = Answer(
        key="aid",
        requirement_text="First aid certificate",
        level="used",
        kind="certification",
        when="2024",
        text="I got my first aid certificate in 2024",
    )
    aid = req("R2", "First aid certificate").model_copy(update={"key": "aid"})
    proposal = await propose([cert], [aid], bank, regions, FakeLLM())
    assert proposal.items[0].text == "First aid certificate, 2024"


async def test_one_answer_for_two_requirements_makes_one_line(cv_fixtures, tmp_path) -> None:
    """Two requirements covered by the same work, with the same drafted line: the line is proposed
    once (found with the real models in Stage 18)."""
    bank, regions = await _cv(cv_fixtures, tmp_path, "cv_single_column")
    text = "Built a design system with 60 components used by 4 product teams."
    answers = [
        Answer(
            key=key,
            requirement_text=need,
            level="used",
            where="Northwind Logistics",
            what="a design system",
            scale=scale,
            text="yes, I built a design system with 60 components used by 4 product teams",
        )
        for key, need, scale in (
            ("systems", "Design systems", "60 components"),
            ("parts", "Shared components", "60 components, 4 product teams"),
        )
    ]
    needs = [
        req("R1", "Design systems").model_copy(update={"key": "systems"}),
        req("R2", "Shared components").model_copy(update={"key": "parts"}),
    ]
    fake = FakeLLM()
    fake.respond("draft_addition", lambda m: {"text": text})
    proposal = await propose(answers, needs, bank, regions, fake)
    assert [i.text for i in proposal.items if i.kind == "bullet"] == [text]
    assert [i.number for i in proposal.items] == list(range(1, len(proposal.items) + 1))
