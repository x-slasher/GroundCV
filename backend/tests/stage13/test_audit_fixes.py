"""Gaps found by the whole-system audit after Stage 13 (2026-12-21)."""

from __future__ import annotations

import pytest

from core.jd import ParsedRequirement, merge_requirements
from core.match import exact_match, kind_match
from core.qualities import is_quality
from tests.stage2.helpers import bank, fact, req


def _cv():
    return bank(
        fact("F001", "skill", "PostgreSQL"),
        fact("F002", "skill", "AWS"),
        fact("F003", "skill", "Python"),
        fact("F004", "bullet", "Cut cost by one third with two better tools for more teams."),
    )


def _match(text: str):
    requirement = req("R1", text)
    return exact_match(requirement, _cv()) or kind_match(requirement, _cv())


# -- AUDIT13-1: a quality word next to concrete work hid a real requirement ----


@pytest.mark.parametrize(
    "text",
    [
        "Strong communication with stakeholders",
        "Excellent written communication, including technical documentation",
        "Written communication in German",
        "Clear communication of financial results to the board",
        "Verbal communication with patients",
        "Commitment to safeguarding children",
        "Commitment to patient safety",
        "Ability to adapt the curriculum for pupils with special needs",
        "Creative skills in Adobe Photoshop",
        "Critical thinking in clinical assessment",
        "Proactively monitor production systems",
        "Experience building interpersonal training programmes",
    ],
)
def test_audit13_1_concrete_work_is_still_scored(text: str) -> None:
    """DECISIONS 43: only what a CV cannot show is left out of the score."""
    for category in ("skill", "soft"):
        assert not is_quality(req("R", text, category=category))


@pytest.mark.parametrize(
    "text",
    [
        "Excellent verbal and written communication skills",
        "Strong analytical and problem-solving skills",
        "Strong communication and collaboration skills",
        "Ability to communicate clearly with technical and non-technical colleagues",
        "Ability to adapt quickly to changing priorities",
        "Ability to solve problems: complex problem solving",
        "Proactive attitude",
        "Flexible and adaptable",
        "Strong interpersonal skills",
        "Commitment to quality",
        "Passion for teaching",
    ],
)
def test_audit13_1_plain_qualities_are_still_left_out(text: str) -> None:
    for category in ("skill", "soft"):
        assert is_quality(req("R", text, category=category))


# -- AUDIT13-2: "or" wording ---------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Experience with one or more message queues",
        "One or more frontend frameworks",
        "Two or more frontend frameworks",
        "One or two frontend frameworks",
        "Terraform or better",
    ],
)
def test_audit13_2_counting_words_match_nothing(text: str) -> None:
    """The CV line says "one", "two", "better" and "more": none of them is the skill."""
    assert _match(text) is None


@pytest.mark.parametrize(
    ("text", "fact_id"),
    [
        ("MySQL or other relational databases", "F001"),
        ("MySQL or another relational database", "F001"),
        ("MySQL, SQL Server or similar relational databases", "F001"),
        ("Experience with one or more cloud platforms", "F002"),
        ("At least one cloud platform", "F002"),
        ("GCP or equivalent cloud provider", "F002"),
        ("PostgreSQL or better", "F001"),
        ("Python, Go or Java", "F003"),
        ("Java, Python, or Go", "F003"),
        ("Experience with AWS, GCP, or Azure", "F002"),
    ],
)
def test_audit13_2_any_listed_alternative_counts(text: str, fact_id: str) -> None:
    found = _match(text)
    assert found is not None and found.status == "matched" and found.fact_ids == [fact_id]


@pytest.mark.parametrize(
    "text",
    [
        "Two or more cloud platforms",  # one is not two: the model decides
        "Deep knowledge of other relational databases",
        "Python and Django, Go or Java",  # "and" asks for both
    ],
)
def test_audit13_2_a_stronger_ask_is_not_decided_by_wording(text: str) -> None:
    assert _match(text) is None


# -- AUDIT13-3: "systems" can be the subject itself ----------------------------


async def test_audit13_3_design_systems_is_not_a_repeat_of_design() -> None:
    texts = ["Design", "Design systems", "Problem-solving", "Strong problem-solving abilities"]
    found = [ParsedRequirement(text=t, type="must", category="skill") for t in texts]
    kept = await merge_requirements(found)
    assert [r.text for r in kept] == ["Design", "Design systems", "Problem-solving"]
