"""Requirements traced back to their line in the job post (2026-12-21): an either/or line is one
requirement, and a line that led to nothing is not lost. All posts are synthetic."""

from __future__ import annotations

import pytest

from core.jd import ParsedRequirement, merge_requirements
from core.jd_lines import settle
from core.qualities import is_quality
from tests.stage2.helpers import req

POST = """Overview
We need someone who can learn how our tools and languages work.

Responsibilities
Ability to travel to customer sites is a part of daily work here.

Required qualifications
Strong knowledge of Python and PostgreSQL.
Ability to understand how compilers and runtimes behave internally rather than relying on tools.
Good communication skills.
3+ years with Java, Kotlin, or Scala.

Preferred qualifications
Experience with side projects, open-source contributions, or teaching yourself new tools.
Familiarity with message brokers.

Benefits
Experience a four-day week and a friendly team.
"""


async def _settled(*items, post=POST):
    found = [ParsedRequirement(text=t, type=k, category=c) for t, k, c in items]
    return settle(await merge_requirements(found), post)


ALL = (
    ("Python", "must", "skill"),
    ("PostgreSQL", "must", "skill"),
    ("Good communication skills", "must", "soft"),
    ("3+ years with Java", "must", "experience_years"),
    ("Java", "must", "skill"),
    ("Kotlin", "must", "skill"),
    ("Scala", "must", "skill"),
    ("Experience with side projects", "nice", "skill"),
    ("open-source contributions", "nice", "experience_years"),
    ("teaching yourself new tools", "nice", "skill"),
    ("Familiarity with message brokers", "nice", "skill"),
)


async def test_s13_t17_an_either_or_line_is_one_requirement() -> None:
    """S13-T17: "A, B, or C" asks for any one of them; "A and B" stays two."""
    got = {r.text: r for r in await _settled(*ALL)}
    assert "Java, Kotlin, or Scala" in got and "Kotlin" not in got and "Scala" not in got
    either = got[
        "Experience with side projects, open-source contributions, or teaching yourself new tools"
    ]  # noqa: E501
    assert (either.type, either.category) == ("nice", "skill")
    assert "open-source contributions" not in got
    assert "Python" in got and "PostgreSQL" in got and "3+ years with Java" in got
    ids = [r.id for r in await _settled(*ALL)]
    assert ids == [f"R{i}" for i in range(1, len(ids) + 1)]


async def test_s13_t18_a_line_that_led_to_nothing_is_added() -> None:
    """S13-T18: in the post's own words, with the section's type; a duty only as nice to have
    (DECISIONS 46), benefits never."""
    got = await _settled(*ALL)
    added = [r for r in got if "compilers" in r.text]
    assert [r.text for r in added] == [
        "Ability to understand how compilers and runtimes behave internally"
    ]
    assert added[0].type == "must" and added[0].category == "skill" and added[0].key
    assert not any("four-day" in r.text for r in got)
    assert all(r.type == "nice" for r in got if r.duty)
    assert not any("travel" in r.text for r in got if not r.duty)
    without = [i for i in ALL if "brokers" not in i[0]]
    brokers = [r for r in await _settled(*without) if "brokers" in r.text]
    assert [(r.text, r.type) for r in brokers] == [("Familiarity with message brokers", "nice")]


async def test_s13_t18_a_post_without_sections_is_left_alone() -> None:
    post = "We want a Python developer. Experience with Docker helps."
    got = await _settled(("Python", "must", "skill"), post=post)
    assert [r.text for r in got] == ["Python"]


@pytest.mark.parametrize(
    "text", ["Ability to identify requirement gaps", "Identify potential edge cases"]
)
def test_s13_t19_spotting_gaps_is_a_personal_quality(text: str) -> None:
    assert is_quality(req("R1", text))
    assert not is_quality(req("R1", "Ability to document development work"))


async def test_s13_t17_experience_without_years_is_not_a_years_item() -> None:
    """S13-T17: "experience with side projects" counts like any other item."""
    got = await _settled(
        ("Experience with side projects", "nice", "experience_years"),
        ("Three years of Scala", "must", "experience_years"),
        ("5+ yrs in support", "must", "experience_years"),
    )
    kinds = {r.text: r.category for r in got}
    assert kinds["Experience with side projects"] == "skill"
    assert kinds["Three years of Scala"] == kinds["5+ yrs in support"] == "experience_years"
