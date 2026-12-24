"""S13-T41 to T43 (DECISIONS 46, owner 2026-12-23): the main work named in the duties is listed
as nice to have and asked about. All posts here are invented."""

from __future__ import annotations

from core.jd import ParsedRequirement, merge_requirements
from core.jd_lines import MAX_DUTIES, settle
from core.questions import build_questions
from core.schemas import ResultItem, ResultsView

POST = """Garden Planner, Example Green Yard

What you will do
- Draw planting plans for schools and small parks.
- Work with the city council.
- Keep the stock of seedlings in PostgreSQL.
- Lead weekend workshops about composting.
- Prune the old rose collection.

Requirements
- Botany
- Driving licence
- Customer service
"""
FOUND = ["Botany", "Driving licence", "Customer service"]


async def _settled(found=FOUND, post=POST):
    parsed = [ParsedRequirement(text=t, type="must", category="skill") for t in found]
    return settle(await merge_requirements(parsed), post)


async def test_s13_t41_the_first_real_duties_are_nice_to_have() -> None:
    """S13-T41: at most two, in the post's order and words. Not what every job asks ("Work with
    ..."), and not a line that names a tool, which is a requirement by its name."""
    got = await _settled()
    duties = [r for r in got if r.duty]
    assert [r.text for r in duties] == [
        "Draw planting plans for schools and small parks",
        "Lead weekend workshops about composting",
    ]
    assert len(duties) == MAX_DUTIES and {r.type for r in duties} == {"nice"}
    assert [r.text for r in got if not r.duty] == FOUND
    assert len({r.id for r in got}) == len(got) and all(r.key for r in got)


async def test_s13_t42_no_duty_twice_and_none_without_requirements() -> None:
    """S13-T42: a duty the list covers already is not repeated, and a post without a clear
    requirements section is read as before."""
    got = await _settled([*FOUND, "Composting workshops"])
    assert not any(r.duty and "composting" in r.text for r in got)
    only_duties = POST.split("Requirements")[0]
    assert not any(r.duty for r in await _settled(["Botany"], only_duties))


def test_s13_t43_a_duty_is_asked_as_something_done() -> None:
    """S13-T43: the question fits a sentence about work."""
    item = ResultItem(
        number=4, group="missing", requirement_id="R4", text="Draw planting plans for schools",
        type="nice", category="skill", status="missing", duty=True,
    )  # fmt: skip
    (question,) = build_questions(ResultsView(score=5, reason="", items=[item]))
    assert question.text == (
        "Part of the job is to draw planting plans for schools. Have you done that, and where?"
    )


async def test_s13_t45_one_ability_in_other_words_is_asked_once() -> None:
    """S13-T45: more abilities that posts name twice. Words that change the meaning keep them
    apart. (Embeddings were measured for this and not adopted, see PROGRESS.md.)"""
    twice = [
        "Code reviews", "Reviewing pull requests",
        "Mentoring", "Coaching junior developers",
        "Technical documentation", "Writing clear documentation",
    ]  # fmt: skip
    assert [r.text for r in await _settled(twice, "\n".join(twice))] == twice[::2]
    apart = ["Code reviews", "Design reviews", "Technical documentation", "API documentation"]
    assert [r.text for r in await _settled(apart, "\n".join(apart))] == apart


async def test_s13_t46_your_days_here_is_a_duties_section() -> None:
    """S13-T46: a tool named only under "Your days here" is nice to have, like in any duties."""
    post = POST.replace("What you will do", "Your days here")
    got = await _settled([*FOUND, "PostgreSQL"], post)
    assert {r.text: r.type for r in got}["PostgreSQL"] == "nice"
    assert sum(r.duty for r in got) == MAX_DUTIES


async def test_s13_t49_duties_are_judged_by_themselves() -> None:
    """S13-T49: listing duties leaves the request about every other requirement as it was."""
    from tests.stage2.helpers import req
    from tests.stage13.test_matching import _run

    asked = [req("R1", "Process improvement"), req("R2", "Supplier management")]
    duty = req("R3", "Plan daily routes with depot managers", "nice")
    duty = duty.model_copy(update={"duty": True})
    _, before = await _run(asked)
    _, after = await _run([*asked, duty])
    old, new = before.calls_for("match_judge"), after.calls_for("match_judge")
    assert len(old) == 1 and len(new) == 2
    assert new[0].messages == old[0].messages
    assert "Plan daily routes" in str(new[1].messages)
