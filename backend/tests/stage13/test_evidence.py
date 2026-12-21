"""Evidence for broad areas (2026-12-21): the CV shows "concurrency" as "Celery", and the lines
that show it must reach the model. All lines are synthetic."""

from __future__ import annotations

import re

import pytest

from core.llm_fake import FakeLLM
from core.match import excerpt
from core.skill_signs import areas, areas_asked, sign_lines
from tests.stage2.helpers import bank, fact, req
from tests.stage13.test_matching import _judge, _run

DEGREE = "BSc in Computer Science, Example University"


def _cv(*extra):
    return bank(
        fact("F001", "summary", "Engineer who runs Ubuntu servers and Celery workers."),
        fact("F002", "contact", "Example City, Exampleland | +00 000 | person@example.com"),
        fact("F003", "bullet", "Tech stack: Python, Celery, Nginx, Redis, Docker"),
        fact("F004", "bullet", "Built order screens for the shop and used Celery for exports."),
        fact("F005", "bullet", "Planned the team's work and wrote release notes."),
        fact("F006", "skill", "Domain-Driven Design"),
        *extra,
    )


def _shown(fake: FakeLLM, rid: str) -> list[str]:
    text = fake.calls_for("match_judge")[0].messages[-1]["content"]
    part = text.split(f"Candidates for {rid}:")[1].split("Candidates for")[0]
    return re.findall(r"^(F\d+):", part, re.M)


async def test_s13_t12_lines_with_a_sign_are_shown_first() -> None:
    """S13-T12: work lines before lists; at most five lines; the summary is not a sign line."""
    reqs = [req("R1", "Understanding of concurrency"), req("R2", "algorithms")]
    fake = FakeLLM().respond("match_judge", _judge("partial"))
    algorithm = fact("F010", "bullet", "Wrote a seat planning algorithm.")
    run, _ = await _run(reqs, cv=_cv(algorithm), fake=fake)
    assert _shown(fake, "R1")[:2] == ["F004", "F003"] and len(_shown(fake, "R1")) <= 5
    assert _shown(fake, "R2")[0] == "F010"  # one word, but it names an area
    assert run.matches[0].fact_ids == ["F004"]


async def test_s13_t12_a_sign_never_decides() -> None:
    """S13-T12: the model says missing, so it is missing; no sign and one word: no call."""
    fake = FakeLLM().respond("match_judge", _judge("missing"))
    run, _ = await _run([req("R1", "Familiarity with Linux-based systems")], cv=_cv(
        fact("F010", "bullet", "Set up Nginx on two servers.")), fake=fake)  # fmt: skip
    assert run.judged_ids == ["R1"] and run.matches[0].status == "missing"
    plain = bank(fact("F001", "bullet", "Planned the team's work and wrote release notes."))
    # A bare tool name is still decided by the CV's wording, whatever the signs say.
    run, _ = await _run([req("R1", "Linux")], cv=_cv(), fake=FakeLLM())
    assert run.judge_calls == 0 and run.matches[0].status == "missing"
    run, _ = await _run([req("R1", "Linux"), req("R2", "algorithms")], cv=plain, fake=FakeLLM())
    assert run.judge_calls == 0


def test_s13_t12_areas_are_well_formed() -> None:
    assert all(a.asked.pattern and a.signs.pattern for a in areas())
    asked = {a.name for a in areas_asked("Memory management, concurrency")}
    assert asked == {"concurrency", "memory management"} and areas_asked("Kafka") == ()
    assert sign_lines("Python", _cv()) == []


def test_s13_t13_the_quote_shows_the_part_that_matters() -> None:
    """S13-T13: up to 12 words around the sign, not always the start of the line."""
    line = (
        "Built the screens behind the order pages for four user roles, with approval steps and "
        "audit logs, and Celery for nightly exports. Wrote the release notes."
    )
    quote = excerpt(line, around=line.index("Celery"))
    assert "Celery" in quote and quote.startswith("...") and len(quote.split()) <= 12
    assert excerpt(line) == "Built the screens behind the order pages for four user roles, with..."
    assert excerpt("Short line with Celery", around=16) == "Short line with Celery"


async def test_s13_t13_the_summary_is_quoted_only_when_nothing_else_is_cited() -> None:
    def cite(*ids):
        return {"results": [{"requirement_id": "R1", "status": "partial", "fact_ids": list(ids),
                             "note": "Your CV shows part of it."}]}  # fmt: skip

    reqs = [req("R1", "Understanding of concurrency")]
    run, _ = await _run(reqs, cv=_cv(), fake=FakeLLM().respond("match_judge", cite("F001", "F004")))
    assert (
        run.matches[0].evidence == "Built order screens for the shop and used Celery for exports."
    )


@pytest.mark.parametrize("text", ["data structures", "algorithms", "Data structures & algorithms"])
async def test_s13_t14_a_computing_degree_is_half_of_algorithms(text: str) -> None:
    """S13-T14: partial, with the degree quoted; still asked about."""
    fake = FakeLLM().respond("match_judge", _judge("missing"))
    run, _ = await _run([req("R1", text)], cv=_cv(fact("F010", "education", DEGREE)), fake=fake)
    match = run.matches[0]
    assert (match.status, match.fact_ids) == ("partial", ["F010"])
    assert "degree" in match.note


async def test_s13_t14_other_degrees_and_other_items_do_not_count() -> None:
    reqs = [req("R1", "algorithms"), req("R2", "Understanding of memory management")]
    for degree in ("BA in History, Example University", DEGREE):
        fake = FakeLLM().respond("match_judge", _judge("missing"))
        cv = _cv(fact("F010", "education", degree))
        run, _ = await _run(reqs, cv=cv, fake=fake)
        assert run.matches[1].status == "missing"
        assert (run.matches[0].status == "partial") is (degree == DEGREE)


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("Willingness and ability to work full-time from our office in Example City", "matched"),
        ("Based in Exampleland", "matched"),
        ("Work from our office in Otherville", "missing"),
        ("Based in Otherville, Exampleland", "missing"),
        ("Example City", "matched"),
        ("Right to work in Exampleland", "missing"),
        ("Must hold a valid work permit for Exampleland", "missing"),
        ("On-site role", "missing"),
    ],
)
async def test_s13_t15_location_is_read_from_the_contact_line(text: str, status: str) -> None:
    """S13-T15: only the place is quoted, never the phone or email; a right to work is not
    shown by an address."""
    run, _ = await _run([req("R1", text, category="location")], cv=_cv())
    match = run.matches[0]
    assert match.status == status
    if status == "matched":
        assert match.evidence == "Example City, Exampleland" and "@" not in match.evidence


@pytest.mark.parametrize(
    ("text", "lines", "status"),
    [
        ("Strong debugging abilities", ["Fixed the issues an audit found."], "partial"),
        ("Strong debugging abilities", ["Debugged slow exports in production."], "matched"),
        (
            "Basic networking concepts",
            ["Put Envoy in front of the services.", "Set up Nginx on two servers."],
            "matched",
        ),
        ("Improving application performance", ["Cut response time by half."], "matched"),
    ],
)
async def test_s13_t16_one_indirect_line_is_partial(text, lines, status) -> None:
    """S13-T16: the shown lines favour a yes, so code limits it: an area is matched when a cited
    line names it or two work lines show it. A result ("cut response time") is the thing asked."""
    cv = bank(*(fact(f"F{i:03}", "bullet", line) for i, line in enumerate(lines, 1)))

    def reply(messages):
        ids = re.findall(r"^(F\d+):", messages[-1]["content"], re.M)
        return {"results": [{"requirement_id": "R1", "status": "matched", "fact_ids": ids,
                             "note": ""}]}  # fmt: skip

    run, _ = await _run([req("R1", text)], cv=cv, fake=FakeLLM().respond("match_judge", reply))
    assert run.matches[0].status == status
    assert bool(run.matches[0].note) is (status == "partial")


@pytest.mark.parametrize("text", ["Object-oriented programming", "OOP"])
async def test_s13_t12_a_concept_in_the_dictionary_still_gets_its_signs(text: str) -> None:
    fake = FakeLLM().respond("match_judge", _judge("partial"))
    run, _ = await _run([req("R1", text)], cv=_cv(), fake=fake)
    assert _shown(fake, "R1")[0] == "F006" and run.matches[0].status == "partial"


def test_s13_t13_quotes_start_at_a_sentence_or_a_clause() -> None:
    """S13-T13: never in the middle of a phrase."""
    line = (
        "Built the screens behind the order pages for four user roles, with a history of price "
        "and stock changes, and Celery for nightly exports. Fixed the gaps found by an "
        "audit. Wrote the release notes for the team."
    )
    assert excerpt(line, around=line.index("Celery")) == "...and Celery for nightly exports."
    assert excerpt(line, around=line.index("Fixed")) == "Fixed the gaps found by an audit."


async def test_s13_t16_a_second_shown_line_supports_the_match() -> None:
    """S13-T16: the model cites one line, the CV has two: that is enough."""
    cv = bank(
        fact("F001", "bullet", "Put Envoy in front of the services."),
        fact("F002", "bullet", "Set up Nginx on two servers."),
    )
    fake = FakeLLM().respond("match_judge", _judge("matched"))
    run, _ = await _run([req("R1", "Basic networking concepts")], cv=cv, fake=fake)
    assert run.matches[0].status == "matched" and len(run.matches[0].fact_ids) == 1


@pytest.mark.parametrize(
    ("line", "status"),
    [
        ("Built a garden shop as one of eight people.", "partial"),
        ("Led the upgrade of an old website.", "partial"),
        ("Mentored two junior developers.", "partial"),
        ("Led a team of five developers.", "matched"),
        ("Managed a support team across two sites.", "matched"),
    ],
)
async def test_s13_t25_being_on_a_team_is_not_leading_it(line: str, status: str) -> None:
    """S13-T25: whatever the model says, only leading people is a full match; the line about
    leading is the one quoted."""
    other = fact("F009", "bullet", "Led the design of a small website.")
    cv = bank(fact("F001", "bullet", line), other)

    def reply(messages):
        return {"results": [{"requirement_id": "R1", "status": "matched",
                             "fact_ids": ["F001", "F009"], "note": ""}]}  # fmt: skip

    run, _ = await _run(
        [req("R1", "Experience leading a group of developers")],
        cv=cv, fake=FakeLLM().respond("match_judge", reply),
    )  # fmt: skip
    match = run.matches[0]
    assert match.status == status
    assert "eight people" not in match.evidence


async def test_s13_t13_the_quote_is_around_the_skill_that_was_found() -> None:
    """S13-T13: "TDD" at the end of a long line is what gets quoted."""
    line = (
        "Built a garden shop for a client abroad with colleagues in two countries "
        "and many time zones. Every change was written with TDD and then demonstrated."
    )
    cv = bank(fact("F001", "bullet", line))
    run, _ = await _run([req("R1", "Knowledge of test-driven development")], cv=cv)
    assert run.matches[0].status == "matched"
    assert run.matches[0].evidence == "Every change was written with TDD and then demonstrated."


async def test_s13_t26_one_tool_does_not_cover_a_larger_ask() -> None:
    """S13-T26: "Agile" alone is not "leading a team the Agile way"; the model looks at
    the lines about leading. The tool with nothing more asked still matches by itself."""
    cv = bank(
        fact("F001", "bullet", "Planned releases the Agile way."),
        fact("F002", "bullet", "Mentored two junior developers."),
        fact("F003", "skill", "PostgreSQL"),
        fact("F004", "skill", "Linux"),
    )
    reqs = [
        req("R1", "Experience leading developers the Agile way"),
        req("R2", "Performance tuning in PostgreSQL"),
        req("R3", "Experience with Agile"),
        req("R4", "Linux administration"),
        req("R5", "Experience leading a team the Agile way"),
    ]
    fake = FakeLLM().respond("match_judge", _judge("partial"))
    run, _ = await _run(reqs[:4], cv=cv, fake=fake)
    got = {m.requirement_id: m for m in run.matches}
    assert got["R1"].status == "partial" and got["R1"].evidence.startswith("Mentored")
    assert (got["R2"].status, got["R2"].evidence) == ("partial", "PostgreSQL")
    assert "not the rest" in got["R2"].note
    assert got["R3"].status == got["R4"].status == "matched"
    only_agile = bank(fact("F001", "bullet", "Planned releases the Agile way."))
    run, _ = await _run(reqs[4:], cv=only_agile, fake=FakeLLM())
    assert run.matches[0].status == "missing"  # nothing about leading people


async def test_s13_t25_the_quote_is_a_line_about_leading() -> None:
    """S13-T25: the model cites a line about sprints; the mentoring line is quoted instead."""
    cv = bank(
        fact("F001", "bullet", "Planned releases the Agile way."),
        fact("F002", "bullet", "Mentored two junior developers."),
    )

    def reply(messages):
        return {"results": [{"requirement_id": "R1", "status": "matched",
                             "fact_ids": ["F001"], "note": ""}]}  # fmt: skip

    reqs = [req("R1", "Experience leading developers the Agile way")]
    run, _ = await _run(reqs, cv=cv, fake=FakeLLM().respond("match_judge", reply))
    match = run.matches[0]
    assert (match.status, match.evidence) == ("partial", "Mentored two junior developers.")
    assert match.fact_ids == ["F002", "F001"]
