"""Job posts pasted from a job site (owner's real-post check, 2026-12-22): the bullets are gone,
headings are long, either-or lists use spaced slashes. S13-T31 to T36 (T36: the summary rewrite
from the same check). The post and CV lines are synthetic."""

from __future__ import annotations

from core.gaps import plain_name
from core.jd import ParsedRequirement, merge_requirements
from core.jd_lines import settle
from core.qualities import is_quality
from core.questions import _open_question
from core.skill_kinds import kind_fact
from tests.stage2.helpers import bank, fact, req

# Pasted without bullets: each item is a short line of its own, a space in front.
POST = """About the job
Tidewater Meters builds billing tools for small water utilities in three regions.

Join the crew!

Skills We Hope Every New Applicant Brings Along

 Kotlin.
 Ruby
 Elixir or comparable functional languages
 GraphQL

Bonus Points For These

 Cassandra
 Svelte
 Kafka / NATS / Pulsar
 GCP/Hetzner

Your Week Here

 Ship tidy code for the meter readers
 Pair with the support desk on Fridays

Minimum Qualifications

 4+ years building billing software
 Experience with Kotlin and Ruby
 Experience with Postgres, event sourcing and message design
 Experience writing integration tests for the payment flows
 A clear grasp of tariffs, meter reads and billing cycles
 Willing to travel to customer sites

Things We Also Value

 Experience connecting billing engines to 3rd party payment providers and banks
 Experience with 2+ years of on-call duty for billing systems
"""

FOUND = [
    ("Kotlin", "must", "skill"),
    ("Ruby", "must", "skill"),
    ("Elixir or comparable functional languages", "must", "skill"),
    ("GraphQL", "must", "skill"),
    *((t, "nice", "skill") for t in ("Cassandra", "Svelte", "Kafka", "NATS", "Pulsar")),
    *((t, "nice", "skill") for t in ("GCP", "Hetzner")),
    ("4+ years building billing software", "must", "experience_years"),
    ("Willing to travel to customer sites", "must", "location"),
]


async def _settled(found=FOUND, post=POST):
    parsed = [ParsedRequirement(text=t, type=k, category=c) for t, k, c in found]
    return {r.text: r for r in settle(await merge_requirements(parsed), post)}


async def test_s13_t31_short_lines_of_a_pasted_list_are_items() -> None:
    """S13-T31: "Ruby" under "Kotlin." is a list item, not a heading, so the section it is in
    decides must or nice. A longer line alone between blank lines is still a heading."""
    got = await _settled()
    must = ("Kotlin", "Ruby", "GraphQL", "Elixir or comparable functional languages")
    assert {t: got[t].type for t in must} == dict.fromkeys(must, "must")
    assert {got[t].type for t in ("Cassandra", "Svelte")} == {"nice"}


async def test_s13_t31_a_heading_touching_a_line_must_name_its_section() -> None:
    """S13-T31: "Nice to have" right above its items is a heading; "Svelte" is not."""
    post = "Requirements\nKotlin\nRuby\nNice to have\nSvelte\nCassandra\n"
    found = [("Kotlin", "must", "skill"), ("Ruby", "must", "skill"),
             ("Svelte", "must", "skill"), ("Cassandra", "must", "skill")]  # fmt: skip
    got = await _settled(found, post)
    assert {t: r.type for t, r in got.items()} == {
        "Kotlin": "must", "Ruby": "must", "Svelte": "must", "Cassandra": "must"
    }  # fmt: skip
    # fewer than three asking lines: the sections do not rank anything, as before
    post = "Requirements\nKotlin\nRuby\nGo\nNice to have\nSvelte\nCassandra\n"
    got = await _settled([*found, ("Go", "must", "skill")], post)
    assert got["Kotlin"].type == "must"
    assert got["Svelte"].type == got["Cassandra"].type == "nice"


async def test_s13_t32_a_spaced_slash_list_is_either_or() -> None:
    """S13-T32: "Kafka / NATS / Pulsar" is one requirement, any of them is enough."""
    got = await _settled()
    assert got["Kafka, NATS or Pulsar"].type == "nice"
    assert got["GCP or Hetzner"].type == "nice"
    assert not {"Kafka", "NATS", "Pulsar", "GCP", "Hetzner"} & set(got)


async def test_s13_t33_a_skipped_line_with_a_number_that_is_no_years() -> None:
    """S13-T33: "3rd party" is no years line: the skipped line is added, nice to have under
    "Things We Also Value". A line that asks for years is still left to the years check."""
    got = await _settled()
    line = "Experience connecting billing engines to 3rd party payment providers and banks"
    assert got[line].type == "nice"
    assert not any("on-call" in t for t in got)


def test_s13_t34_plain_flexibility_communication_and_teamwork_are_qualities() -> None:
    """S13-T34: not scored, as "adaptable" was; with something concrete they are skills."""
    plain = ("Flexible", "flexible in a dynamic, fast-paced team",
             "communication (verbal and written)",
             "Collaborative team environment")  # fmt: skip
    concrete = ("Flexible working hours", "Stakeholder communication",
                "Collaboration with field engineers", "Communication with tenants")  # fmt: skip
    for category in ("skill", "soft"):
        assert [t for t in plain if not is_quality(req("R", t, category=category))] == []
        assert [t for t in concrete if is_quality(req("R", t, category=category))] == []


def test_s13_t35_generative_and_agentic_ai_are_kinds() -> None:
    """S13-T35: building with an LLM shows generative AI; an MCP server or agent framework
    shows agentic AI. RAG and "<framework> or other AI frameworks" need the CV to name them."""
    cv = bank(
        fact("f1", "bullet", "Wrote a ticket triage helper on a local LLM for the support desk."),
        fact("f2", "bullet", "Added a Model Context Protocol server so assistants file tickets."),
        fact("f3", "bullet", "Indexed manuals for search with a reranker over embeddings."),
    )
    assert kind_fact("GenAI", cv).id == "f1"
    assert kind_fact("Generative AI", cv).id == "f1"
    assert kind_fact("Agentic AI", cv).id == "f2"
    assert kind_fact("RAG", cv) is None
    assert kind_fact("LlamaIndex or other AI frameworks", cv) is None
    only_search = bank(fact("f3", "bullet", "Indexed manuals with embeddings."))
    assert kind_fact("GenAI", only_search) is None


async def test_s13_t35_an_ai_framework_ask_is_decided_in_code() -> None:
    """S13-T35: "LlamaIndex or other AI frameworks" is met by a framework the CV names, never
    by a line about an LLM app; no model call either way."""
    from tests.stage13.test_matching import _run

    asked = [req("R1", "LlamaIndex or other AI frameworks"), req("R2", "GenAI")]
    llm_app = bank(
        fact("F001", "summary", "Engineer who built an AI helper for tickets on a local LLM."),
        fact("F002", "skill", "Python, FastAPI, Ollama"),
    )
    run, fake = await _run(asked, cv=llm_app)
    assert [m.status for m in run.matches] == ["missing", "matched"]
    assert run.judged_ids == []
    with_framework = bank(*llm_app.facts, fact("F003", "skill", "Haystack, LlamaIndex"))
    run, fake2 = await _run(asked, cv=with_framework)
    assert [m.status for m in run.matches] == ["matched", "matched"]
    assert fake.calls_for("match_judge") == fake2.calls_for("match_judge") == []


async def test_s13_t36_a_much_shorter_summary_is_asked_again_then_kept() -> None:
    """S13-T36: a rewrite under 70% of the summary's words is asked for again with the reason;
    still too short, the summary is left as it is (no facts lost)."""
    from core.llm_fake import FakeLLM
    from core.rewrite import rewrite_summary
    from core.schemas import Fact

    long = (
        "Billing engineer with 9 years on meter data, who cut invoice errors by 30% at "
        "Tidewater, moved 1M accounts to a new ledger and mentors two juniors on Kotlin."
    )
    cv = bank(
        Fact(id="S1", kind="summary", text=long, address="body/p[2]"),
        fact("F002", "skill", "Kotlin, Ruby, Postgres"),
    )
    short = {"text": "Billing engineer who knows Kotlin.", "fact_ids": ["F002"]}
    good = {"text": long.replace("Billing engineer", "Kotlin billing engineer"), "fact_ids": []}
    llm = FakeLLM().queue("rewrite_summary", short).queue("rewrite_summary", good)
    got = await rewrite_summary(cv, [req("R1", "Kotlin")], llm)
    assert got is not None and got[1].startswith("Kotlin billing engineer")
    again = llm.calls_for("rewrite_summary")[1].messages[1]["content"]
    assert "too short" in again and "years, numbers" in again
    llm = FakeLLM().queue("rewrite_summary", short).queue("rewrite_summary", short)
    assert await rewrite_summary(cv, [req("R1", "Kotlin")], llm) is None
    assert len(llm.calls_for("rewrite_summary")) == 2


async def _asks_left(*asked: tuple[str, str, str]) -> list:
    found = [ParsedRequirement(text=t, type=k, category=c) for t, k, c in asked]
    return settle(await merge_requirements(found), "\n".join(t for t, _, _ in asked))


async def test_s13_t37_one_ability_in_other_words_counts_once() -> None:
    """S13-T37: a post that asks for debugging in three wordings has one gap, not three, and a
    must-have stays one. A named tool or another subject next to it stays its own item."""
    kept = await _asks_left(
        ("Ability to troubleshoot complex applications", "nice", "soft"),
        ("Debugging", "must", "skill"),
        ("Fixing bugs", "nice", "skill"),
        ("Debugging Kotlin services", "nice", "skill"),
        ("Refactoring", "nice", "skill"),
        ("Experience refactoring large codebases", "nice", "skill"),
        ("Search engine optimization", "nice", "skill"),
        ("Performance optimization", "nice", "skill"),
    )
    assert [(r.text, r.type) for r in kept] == [
        ("Debugging", "must"),
        ("Debugging Kotlin services", "nice"),
        ("Refactoring", "nice"),
        ("Search engine optimization", "nice"),
        ("Performance optimization", "nice"),
    ]
    assert [r.id for r in kept] == ["R1", "R2", "R3", "R4", "R5"]


async def test_s13_t38_remote_from_anywhere_is_no_requirement() -> None:
    """S13-T38: a place that rules nobody out is not listed as missing; a real limit is."""
    for text in (
        "Worldwide, fully remote",
        "Remote",
        "Work from anywhere",
        "Worldwide (fullyremote)",
    ):
        assert await _asks_left((text, "must", "location")) == [], text
    for text in (
        "Remote within Europe",
        "Remote (UTC+2)",
        "London, hybrid",
        "Global office in Oslo",
    ):
        assert len(await _asks_left((text, "must", "location"))) == 1, text


def test_s13_t39_interest_and_bare_documentation_skills_are_qualities() -> None:
    """S13-T39: an interest can't be shown by a CV line; documents that were written can."""
    for text in ("Interest in robotics", "Strong documentation skills"):
        assert is_quality(req("R1", text)), text
    for text in ("Writing API documentation", "Interest in Kotlin", "Documentation in Confluence"):
        assert not is_quality(req("R1", text)), text


def test_s13_t40_questions_read_as_sentences() -> None:
    """S13-T40: the question fits how the post says it."""
    asks = {
        "Proven ability to calm upset customers": (
            "Have you had to calm upset customers in a job or a project?"
        ),
        "Track record of launching ferry routes": (
            "Do you have experience launching ferry routes?"
        ),
        "Bug fixing": "Have you done any work with bug fixing?",
    }
    for text, question in asks.items():
        assert _open_question(text, plain_name(text)) == question
