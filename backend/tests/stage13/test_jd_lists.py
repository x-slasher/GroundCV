"""Duty-heavy job posts (2026-12-21): tools mentioned in duties are not must-haves, and a list of
examples is one requirement. The post is synthetic."""

from __future__ import annotations

import pytest

from core.jd import ParsedRequirement, merge_requirements
from core.jd_lines import settle
from core.match import exact_match, kind_match, list_match
from core.skill_signs import sign_lines
from tests.stage2.helpers import bank, fact, req

POST = """Job Title: Lead Developer - ConnectorsJob Grade: 4Job Purpose:The lead developer owns the
connectors and reports to the head of tools.Duties and responsibilities:
Team Work and Growth
Run the Connectors team day by day.
Set the house rules for connector work.
Connector Development
Help others with various data formats (YAML, Avro, Parquet) and protocols (gRPC, MQTT, AMQP).
Watch the jobs using tools like Grafana Stack (Loki, Tempo, Mimir) or Datadog to find slow ones.
Evaluate new options, such as message queues (NATS, Pulsar), and workflow platforms (Airflow, Luigi).
Check names with network standards (DNS, BGP).
Deploy with Terraform.
Education and experience:
Solid command of Ruby/Elixir for connectors.
Understanding of network standards such as DNS, OSPF, and BGP.
Familiarity with storage types (SQL, NoSQL) and cloud platforms.
Experience leading a group of developers.
Exposure to code review and load testing.
Nice to have:
Experience with workflow platforms such as Airflow, Dagster, or Prefect.
Knowledge of Perl or Python.
"""  # noqa: E501

FOUND = [
    ("Run the Connectors team day by day", "must", "soft"),
    ("Set the house rules for connector work", "must", "skill"),
    *((t, "must", "skill") for t in ("YAML", "Avro", "Parquet", "gRPC", "MQTT", "AMQP")),
    *((t, "must", "skill") for t in ("Grafana Stack", "Loki", "Tempo", "Mimir", "Datadog")),
    *((t, "must", "skill") for t in ("NATS", "Pulsar", "Airflow", "Luigi", "Terraform")),
    ("Solid command of Ruby", "must", "skill"),
    ("Solid command of Elixir", "must", "skill"),
    ("DNS", "must", "skill"),
    ("BGP", "must", "skill"),
    ("Understanding of network standards such as BGP", "must", "skill"),
    ("SQL", "must", "skill"),
    ("Familiarity with storage types (NoSQL)", "must", "skill"),
    ("cloud platforms", "must", "skill"),
    ("Code review", "must", "skill"),
    ("Load testing", "must", "skill"),
    ("Dagster", "nice", "skill"),
    ("Prefect", "nice", "skill"),
    ("Knowledge of Perl", "nice", "skill"),
    ("Knowledge of Python", "nice", "skill"),
]


async def _settled(found=FOUND, post=POST):
    parsed = [ParsedRequirement(text=t, type=k, category=c) for t, k, c in found]
    return {r.text: r for r in settle(await merge_requirements(parsed), post)}


async def test_s13_t22_tools_in_duties_are_nice_to_have() -> None:
    """S13-T22: a must-have comes from the requirements section; a duty sentence that names no
    tool never is one. At most two of them are listed, as nice to have (DECISIONS 46)."""
    got = await _settled()
    assert got["Terraform"].type == "nice"
    duties = [r for r in got.values() if r.duty]
    assert 0 < len(duties) <= 2 and all(r.type == "nice" for r in duties)
    asked = "Experience leading a group of developers"
    assert got[asked].type == "must"  # the requirements line that led to nothing
    assert got["Code review"].type == got["Load testing"].type == "must"


async def test_s13_t22_without_a_requirements_section_nothing_changes() -> None:
    post = "Your role\nDeploy with Terraform.\nLead the team.\n\nNice to have\nKnowledge of Perl."
    got = await _settled([("Terraform", "must", "skill"), ("Lead the team", "must", "soft")], post)
    assert [(r.text, r.type) for r in got.values()][:2] == [
        ("Terraform", "must"),
        ("Lead the team", "must"),
    ]


async def test_s13_t22_only_a_duties_section_counts_for_less() -> None:
    """S13-T22: an unknown heading is not a duties section: nothing under it is dropped."""
    post = (
        "Requirements\nKnowledge of Python.\nKnowledge of Docker.\nExperience with Git\n"
        "Knowledge of Redis.\n\nThings we like to see\n- Web accessibility\n- Leading a team\n"
    )
    found = [("Python", "must", "skill"), ("Docker", "must", "skill"), ("Git", "must", "skill"),
             ("Redis", "must", "skill"), ("Web accessibility", "nice", "skill"),
             ("Leading a team", "must", "soft")]  # fmt: skip
    got = await _settled(found, post)
    assert {t: r.type for t, r in got.items()} == {t: k for t, k, _ in found}


async def test_s13_t23_a_list_of_examples_is_one_requirement() -> None:
    """S13-T23: "(A, B, C)" and "such as A, B"; a duty list already asked for is not repeated."""
    got = await _settled()
    lists = {t: (r.type, r.listed) for t, r in got.items() if r.listed}
    assert lists == {
        "data formats (YAML, Avro, Parquet)": ("nice", ["YAML", "Avro", "Parquet"]),
        "protocols (gRPC, MQTT, AMQP)": ("nice", ["gRPC", "MQTT", "AMQP"]),
        "tools like Grafana Stack (Loki, Tempo, Mimir) or Datadog": (
            "nice",
            ["Grafana Stack", "Loki", "Tempo", "Mimir", "Datadog"],
        ),
        "message queues (NATS, Pulsar)": ("nice", ["NATS", "Pulsar"]),
        "Understanding of network standards such as DNS, OSPF, and BGP": (
            "must",
            ["DNS", "OSPF", "BGP"],
        ),
        "Familiarity with storage types (SQL, NoSQL)": ("must", ["SQL", "NoSQL"]),
        "Experience with workflow platforms such as Airflow, Dagster, or Prefect": (
            "nice",
            ["Airflow", "Dagster", "Prefect"],
        ),
    }
    alone = {"BGP", "DNS", "NoSQL", "SQL", "Luigi", "Airflow", "NATS", "Datadog", "JSON"}
    assert not alone & set(got)
    assert "cloud platforms" in got


async def test_s13_t23_a_slash_between_two_tools_is_either_or() -> None:
    got = await _settled()
    assert "Solid command of Ruby or Elixir" in got
    assert got["Knowledge of Perl or Python"].type == "nice"
    assert not any(t.endswith((" Ruby", " Elixir")) and " or " not in t for t in got)


def _listed(*names):
    return req("R1", f"Tools such as {', '.join(names)}").model_copy(update={"listed": [*names]})


@pytest.mark.parametrize(
    ("names", "status", "note"),
    [
        (("SQL", "NoSQL"), "matched", ""),
        (
            ("DNS", "OSPF", "BGP"),
            "partial",
            "Your CV shows DNS, not OSPF or BGP.",
        ),
        (("NATS", "Pulsar"), None, ""),
    ],
)  # fmt: skip
def test_s13_t24_a_list_says_what_is_there_and_what_is_not(names, status, note) -> None:
    """S13-T24: half of the list is a match, less is partial and names the rest."""
    cv = bank(
        fact("F001", "skill", "SQL"),
        fact("F002", "skill", "MongoDB"),
        fact("F003", "skill", "DNS"),
    )
    found = list_match(_listed(*names), cv)
    assert (found and found.status) == status and (found.note if found else "") == note
    if status == "matched":
        assert found.fact_ids == ["F001", "F002"]


def test_s13_t24_either_or_with_known_tools_needs_no_model() -> None:
    cv = bank(fact("F001", "skill", "Python"))
    requirement = req("R1", "Knowledge of Perl or Python to extend the reports")
    assert (exact_match(requirement, cv) or kind_match(requirement, cv)).status == "matched"


def test_s13_t25_leadership_is_shown_by_what_was_led() -> None:
    """S13-T25: "led" and "mentored" lines reach the model, not the summary."""
    cv = bank(
        fact("F001", "summary", "Engineer who led many things."),
        fact("F002", "bullet", "Wrote release notes."),
        fact("F003", "bullet", "Led the backend work for a city website."),
        fact("F004", "bullet", "Mentored two junior developers."),
    )
    assert sign_lines("Experience leading a group of developers", cv) == ["F003", "F004"]


async def test_s13_t23_a_years_line_keeps_its_years_and_its_tools_apart() -> None:
    """S13-T23: "5+ years with X such as A, B" is the years item and one tools item, and the
    same list under nice to have is not asked for again."""
    post = (
        "Requirements\n5+ years of experience with workflow platforms such as Airflow, Dagster, "
        "and Prefect.\nStrong knowledge of Python.\nExperience with Docker.\n\nNice to have\n"
        "Experience with workflow platforms such as Airflow, Dagster, or Prefect.\n\nDuties\n"
        "Follow rules such as ISO 27001, HIPAA, and local rules for storage.\n"
    )
    years = "5+ years of experience with workflow platforms such as Airflow, Dagster, and Prefect"
    got = await _settled(
        [
            (years, "must", "experience_years"),
            ("Airflow", "must", "skill"),
            ("Prefect", "nice", "skill"),
            ("Python", "must", "skill"),
            ("Docker", "must", "skill"),
            ("ISO 27001", "must", "skill"),
            ("HIPAA", "must", "skill"),
        ],
        post,
    )
    assert {t: r.type for t, r in got.items()} == {
        years: "must",
        "workflow platforms such as Airflow, Dagster, and Prefect": "must",
        "Python": "must",
        "Docker": "must",
        "Follow rules such as ISO 27001, HIPAA": "nice",
    }


async def test_an_intro_line_is_not_a_must_have() -> None:
    """2026-12-21: "The lead owns the connectors" before the first section says what the job is.
    It is dropped when the post has a requirements section; a tool named there stays."""
    post = POST.replace("tools.Duties", "tools. Most of the work is in Rust.Duties")
    post = post.replace(
        "Team Work and Growth\n", "Watch the reports to the head of tools weekly.\n"
    )
    found = [
        ("lead developer owns", "must", "skill"),
        ("reports to the head of tools", "must", "skill"),  # also in a duty: never a must-have
        ("work is in Rust", "must", "skill"),
        ("Experience leading a group of developers", "must", "skill"),
    ]
    out = await _settled(found, post)
    kinds = {text: r.type for text, r in out.items()}
    assert "lead developer owns" not in kinds and kinds["reports to the head of tools"] == "nice"
    assert kinds["work is in Rust"] == "must"
    assert kinds["Experience leading a group of developers"] == "must"


def test_reading_and_judging_have_no_randomness() -> None:
    """The same CV and job post must give the same score: these steps run at temperature 0."""
    import inspect

    from core import extract, jd, llm, match

    assert llm.READING_TEMPERATURE == 0.0
    for module in (extract, jd, match):
        assert "READING_TEMPERATURE," in inspect.getsource(module)
