"""Answer-parsing fixes from the Stage 11 error analysis (code decides, rule 9).

The baseline on old + new test cases (2026-12-06) showed two model errors code can settle from
the user's own words: short "no" answers in a list were dropped ("6 no, 7 no", "GraphQL no"),
and use on the user's own machine was read as familiar, or even as no ("minikube at home").
The wording here differs from the eval cases on purpose.
"""

from __future__ import annotations

from core.gaps import GapItem, bare_negative, level_for, parse_answers, status_for
from core.llm_fake import FakeLLM
from tests.stage2.helpers import req
from tests.stage3.helpers import answer, parse_reply


def _items() -> list[GapItem]:
    return [
        GapItem(3, req("R1", "Docker"), "missing"),
        GapItem(4, req("R2", "Apache Airflow"), "missing"),
        GapItem(5, req("R3", "Kubernetes in production"), "missing"),
    ]


async def _parse(message: str, *answers, unmapped=()) -> dict:
    fake = FakeLLM().queue("parse_answers", parse_reply(*answers, unmapped=unmapped))
    batch = await parse_answers(message, _items(), fake)
    return {a.item_number: (a.status, a.level or "") for a in batch.answers} | {
        "unmapped": batch.unmapped
    }


async def test_dropped_bare_no_answers_are_added_from_the_users_words() -> None:
    """Numbered and named plain "no" answers the model left out are recorded as no."""
    got = await _parse(
        "3 yes at Example Bank, 4 nope. Kubernetes no",
        answer(3, where="Example Bank", text="3 yes at Example Bank"),
    )
    assert got[4] == ("no", "")
    assert got[5] == ("no", "")
    got = await _parse("no experience with Airflow", unmapped=["no experience with Airflow"])
    assert got[4] == ("no", "")
    assert got["unmapped"] == []  # no clarification question for an answer now recorded


async def test_longer_or_mixed_clauses_are_left_to_the_model() -> None:
    """Only a clause with nothing but the item and negation counts; the model's own reading of
    anything longer stands, and no item is ever filled in unmentioned."""
    got = await _parse("not docker in prod but I set it up for tests")
    assert 3 not in got
    got = await _parse("no to both docker and airflow")  # names two items: model's call
    assert 3 not in got and 4 not in got
    got = await _parse("4 no")
    assert set(got) == {4, "unmapped"}


def test_bare_negative_needs_one_item_and_a_negation() -> None:
    items = _items()
    assert bare_negative(items[0], "docker: never", items) == "docker: never"
    assert bare_negative(items[0], "docker on my laptop", items) == ""
    assert bare_negative(items[1], "3 no", items) == ""


def test_local_use_is_used_unless_learning_words() -> None:
    message = "docker only on my own laptop. airflow I'm learning at home"
    assert level_for("familiar", "docker only on my own laptop", message) == "used"
    assert level_for("familiar", "airflow I'm learning at home", message) == "familiar"
    assert level_for("production", "docker only on my own laptop", message) == "production"


def test_use_verbs_fill_an_empty_level() -> None:
    message = "Airflow yes, I configured the DAGs for our nightly loads"
    part = "Airflow yes, I configured the DAGs for our nightly loads"
    assert level_for("", part, message) == "used"
    assert level_for("", "docker yes", "docker yes") is None


def test_no_with_a_level_and_no_negation_is_yes() -> None:
    message = "docker: just a home lab"
    assert status_for("no", "used", message, message) == "yes"
    assert status_for("no", "used", "docker not really", "docker not really") == "no"
    assert status_for("no", None, message, message) == "no"


async def test_minikube_at_home_style_answer_is_yes_used() -> None:
    got = await _parse(
        "kubernetes: only kind on my machine",
        answer(5, "no", level="familiar", text="kubernetes: only kind on my machine"),
    )
    assert got[5] == ("yes", "used")


def test_use_verb_at_work_is_used_even_when_the_model_says_familiar() -> None:
    """Fresh held-out cases (2026-12-07): "I set up our e2e tests at <Company> Learning" came
    back familiar. A use verb with no learning or light-use words is used, and a company name
    after "at", "for" or "from" is not a learning word."""
    message = "Airflow yes, I built our ingestion jobs at Maple Courses"
    assert level_for("familiar", message, message) == "used"
    for light in ("Airflow, I used it once", "Airflow yes, built a toy DAG"):
        assert level_for("familiar", light, light) == "familiar", light
    learning = "Airflow, I wrote a DAG while learning it"
    assert level_for("familiar", learning, learning) == "familiar"
    assert level_for("production", message, message) == "production"
