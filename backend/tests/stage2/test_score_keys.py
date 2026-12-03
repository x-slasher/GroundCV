"""S2-T01, S2-T02, S2-T10, S2-T22: score formula, counting other items, years, keys."""

from __future__ import annotations

from datetime import date

from core.keys import skill_key
from core.schemas import Match
from core.score import compute_score
from core.years import evaluate_years
from tests.stage2.helpers import bank, fact, req


def _matches(statuses: dict[str, str]) -> list[Match]:
    return [Match(requirement_id=r, status=s) for r, s in statuses.items()]


def test_s2_t01_score_formula() -> None:
    """S2-T01: PLAN example 8.1; all matched 10.0; all missing 0.0; 10/16 -> 6.3 (half up);
    no requirements -> no score with a reason."""
    musts = [req(f"M{i}", f"must skill {i}") for i in range(6)]
    nices = [req(f"N{i}", f"nice skill {i}", "nice") for i in range(4)]
    reqs = musts + nices
    statuses = {f"M{i}": "matched" for i in range(5)} | {"M5": "partial"}
    statuses |= {"N0": "matched", "N1": "matched", "N2": "missing", "N3": "missing"}
    result = compute_score(reqs, _matches(statuses))
    assert (result.possible, result.earned, result.score) == (16, 13, 8.1)

    assert compute_score(reqs, _matches({r.id: "matched" for r in reqs})).score == 10.0
    assert compute_score(reqs, _matches({r.id: "missing" for r in reqs})).score == 0.0

    # 10 of 16: 4 musts matched (8) + 2 nices matched (2) -> 6.25 -> 6.3 half up.
    ten = {f"M{i}": "matched" for i in range(4)} | {"N0": "matched", "N1": "matched"}
    assert compute_score(reqs, _matches(ten)).score == 6.3

    empty = compute_score([], [])
    assert empty.score is None and empty.reason


def test_s2_t02_other_requirements_counted_per_item() -> None:
    """S2-T02: non-skill items excluded by default; counting all, or only the degree and not
    the years (R53), changes the score as expected."""
    reqs = [
        req("R1", "Python"),
        req("R2", "Kafka"),
        req("R3", "5+ years of backend development", category="experience_years"),
        req("R4", "BSc in Computer Science", category="education"),
    ]
    matches = _matches({"R1": "matched", "R2": "missing", "R3": "missing", "R4": "matched"})

    default = compute_score(reqs, matches)
    assert default.counted_ids == ["R1", "R2"] and default.score == 5.0  # 2/4

    everything = compute_score(reqs, matches, {"all": True})
    assert everything.counted_ids == ["R1", "R2", "R3", "R4"] and everything.score == 5.0  # 4/8

    degree_only = compute_score(reqs, matches, {"degree": True, "years": False})
    assert degree_only.counted_ids == ["R1", "R2", "R4"]
    assert degree_only.score == 6.7  # 4/6 = 6.67 -> 6.7

    by_item = compute_score(reqs, matches, count_ids={"R3"})
    assert by_item.counted_ids == ["R1", "R2", "R3"] and by_item.score == 3.3  # 2/6


def _years_bank(python_roles: list[tuple[str, str]], other_roles: list[tuple[str, str]]):
    facts = []
    n = 1
    for start, end in python_roles + other_roles:
        role_id = f"F{n:03d}"
        facts.append(
            fact(role_id, "role", f"Engineer, Co {n}", title="Engineer", start=start, end=end)
        )
        n += 1
        text = "Built services in Python." if (start, end) in python_roles else "Built UI in React."
        facts.append(fact(f"F{n:03d}", "bullet", text, role_id=role_id))
        n += 1
    return bank(*facts)


def test_s2_t10_years_requirements() -> None:
    """S2-T10 (R22), clock 2026-11-01: 3 years of Python -> partial with note; 2 years ->
    missing; overlapping roles counted once; "5+ years experience" uses total experience."""
    today = date(2026, 11, 1)
    python5 = req("R1", "5+ years of Python", category="experience_years")

    three = _years_bank([("Jan 2020", "Dec 2022")], [("Jan 2023", "Present")])
    m = evaluate_years(python5, three, today)
    assert m is not None and m.status == "partial" and m.method == "years"
    assert "3 years" in m.note and m.fact_ids == ["F001"]

    two = _years_bank([("Jan 2021", "Dec 2022")], [("Jan 2015", "Dec 2020")])
    assert evaluate_years(python5, two, today).status == "missing"

    # Two overlapping Python roles (2019-2021 and 2020-2022) cover 4 years, not 6.
    overlap = _years_bank([("Jan 2019", "Dec 2021"), ("Jan 2020", "Dec 2022")], [])
    m = evaluate_years(python5, overlap, today)
    assert m.status == "partial" and "4 years" in m.note

    # Total experience: Python 2019-2022 plus React Jan 2023 to Nov 2026 = 7 years 11 months.
    total = req("R2", "5+ years experience", category="experience_years")
    m = evaluate_years(
        total, _years_bank([("Jan 2019", "Dec 2022")], [("Jan 2023", "Present")]), today
    )
    assert m.status == "matched" and len(m.fact_ids) == 2

    assert evaluate_years(req("R3", "Python", category="experience_years"), three, today) is None


def test_s2_t22_requirement_keys() -> None:
    """S2-T22: Apache Kafka, Kafka, event streaming (Kafka) share a key; so do K8s and
    Kubernetes."""
    assert skill_key("Apache Kafka") == skill_key("Kafka") == skill_key("event streaming (Kafka)")
    assert skill_key("Kafka") == "kafka"
    assert skill_key("K8s") == skill_key("Kubernetes") == "kubernetes"
    assert skill_key("Experience with PostgreSQL") == skill_key("Postgres") == "postgresql"
