"""S13-T01 to T10: job posts that describe skills instead of naming tools."""

from __future__ import annotations

from datetime import date
from typing import ClassVar

import pytest
import yaml

from core.config import Settings
from core.gaps import gap_items
from core.ingest.pipeline import ingest
from core.jd import ParsedRequirement, merge_requirements
from core.llm_fake import FakeLLM
from core.match import MatchConfig, match_requirements
from core.qualities import is_quality
from core.results import build_view, render
from core.schemas import Match
from core.score import compute_score
from core.skill_kinds import kinds
from core.synonyms import canonical, is_known, tokens
from core.years import evaluate_years, parse_years_requirement
from evals.runners import DESCRIBED_DIR, load_labels
from tests.stage2.helpers import bank, fact, req

TODAY = date(2026, 12, 20)
DESCRIBED = DESCRIBED_DIR


class LowReranker:
    """A ranking model that finds nothing similar: every score is below the limit."""

    name = "low"

    def score(self, query, texts):
        return [0.2] * len(texts)


def _cv():
    return bank(
        fact(
            "F001",
            "role",
            "Senior Software Engineer, Example Ltd, Jan 2018 to Present",
            title="Senior Software Engineer",
            company="Example Ltd",
            start="Jan 2018",
            end="Present",
        ),
        fact("F002", "bullet", "Mentored two junior developers and reviewed their code."),
        fact("F003", "bullet", "Moved heavy work to background queues."),
        fact("F004", "skill", "PostgreSQL"),
        fact("F005", "skill", "pytest"),
        fact("F006", "skill", "Git"),
        fact("F007", "project", "LANTERN: Safe Shared Archive Tools"),
    )


def _judge(status="matched", pick=0):
    """Answers every item with `status`, quoting the first line shown for it."""

    def reply(messages):
        body = messages[-1]["content"]
        block = body.split("<requirements>\n", 1)[1].split("\n</requirements>")[0]
        lines = body.split("<cv_text>\n", 1)[1]
        out = []
        for line in block.splitlines():
            rid = line.split(" ", 1)[0]
            shown = lines.split(f"Candidates for {rid}:\n", 1)[1].split(":", 1)[0]
            out.append({"requirement_id": rid, "status": status, "fact_ids": [shown], "note": "n"})
        return {"results": out}

    return reply


async def _run(reqs, *, described=True, reranker=None, fake=None, cv=None):
    fake = fake or FakeLLM().respond("match_judge", _judge("missing"))
    config = MatchConfig(reranker=reranker or LowReranker(), judge_described=described, today=TODAY)
    run = await match_requirements(reqs, cv or _cv(), fake, config, Settings())
    return run, fake


# -- S13-T01 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3–5+ years of hands-on experience in software engineering "
         "or a similar developer role", (3, None)),
        ("3-5 years of software development", (3, None)),
        ("3 — 5 yrs experience", (3, None)),
        ("3+ to 5+ years of experience", (3, None)),
        ("5+ years in software engineering or a related field", (5, None)),
        ("5+ years of software development or equivalent experience", (5, None)),
        ("4–6 years in a platform engineering or similar role", (4, "platform")),
        ("5+ years of Python or similar", (5, "python")),
        ("2+ years as a DevOps or SRE engineer", (2, "devops or sre engineer")),
        ("10+ years of experience", (10, None)),
    ],
)  # fmt: skip
def test_s13_t01_years_wording(text, expected) -> None:
    """S13-T01: ranges with any dash or plus sign; "related" and the like name no skill."""
    parsed = parse_years_requirement(text)
    assert parsed is not None and parsed[0] == expected[0]
    if expected[1] is None or "devops" not in expected[1]:
        assert parsed[1] == expected[1]
    else:
        assert parsed[1].startswith("devops or sre")


def test_s13_t01_years_decision() -> None:
    """S13-T01: the owner's wording matches eight years of dated work; a named subject still
    counts only that work."""
    wording = (
        "3–5+ years of hands-on experience in software engineering or a similar developer role"
    )
    got = evaluate_years(req("R1", wording, category="experience_years"), _cv(), TODAY)
    assert got.status == "matched" and got.fact_ids == ["F001"] and "asks for 3+" in got.note
    other = evaluate_years(
        req("R2", "5+ years of Kafka or similar", category="experience_years"), _cv(), TODAY
    )
    assert other.status == "missing"


# -- S13-T02 -------------------------------------------------------------------


async def test_s13_t02_general_word_after_or_is_not_matched_alone() -> None:
    """S13-T02: "technologies" must not match a project title that happens to contain it."""
    reqs = [
        req("R1", "Experience learning new programming languages or technologies"),
        req("R2", "React or similar tools"),
        req("R3", "Terraform or other technologies"),
    ]
    run, _ = await _run(reqs)
    assert [m.status for m in run.matches] == ["missing"] * 3


async def test_s13_t02_real_alternatives_still_match() -> None:
    """S13-T02: either named alternative is enough, as before."""
    cv = bank(
        fact("F001", "skill", "Go"),
        fact("F002", "bullet", "Ran Scrum planning for the team."),
        fact("F003", "bullet", "Looked after the billing service."),
    )
    reqs = [
        req("R1", "Python or Go"),
        req("R2", "Agile or Scrum"),
        req("R3", "Billing or payment systems"),
    ]
    run, fake = await _run(reqs, cv=cv)
    assert [m.fact_ids for m in run.matches] == [["F001"], ["F002"], ["F003"]]
    assert fake.calls_for("match_judge") == []


# -- S13-T03, T04 --------------------------------------------------------------


async def test_s13_t03_a_member_meets_its_kind() -> None:
    """S13-T03: decided in code, with the CV line as evidence."""
    reqs = [
        req("R1", "Basic knowledge of relational databases", "nice"),
        req("R2", "Familiarity with automated testing", "nice"),
        req("R3", "Experience with version control systems", "nice"),
        req("R4", "Understanding of basic database concepts"),
    ]
    run, fake = await _run(reqs)
    assert [(m.status, m.evidence) for m in run.matches] == [
        ("matched", "PostgreSQL"),
        ("matched", "pytest"),
        ("matched", "Git"),
        ("matched", "PostgreSQL"),
    ]
    assert fake.calls_for("match_judge") == []


async def test_s13_t03_more_than_the_kind_is_not_decided_in_code() -> None:
    """S13-T03: a deeper ask goes to the model; another kind or another tool does not match."""
    reqs = [
        req("R1", "Deep knowledge of relational database internals"),
        req("R2", "NoSQL databases"),
        req("R3", "MySQL"),
        req("R4", "Frontend frameworks"),
    ]
    run, _ = await _run(reqs)
    assert [m.status for m in run.matches] == ["missing"] * 4
    assert run.judged_ids == ["R1"]  # code knows every kind's members; no call for those


def test_s13_t04_kinds_file_is_consistent() -> None:
    """S13-T04: members use the dictionary's own names, so every written form is found."""
    for kind in kinds():
        assert kind.phrases and kind.members, kind.name
        assert kind.name not in kind.members
        for member in kind.members:
            assert not is_known(member) or canonical(member) == member, (kind.name, member)


# -- S13-T05 -------------------------------------------------------------------


async def test_s13_t05_described_items_reach_the_judge() -> None:
    """S13-T05: the ranking model alone no longer decides "missing" for a described item; a
    named tool the CV does not mention stays missing without a model call."""
    reqs = [
        req("R1", "Understanding of concurrency"),
        req("R2", "Kafka"),
        req("R3", "Experience with Terraform in production"),
        req("R4", "Team leadership", category="soft"),
        req("R5", "Good communication skills", category="soft"),
        req("R6", "Adobe Photoshop"),
    ]
    fake = FakeLLM().respond("match_judge", _judge("partial"))
    run, _ = await _run(reqs, fake=fake)
    assert run.judged_ids == ["R1", "R4"] and run.judge_calls == 1
    got = {m.requirement_id: m for m in run.matches}
    assert got["R1"].status == got["R4"].status == "partial" and got["R1"].evidence
    assert got["R2"].status == got["R3"].status == got["R5"].status == "missing"
    assert got["R6"].status == "missing"


async def test_s13_t05_related_work_is_not_a_partial_match() -> None:
    """S13-T05: the model must not give credit for work it calls only "related to" the item;
    an item it leaves out of its reply is missing."""
    notes = {
        "R1": "Your CV shows training teams, which is related to it, but not explicitly that.",
        "R2": "Your CV shows mentoring, not leading a team.",
    }

    def reply(messages):
        items = _judge("partial")(messages)["results"]
        return {"results": [i | {"note": notes[i["requirement_id"]]} for i in items if
                            i["requirement_id"] in notes]}  # fmt: skip

    reqs = [
        req("R1", "Writing technical documentation"),
        req("R2", "Leading a team of engineers", category="soft"),
        req("R3", "Understanding of concurrency"),
    ]
    run, _ = await _run(reqs, fake=FakeLLM().respond("match_judge", reply))
    assert [m.status for m in run.matches] == ["missing", "partial", "missing"]
    assert run.matches[0].fact_ids == [] and run.matches[0].note == ""


async def test_s13_t05_off_means_as_before() -> None:
    """S13-T05: with the setting off the ranking model decides; the app turns it on."""
    reqs = [req("R1", "Understanding of concurrency")]
    run, fake = await _run(reqs, described=False)
    assert run.matches[0].method == "rerank" and fake.calls_for("match_judge") == []
    assert MatchConfig().judge_described is False
    assert MatchConfig.from_settings(Settings(), None).judge_described is True


# -- S13-T06, T07 --------------------------------------------------------------

QUALITIES = (
    "problem-solving",
    "Strong analytical thinking",
    "Strong logical problem-solving abilities",
    "Good communication skills",
    "Excellent verbal and written communication",
    "Ability to articulate technical decisions",
    "Strong technical curiosity",
    "High attention to detail",
    "Detail-oriented",
    "Collaborative mindset",
    "Team player",
    "Self-motivated and proactive",
    "Commitment to writing clean, maintainable, and well-documented code",
    "Genuine passion for software engineering",
    "Ability to independently learn and adapt to unfamiliar programming languages",
    "Willingness to learn new things",
)
CONCRETE = (
    "Team leadership",
    "Leading a team of engineers",
    "Mentoring junior engineers",
    "Hiring engineers",
    "Stakeholder communication",
    "Public speaking",
    "Code review",
    "data structures",
    "Understanding of concurrency",
    "Solid knowledge of object-oriented programming concepts",
    "Strong debugging abilities",
    "Problem-solving with Python",
    "Ability to write technical documentation",
    "Performance tuning",
)


def test_s13_t06_qualities_are_told_apart_from_skills() -> None:
    """S13-T06: decided in code, whichever of skill or soft the model chose."""
    for category in ("skill", "soft"):
        assert [t for t in QUALITIES if not is_quality(req("R", t, category=category))] == []
        assert [t for t in CONCRETE if is_quality(req("R", t, category=category))] == []
    place = "Willingness to learn and work from our Example City office"
    assert not is_quality(req("R", place, category="location"))
    years = "5+ years of problem-solving in software"
    assert not is_quality(req("R", years, category="experience_years"))


def test_s13_t07_qualities_are_shown_but_not_scored_or_asked() -> None:
    """S13-T07 (owner, 2026-12-20): own group, no effect on the score, no question."""
    reqs = [
        req("R1", "Python"),
        req("R2", "Kafka"),
        req("R3", "Genuine passion for software", category="soft"),
        req("R4", "High attention to detail"),
        req("R5", "BSc in Computer Science", category="education"),
    ]
    statuses = ("matched", "missing", "missing", "matched", "missing")
    matches = [
        Match(requirement_id=r.id, status=s, method="test")
        for r, s in zip(reqs, statuses, strict=True)
    ]
    for count in (None, {"all": True}):
        score = compute_score(reqs, matches, count)
        assert not {"R3", "R4"} & set(score.counted_ids)
    score = compute_score(reqs, matches)
    assert score.score == 5.0
    assert compute_score(reqs, matches, count_ids=["R3", "R4"]).score == 5.0

    view = build_view(reqs, matches, score, _cv())
    assert [i.text for i in view.group("quality")] == [reqs[2].text, reqs[3].text]
    assert [i.number for i in view.items] == [1, 2, 3, 4, 5]
    assert view.closing.startswith("Answer any of 2 ") and "3" in view.other_question
    open_items, _ = gap_items(view, reqs)
    assert [i.requirement.id for i in open_items] == ["R2"]
    text = render(view)
    assert "Personal qualities" in text and "don't change your score" in text
    assert "(must-have)" not in text.split("Personal qualities", 1)[1]


def test_s13_t07_only_qualities_gives_no_score() -> None:
    """S13-T07: nothing to score is said plainly, not shown as 0."""
    reqs = [req("R1", "Team player", category="soft")]
    matches = [Match(requirement_id="R1", status="missing", method="test")]
    assert compute_score(reqs, matches).score is None


# -- S13-T08 -------------------------------------------------------------------


async def test_s13_t08_repeats_are_one_item() -> None:
    """S13-T08: same meaningful words, whatever the wording around them; must wins."""

    def parsed(text, type_="must", category="skill"):
        return ParsedRequirement(text=text, type=type_, category=category)

    merged = await merge_requirements(
        [
            parsed("problem-solving", "nice"),
            parsed("Strong logical problem-solving abilities", category="soft"),
            parsed("Understanding of memory management"),
            parsed("Solid memory management knowledge"),
            parsed("Basic knowledge of relational databases", "nice"),
            parsed("NoSQL databases"),
            parsed("Good communication skills", category="soft"),
            parsed("Stakeholder communication", category="soft"),
        ]
    )
    assert [r.text for r in merged] == [
        "problem-solving",
        "Understanding of memory management",
        "Basic knowledge of relational databases",
        "NoSQL databases",
        "Good communication skills",
        "Stakeholder communication",
    ]
    assert merged[0].type == "must" and merged[0].id == "R1"


# -- S13-T09 -------------------------------------------------------------------


class TestOwnersCase:
    """S13-T09: the kind of job post that failed, with synthetic lines."""

    ITEMS: ClassVar = [
        ("data structures", "must", "skill"),
        ("Understanding of concurrency", "must", "skill"),
        ("Understanding of basic database concepts", "must", "skill"),
        ("Strong debugging abilities", "must", "soft"),
        ("Good communication skills", "must", "soft"),
        ("Strong technical curiosity", "must", "soft"),
        ("High attention to detail", "must", "soft"),
        ("Genuine passion for software engineering", "must", "soft"),
        ("Experience working with version control systems", "nice", "skill"),
        ("Familiarity with automated testing", "nice", "skill"),
        ("Basic knowledge of relational databases", "nice", "skill"),
        ("3–5+ years of hands-on experience in software engineering "
         "or a similar developer role", "must", "experience_years"),
    ]  # fmt: skip

    async def test_s13_t09(self) -> None:
        reqs = [req(f"R{i}", *item) for i, item in enumerate(self.ITEMS, 1)]
        run, _ = await _run(reqs)
        status = {r.text: m.status for r, m in zip(reqs, run.matches, strict=True)}
        for text in (self.ITEMS[2][0], self.ITEMS[8][0], self.ITEMS[9][0], self.ITEMS[10][0]):
            assert status[text] == "matched", text
        assert status[self.ITEMS[11][0]] == "matched"
        view = build_view(reqs, run.matches, compute_score(reqs, run.matches), _cv())
        asked, _ = gap_items(view, reqs)
        assert [i.requirement.text for i in asked] == [
            "data structures",
            "Understanding of concurrency",
            "Strong debugging abilities",
        ]


# -- S13-T10 -------------------------------------------------------------------


def test_s13_t10_labels_are_consistent(cv_fixtures, tmp_path) -> None:
    """S13-T10: every phrase is in its job post and every quote is in its CV, word for word."""

    def flat(text: str) -> str:
        return " " + " ".join(tokens(text)) + " "

    labels = load_labels(DESCRIBED / "labels")
    assert len(labels) == 6 and sum(len(s.items) for s in labels) == 58
    for label in labels:
        jd = (DESCRIBED / "jds" / f"{label.jd}.txt").read_text(encoding="utf-8")
        result = ingest(cv_fixtures.path(label.cv), tmp_path / f"{label.jd}-{label.cv}")
        cv = flat(" ".join(r.text for r in result.region_map.non_empty()))
        assert {"matched", "missing"} <= {i.status for i in label.items}
        for item in label.items:
            assert item.phrase in jd, item.phrase
            for snippet in item.evidence:
                assert flat(snippet) in cv, (label.cv, snippet)
    for path in (DESCRIBED / "labels").glob("*.yaml"):
        assert "draft" in yaml.safe_load(path.read_text(encoding="utf-8"))
