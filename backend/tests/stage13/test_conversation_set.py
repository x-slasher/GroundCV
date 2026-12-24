"""CONV-T01 to T07: the whole-conversation eval (docs/TASKS.md, task 1): its data and its checks.
The chats themselves need the real model: `python -m evals.conversations`."""

from __future__ import annotations

import json

import pytest

from core.schemas import Answer
from core.store.session import SessionState
from evals.conversations import (
    SPLITS,
    ChatResult,
    JobResult,
    Seen,
    Step,
    check,
    fill,
    load,
    recorded,
    render,
    summary,
    unsupported,
)
from evals.runners import EVAL_CVS, NONTECH_CVS

CV = "Built REST APIs in Python for 14 services."


def yes(requirement: str, **fields) -> Answer:
    return Answer(key=requirement.lower(), requirement_text=requirement, **fields)


def seen(**fields) -> Seen:
    base = {"replies": ["Fine."], "kinds": ["short"], "answers": [], "before": 5, "after": 5}
    return Seen(**{**base, "source": CV, **fields})


def test_conv_t01_the_set_covers_what_the_task_asks_for() -> None:
    """CONV-T01: about 30 chats, all situations named in the task, and a part kept aside whose
    jobs are used nowhere else."""
    sets = {s: load(s) for s in SPLITS}
    chats = [c for d in sets.values() for c in d.chats]
    assert len(chats) >= 30 and len({c.id for c in chats}) == len(chats)
    assert len(sets["held"].chats) >= 9
    assert not set(sets["dev"].jobs) & set(sets["held"].jobs)
    tags = {t for c in chats for t in c.tags}
    wanted = {"too-basic", "both", "place-only", "older-question", "yes-and-no", "typos"}
    assert wanted | {"question", "non-tech", "duty-heavy", "no-bullets", "one-of"} <= tags


@pytest.mark.parametrize("split", SPLITS)
def test_conv_t02_every_chat_can_run(split: str) -> None:
    """CONV-T02: known CVs and jobs, posts long enough to be read, and no step without a check."""
    data = load(split)
    assert {c.job for c in data.chats} == set(data.jobs)
    for job in data.jobs.values():
        assert job.cv in {*EVAL_CVS, *NONTECH_CVS, "cv_comments"}
        assert len(job.post.split()) >= 50 and "Example" in job.post
        assert job.reading and job.score[0] < job.score[1]
    for step in (s for c in data.chats for s in c.steps):
        assert bool(step.say) != step.finish
        rest = step.model_dump(exclude={"say", "finish"})
        assert any(rest.values()), step.say


def test_conv_t03_what_an_answer_says_about_a_skill() -> None:
    """CONV-T03: a yes to one name of a list is no yes to the other names."""
    either = yes("Snowflake, Redshift or Databricks", named=["Redshift"], about="Redshift")
    open_one = yes("Salesloft or Outreach", choices=["Salesloft", "Outreach"])
    answers = [either, open_one, yes("Kafka", status="no"), yes("Git")]
    got = {s: recorded(answers, s) for s in ("Redshift", "Snowflake", "Outreach", "Kafka", "Git")}
    assert got == {
        "Redshift": "yes", "Snowflake": "none", "Outreach": "none", "Kafka": "no", "Git": "yes",
    }  # fmt: skip
    assert recorded(answers, "Terraform") == "none"


def test_conv_t04_step_checks() -> None:
    """CONV-T04: each expectation fails when it should and passes when it should."""
    step = Step(say="x", records={"Kafka": "yes"}, where={"Kafka": "Harbor"}, score="up", asks=True)
    good = seen(replies=["Where?"], answers=[yes("Kafka", where="Harbor Studio")], after=6)
    assert check(step, good) == []
    assert len(check(step, seen())) == 4
    hint = Step(say="x", records={"Kafka": "not_yes"}, never_says=["job's list"], kind="career")
    assert check(hint, seen(answers=[yes("Kafka", status="no")], kinds=["career"])) == []
    bad = check(hint, seen(replies=["Not on this job’s list."], answers=[yes("Kafka")]))
    assert len(bad) == 3


def test_conv_t05_nothing_invented_and_nothing_lost() -> None:
    """CONV-T05: a skill or number nobody gave is found, in the lines and in the file, and so is
    an approved line that the file does not have."""
    assert unsupported("Python for 14 services", CV) == []
    assert unsupported("Ran Kafka for 20 teams", CV) == ["apache kafka", "20"]
    step = Step(finish=True, lines=["Python"], lines_not=["Kafka"])
    line = "Wrote Python tools."
    assert check(step, seen(lines=[line], approved=[line], document=f"{CV}\n{line}")) == []
    assert any(
        "approved but" in w for w in check(step, seen(lines=[line], approved=[line], document=CV))
    )
    assert "no finished file" in check(step, seen(lines=[line]))
    invented = check(step, seen(lines=["Python and Kafka"], document=CV))
    assert any("a line has" in w for w in invented) and any("invented" in w for w in invented)


def test_conv_t06_a_question_number_comes_from_the_screen() -> None:
    """CONV-T06: {q:X} is the number of the question about X; without one the name stays."""
    from core.schemas import GapQuestion

    questions = [
        GapQuestion(text="Have you used Kafka?", items=[1], kind="tool"),
        GapQuestion(text="Which of these: Sass or Git?", items=[2, 3], kind="list"),
    ]
    state = SessionState(questions=questions)
    assert fill("{q:Git} yes, {q:Kafka} no, {q:Go} no", state) == "2 yes, 1 no, Go no"


def test_conv_t07_chats_kept_aside_show_only_counts() -> None:
    """CONV-T07: neither the printed text nor the report names a chat that was kept aside."""
    chats = [
        ChatResult("open-one", "dev", [], ["step 1: no reply"], 1),
        ChatResult("secret-one", "held", [], ["step 1: secret reason"], 1),
    ]
    jobs = [JobResult("secret-job", "held", ["secret reading"], 5, 1)]
    for text in (render(jobs, chats), json.dumps(summary(jobs, chats))):
        assert "secret" not in text and "open-one" in text
    assert summary(jobs, chats)["held"]["chats_passed"] == 0
