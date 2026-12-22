"""CHAT-T43 to T48 (2026-12-23): a reply that points back at the question ("they are too basic
to list", "I know both") is about that question. It was called missing from the job post. All
text here is invented.
"""

from __future__ import annotations

import pytest

from conversation.router import route
from core.build import said_yes_to
from core.questions import claims_all, fill_missing, points_back, says_left_out
from core.results import build_view
from core.schemas import Answer, EditOp, Fact, FactBank, GapQuestion, Match, Requirement
from core.score import compute_score
from core.tools import call_tool
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import make_engine, replies, say, state_of

TWO = GapQuestion(text="?", items=[1, 2], kind="list", names=["Sass", "Bootstrap"])
AGAIN = TWO.model_copy(update={"kind": "confirm"})
LEFT_OUT = "those are such basic things that i did not write them in my resume"


async def _two_open(tmp_path, cv_fixtures):
    """After the results of an invented job whose only gaps are two nice to haves."""
    engine = make_engine(tmp_path)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    await say(engine, jd, [str(cv_fixtures.path("cv_reference"))])
    state = state_of(engine)
    asks = [("Python", "must", "matched"), ("Sass", "nice", "missing")]
    asks.append(("Terraform", "nice", "missing"))
    state.requirements = [
        Requirement(id=f"R{n}", text=t, type=k, category="skill", key=f"key{n}", listed=[])
        for n, (t, k, _) in enumerate(asks, 1)
    ]
    state.original_matches = [
        Match(requirement_id=f"R{n}", status=s, evidence="A line." if s == "matched" else "")
        for n, (_, _, s) in enumerate(asks, 1)
    ]
    state.matches = state.original_matches
    state.score = compute_score(state.requirements, state.matches)
    bank = engine.ctx.profile.load_fact_bank()
    state.view = build_view(state.requirements, state.matches, state.score, bank)
    state.numbers = {i.requirement_id: i.number for i in state.view.items}
    numbers = [i.number for i in state.view.group("missing")]
    state.questions = [TWO.model_copy(update={"items": numbers, "names": ["Sass", "Terraform"]})]
    state.asked, state.asked_items, state.asked_before = "experience", numbers, numbers
    state.count_other = {}
    engine.ctx.sessions.save(state)
    engine.ctx.llm.calls.clear()
    return engine


@pytest.mark.parametrize("prefix", ["", "1. "])
async def test_chat_t43_too_common_to_list_is_asked_again(cv_fixtures, tmp_path, prefix) -> None:
    """CHAT-T43: why a skill isn't in the CV is no clear yes (hard rule 1), so nothing is stored;
    the reply asks about those skills by name and needs no model."""
    engine = await _two_open(tmp_path, cv_fixtures)
    (text,) = replies(await say(engine, prefix + LEFT_OUT))
    assert "Have you used Sass and Terraform yourself?" in text
    assert "isn't on this job's list" not in text and "Which number" not in text
    assert not state_of(engine).answers and not engine.ctx.llm.calls


async def test_chat_t44_yes_after_being_asked_again(cv_fixtures, tmp_path) -> None:
    """CHAT-T44: the yes counts for both names, "where" is asked once and fills both."""
    engine = await _two_open(tmp_path, cv_fixtures)
    before = state_of(engine).score.score
    await say(engine, LEFT_OUT)
    text = replies(await say(engine, "yes"))[-1]
    assert "Where did you use Sass and Terraform?" in text
    assert [a.where for a in state_of(engine).answers] == ["", ""]
    number = state_of(engine).answers[0].item_number
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(number, where="Company A", text="at Company A"))
    )
    await say(engine, "at Company A")
    state = state_of(engine)
    assert {a.key: a.where for a in state.answers} == {"key2": "Company A", "key3": "Company A"}
    assert state.pending_followup is None and state.score.score > before


async def test_chat_t45_no_or_one_name_after_being_asked_again(cv_fixtures, tmp_path) -> None:
    """CHAT-T45: a no is a no to both; one name is only that name."""
    engine = await _two_open(tmp_path, cv_fixtures)
    await say(engine, LEFT_OUT)
    await say(engine, "no")
    assert {a.key: a.status for a in state_of(engine).answers} == {"key2": "no", "key3": "no"}
    engine = await _two_open(tmp_path / "second", cv_fixtures)
    await say(engine, LEFT_OUT)
    await say(engine, "only Sass at Company A")
    assert {a.key: a.status for a in state_of(engine).answers} == {"key2": "yes"}


async def test_chat_t46_both_with_details(cv_fixtures, tmp_path) -> None:
    """CHAT-T46: "both" with a company needs no model; with details the model reads it once and
    both skills get the answer."""
    engine = await _two_open(tmp_path, cv_fixtures)
    await say(engine, "1 yes, both at Company A")
    assert {a.key: a.where for a in state_of(engine).answers} == {
        "key2": "Company A",
        "key3": "Company A",
    }
    assert not engine.ctx.llm.calls_for("parse_answers")
    engine = await _two_open(tmp_path / "second", cv_fixtures)
    number = state_of(engine).questions[0].items[0]
    said = "I used both for the ferry site"
    engine.ctx.llm.queue(
        "parse_answers",
        parse_reply(answer(number, where="ferry site", text=f"{number}: {said}")),
    )
    await say(engine, said)
    assert {a.key: (a.where, a.text) for a in state_of(engine).answers} == {
        "key2": ("ferry site", said),
        "key3": ("ferry site", said),
    }


async def test_chat_t47_an_unplaced_they_is_about_the_question(cv_fixtures, tmp_path) -> None:
    """CHAT-T47: when the model can't place "them", the open question is asked again. A skill
    the job doesn't ask for is still said to be off the list."""
    engine = await _two_open(tmp_path, cv_fixtures)
    said = "my colleagues handled them mostly"
    engine.ctx.llm.queue("parse_answers", parse_reply(unmapped=[said]))
    (text,) = replies(await say(engine, f"1. {said}"))
    assert "Have you used Sass and Terraform yourself?" in text and "job's list" not in text
    engine = await _two_open(tmp_path / "second", cv_fixtures)
    engine.ctx.llm.queue("parse_answers", parse_reply(unmapped=["Splunk at Company A"]))
    (text,) = replies(await say(engine, "1. Splunk at Company A"))
    assert "isn't on this job's list" in text


async def test_chat_t47_other_requests_keep_their_route(cv_fixtures, tmp_path) -> None:
    """CHAT-T47: a question or another request after being asked again is not an answer."""
    engine = await _two_open(tmp_path, cv_fixtures)
    await say(engine, LEFT_OUT)
    (intent,) = await route("go ahead", [], state_of(engine), engine.ctx.llm)
    assert intent.intent == "approve"
    engine.ctx.llm.queue("route", {"intents": [{"intent": "question", "text": "x"}]})
    (intent,) = await route("why do they matter?", [], state_of(engine), engine.ctx.llm)
    assert intent.intent == "question"


@pytest.mark.parametrize(
    ("reply", "question", "claimed"),
    [
        ("I know both", TWO, True),
        ("yes, all of them at Company B", TWO, True),
        ("I've used them for years", TWO, True),
        ("I used both but didn't put them in my CV", TWO, True),
        ("yes", AGAIN, True),
        ("yes, obviously, in every project", AGAIN, True),
        ("yes", TWO, False),  # which ones?
        ("I know this is common", TWO, False),
        ("I know these are needed", TWO, False),
        ("both are necessary", TWO, False),
        ("I haven't used them", AGAIN, False),
        ("I want to learn both", AGAIN, False),
        ("yes Sass, not the other", AGAIN, False),
        ("I would use them if asked", TWO, False),
        ("I never used both", TWO, False),
    ],
)
def test_chat_t48_what_counts_as_a_yes_to_all(reply, question, claimed) -> None:
    """CHAT-T48 (hard rule 1): only a stated yes claims every name."""
    assert claims_all(question, reply) is claimed


def test_chat_t48_left_out_is_not_a_statement_of_use() -> None:
    """CHAT-T48: reasons for leaving a skill out are told apart from what was done or not."""
    for text in (LEFT_OUT, "I forgot to add it", "everyone has these"):
        assert says_left_out(text)
    for text in ("I have basic knowledge of it", "never used it", "SOAP at Company A", "yes"):
        assert not says_left_out(text)


def test_chat_t48_a_yes_to_one_name_is_not_asked_which() -> None:
    """CHAT-T48: "yes" to a question about a single skill is a yes to it."""
    one = TWO.model_copy(update={"items": [1], "names": ["Sass"]})
    assert claims_all(one, "yes")


async def test_chat_t49_an_old_question_is_not_asked_after_the_cv(cv_fixtures, tmp_path) -> None:
    """CHAT-T49: once the CV is built, a request the model can't place is not taken as a reply to
    a question from before."""
    engine = await _two_open(tmp_path, cv_fixtures)
    state = state_of(engine)
    state.conv_state = "DELIVERED"
    engine.ctx.sessions.save(state)
    engine.ctx.llm.queue("parse_answers", parse_reply(unmapped=["I ran them all"]))
    out = await call_tool("record_answers", engine.ctx, {"message": "add that I ran them all"})
    assert "Have you used" not in out.clarification and state_of(engine).focus is None


def test_chat_t49_that_as_a_joining_word_points_at_nothing() -> None:
    """CHAT-T49: "that" in "add that I ..." is no pointer; "that is basic" is."""
    assert not points_back(["add that I ran a shop of 12"])
    assert points_back(["that is basic"]) and points_back(["they come with the job"])


async def test_chat_t50_a_place_the_model_cannot_place(cv_fixtures, tmp_path) -> None:
    """CHAT-T50 (found live): the reply to "Where did you use X and Y?" names no skill, so the
    model returns it as fitting nothing. It is the place, for both."""
    engine = await _two_open(tmp_path, cv_fixtures)
    await say(engine, "1. I know both")
    assert state_of(engine).pending_followup
    said = "at Company A, for the ferry booking screens"
    engine.ctx.llm.queue("parse_answers", parse_reply(unmapped=[said]))
    text = " ".join(replies(await say(engine, said)))
    assert "isn't on this job's list" not in text and "Where did you" not in text
    assert {a.key: (a.where, a.what) for a in state_of(engine).answers} == {
        "key2": ("Company A", "the ferry booking screens"),
        "key3": ("Company A", "the ferry booking screens"),
    }


async def test_chat_t51_go_ahead_keeps_a_yes_without_a_place(cv_fixtures, tmp_path) -> None:
    """CHAT-T51 (found live): "go ahead" instead of a place offers the skills for the skills line;
    they were left out of the CV without a word."""
    engine = await _two_open(tmp_path, cv_fixtures)
    await say(engine, "1. I know both")
    (text,) = replies(await say(engine, "go ahead"))
    state = state_of(engine)
    assert state.conv_state == "PROPOSE_ADDITIONS"
    assert {(i.kind, i.text) for i in state.proposals} == {
        ("skill", "Sass"),
        ("skill", "Terraform"),
    }


@pytest.mark.parametrize(
    ("reply", "where"),
    [
        ("Company A", "Company A"),
        ("in my ferry timetable project", "my ferry timetable project"),
        ("not at Company A", None),
        ("why do you ask?", None),
        ("many places", None),
    ],
)
def test_chat_t50_only_a_place_is_a_place(reply, where) -> None:
    """CHAT-T50: the user's own words, or nothing."""
    bank = FactBank(facts=[Fact(id="F1", kind="role", text="Dev, Company A", company="Company A")])
    filled = fill_missing(Answer(key="k", level="used"), reply, bank)
    assert (filled.where if filled else None) == where


async def test_chat_t52_one_line_for_skills_told_together(cv_fixtures, tmp_path) -> None:
    """CHAT-T52: one reply about two skills gives one line naming both, not two copies of it, and
    the reply names both."""
    engine = await _two_open(tmp_path, cv_fixtures)
    await say(engine, "1. I know both")
    said = "at Company A, for the ferry booking screens"
    engine.ctx.llm.queue("parse_answers", parse_reply(unmapped=[said]))
    asked: list[str] = []

    def draft(messages: list[dict]) -> dict:
        asked.append(messages[-1]["content"])
        return {"text": "Used Sass and Terraform for the ferry booking screens."}

    engine.ctx.llm.respond("draft_addition", draft)
    text = " ".join(replies(await say(engine, said)))
    assert "Sass and Terraform at Company A" in text
    items = state_of(engine).proposals
    assert [i.kind for i in items].count("bullet") == 1 and len(asked) == 1
    assert "Sass and Terraform" in asked[0]
    assert {i.text for i in items if i.kind == "skill"} == {"Sass", "Terraform"}


async def test_chat_t53_approved_skills_without_a_place_reach_the_cv(cv_fixtures, tmp_path) -> None:
    """CHAT-T53 (found live): the approved skills were dropped by the final check, which had no
    saved answer to check them against."""
    engine = await _two_open(tmp_path, cv_fixtures)
    await say(engine, "1. I know both")
    await say(engine, "go ahead")
    await call_tool("approve_additions", engine.ctx, {"message": "approve"})
    stored = {a.key: a for a in engine.ctx.profile.answers()}
    assert {k: (a.kind, a.needs()) for k, a in stored.items()} == {
        "key2": ("skill", []),
        "key3": ("skill", []),
    }


def test_chat_t54_a_skill_the_user_confirmed_needs_no_judge() -> None:
    """CHAT-T54 (found live): the model kept one confirmed skill and dropped the other. Code
    decides for a bare name with a yes; anything else is still checked (hard rule 1)."""

    def op(text: str, kind: str = "add_skill") -> EditOp:
        return EditOp(op=kind, address="a", new_text=text, answer_key="k", reason="skill")

    yes = Answer(key="k", requirement_text="Understanding of Sass", level="used", kind="skill")
    assert said_yes_to(op("Sass"), [yes])
    assert not said_yes_to(op("Sass expert"), [yes]) and not said_yes_to(op("Terraform"), [yes])
    assert not said_yes_to(op("Sass", "insert"), [yes]) and not said_yes_to(op("Sass"), [])
    assert not said_yes_to(op("Sass"), [yes.model_copy(update={"status": "no"})])
    either = yes.model_copy(update={"requirement_text": "Java or Kotlin", "named": ["Java"]})
    assert said_yes_to(op("Java"), [either]) and not said_yes_to(op("Kotlin"), [either])
    unclear = either.model_copy(update={"named": [], "choices": ["Java", "Kotlin"]})
    assert not said_yes_to(op("Kotlin"), [unclear])
