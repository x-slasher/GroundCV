"""CHAT-T64 to T69: faults the whole-conversation set found (2026-12-23). Invented text."""

from __future__ import annotations

import pytest

from conversation.router import route
from conversation.wording import asks_score, next_question
from core.gaps import GapItem, misspelt, names_said, options, parse_answers, still_learning
from core.match import exact_match
from core.questions import _open_question, fill_missing, real_place
from core.schemas import GapQuestion, Requirement, ResultItem, ResultsView
from tests.conftest import FakeLLM
from tests.stage2.helpers import bank, fact
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import replies, say, state_of
from tests.stage5.test_reply_about_question import _two_open


def _req(text: str) -> Requirement:
    return Requirement(id="R1", text=text, type="must", category="skill")


async def test_chat_t64_a_place_is_a_use(cv_fixtures, tmp_path) -> None:
    """CHAT-T64: a yes with its place counts at once; "how did you use it" is not asked. A yes
    alone is asked where. Learning words still mean less."""
    engine = await _two_open(tmp_path, cv_fixtures)
    number = state_of(engine).questions[0].items[0]
    before = state_of(engine).score.score
    engine.ctx.llm.queue(
        "parse_answers",
        parse_reply(answer(number, where="Company A", level="", text="Sass at Company A")),
    )
    text = replies(await say(engine, "for the shop pages we had Sass at Company A"))[-1]
    state = state_of(engine)
    assert state.answers[0].level == "used" and state.score.score > before
    assert "How did you use" not in text
    engine = await _two_open(tmp_path / "second", cv_fixtures)
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(number, level="", text="Sass, from a course"))
    )
    await say(engine, "Sass, from a course last spring")
    assert state_of(engine).answers[0].level == "familiar"


def test_chat_t65_either_or_names_no_list_has() -> None:
    """CHAT-T65: a yes to one of "A, B or C" is never noted as all three."""
    assert options(_req("HubSpot, Klaviyo or Marketo")) == ["HubSpot", "Klaviyo", "Marketo"]
    assert options(_req("GeoGebra or Desmos")) == ["GeoGebra", "Desmos"]
    assert options(_req("Writing or editing articles")) == []


@pytest.mark.parametrize(
    ("name", "message", "same"),
    [
        ("Kafka", "kafak yes at Company A", True),
        ("Terraform", "never touched terrafrom", True),
        ("Power BI", "powr bi ya", True),
        ("JavaScript", "java at Company A", False),
        ("Redis", "I read this", False),
        ("Vue", "due", False),
    ],
)
def test_chat_t66_a_typo_is_still_the_skill(name, message, same) -> None:
    assert misspelt(name, message) is same


@pytest.mark.parametrize("text", ["go ahead", "ok, go ahead please", "yes go ahead"])
async def test_chat_t67_go_ahead_needs_no_model(cv_fixtures, tmp_path, text) -> None:
    """CHAT-T67: the words the app itself tells people to say."""
    engine = await _two_open(tmp_path, cv_fixtures)
    (intent,) = await route(text, [], state_of(engine), engine.ctx.llm)
    assert intent.intent == "approve" and not engine.ctx.llm.calls


async def test_chat_t68_nothing_to_edit_yet(cv_fixtures, tmp_path) -> None:
    """CHAT-T68: before any line exists, a message about an open item is an answer; a request
    to change something keeps its route."""
    engine = await _two_open(tmp_path, cv_fixtures)
    for said, wanted in [
        ("sass is on every site out there", "answer"),
        ("remove Sass from my CV", "edit_request"),
        ("make it shorter", "edit_request"),
    ]:
        engine.ctx.llm.queue("route", {"intents": [{"intent": "edit_request", "text": said}]})
        (intent,) = await route(said, [], state_of(engine), engine.ctx.llm)
        assert intent.intent == wanted, said


def test_chat_t69_questions_that_read_well() -> None:
    """CHAT-T69: a certificate, "... experience" and an activity are not "work with"; "why is
    it not higher" is about the score."""
    asked = {t: _open_question(t, t) for t in (
        "First aid certificate", "Trade show experience", "Running a coding club", "Figma",
    )}  # fmt: skip
    assert list(asked.values()) == [
        "Do you have a First aid certificate?",
        "Do you have any trade show experience?",
        "Have you done this before: running a coding club?",
        "Have you done any work with Figma?",
    ]
    assert asks_score("why is it not higher?") and not asks_score("why is it so big?")


def test_chat_t70_the_last_question_is_said_again() -> None:
    """CHAT-T70: with one question left it is repeated, not called "question 1"."""
    asked = [
        GapQuestion(text="Have you used Kafka at work?", items=[1], kind="tool"),
        GapQuestion(text="Which of these: Sass or Git?", items=[2], kind="list", answered=True),
    ]
    view = ResultsView(score=5, reason="")
    text, question = next_question(view, [1], [1, 2], asked)
    assert "Have you used Kafka at work?" in text and "go ahead" in text and question is None
    asked[1].answered = False
    assert "My questions above are still open" in next_question(view, [1], [1, 2], asked)[0]


async def _sass(tmp_path, cv_fixtures, **fields):
    engine = await _two_open(tmp_path, cv_fixtures)
    number = state_of(engine).questions[0].items[0]
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(number, **fields)))
    return engine, number


async def test_chat_t71_a_yes_without_a_place_is_asked_where(cv_fixtures, tmp_path) -> None:
    """CHAT-T71: "sass yes" counts, is asked where, and "both companies" answers that when the
    CV has two employers."""
    engine, _ = await _sass(tmp_path, cv_fixtures, level="", kind="skill", text="sass yes")
    text = replies(await say(engine, "sass yes"))[-1]
    state = state_of(engine)
    assert state.answers[0].level == "used" and "Where" in text
    bank = engine.ctx.profile.load_fact_bank()
    companies = list(dict.fromkeys(r.company for r in bank.roles() if r.company))
    filled = fill_missing(state.answers[0], "both companies", bank)
    if len(companies) == 2:
        assert filled is not None and filled.where == " and ".join(companies)
    else:
        assert filled is None
    assert fill_missing(state.answers[0], "both sides of the team", bank) is None


async def test_chat_t72_an_answer_can_be_taken_back(cv_fixtures, tmp_path) -> None:
    """CHAT-T72 (hard rule 1): "scratch that, I never used Sass" ends the earlier yes."""
    engine, number = await _sass(
        tmp_path, cv_fixtures, where="Company A", level="used", text="Sass at Company A"
    )
    await say(engine, "Sass at Company A")
    high = state_of(engine).score.score
    back = "sorry, scratch that, I never used Sass at work"
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(number, "no", text=back)))
    await say(engine, back)
    state = state_of(engine)
    assert [a.status for a in state.answers] == ["no"] and state.score.score < high


@pytest.mark.parametrize(
    ("said", "expected"),
    [("Sass at Company A", []), ("Sass at Company A, and count it please", ["R9"])],
)
async def test_chat_t73_counted_only_when_asked(said, expected) -> None:
    """CHAT-T73: an extra requirement enters the score only when the message talks about
    counting, whatever the model returns."""
    items = [GapItem(1, _req("Sass"), "missing")]
    other = ResultItem(
        number=2,
        requirement_id="R9",
        text="A degree",
        type="nice",
        category="education",
        status="matched",
        group="other",
    )
    fake = FakeLLM()
    fake.queue("parse_answers", parse_reply(answer(1, where="Company A", text=said), count=[2]))
    batch = await parse_answers(said, items, fake, [other])
    assert batch.count_ids == expected


@pytest.mark.parametrize(
    ("said", "learning"),
    [
        ("I'm still learning Airflow", True),
        ("SEO I've only read about", True),
        ("I'd love to learn Kafka", False),
        ("my colleague is learning Kafka", False),
        ("everyone is learning Kafka, I see it a lot", False),
        ("I haven't even tried it", False),
        ("no, never did a tutorial", False),
        ("I would like to start learning Kafka", False),
        ("of course I have, every day at Orchid Learning", False),
    ],
)
def test_chat_t74_learning_is_a_little_a_wish_is_nothing(said, learning) -> None:
    """CHAT-T74: a company called "... Learning" says nothing about learning."""
    assert still_learning(said, said) is learning


async def test_chat_t75_unclear_take_back_ends_the_yes(cv_fixtures, tmp_path) -> None:
    """CHAT-T75 (hard rule 1): also when the model can't tell what "scratch that" means."""
    engine, number = await _sass(
        tmp_path, cv_fixtures, where="Company A", level="used", text="Sass at Company A"
    )
    await say(engine, "Sass at Company A")
    back = "scratch that, Sass was only a short course, I never used it at work"
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(number, "unclear", text=back)))
    await say(engine, back)
    assert [a.status for a in state_of(engine).answers] == ["no"]


def test_chat_t76_both_companies_is_no_company_name() -> None:
    """CHAT-T76: resolved to the CV's two employers, or left empty so it is asked."""
    two = bank(
        fact("F1", "role", "Dev", company="Company A"),
        fact("F2", "role", "Dev", company="Company B"),
    )
    assert real_place("both companies", two) == "Company A and Company B"
    assert real_place("Company A", two) == "Company A"
    assert real_place("both companies", bank(fact("F1", "role", "Dev", company="A"))) == ""


def test_chat_t77_an_option_inside_a_sentence() -> None:
    """CHAT-T77: a yes to one of the two is never noted as the other."""
    assert options(_req("Power BI, or have worked with Docker")) == ["Power BI", "Docker"]


async def test_chat_t78_count_the_degree_counts_only_that() -> None:
    """CHAT-T78: the named kind only; "count both" keeps both."""
    others = [
        ResultItem(
            number=n, requirement_id=f"R{n}", text=t, type="must", category=c, status="matched",
            group="other",
        )
        for n, t, c in [(13, "BSc", "education"), (14, "5+ years", "experience_years")]
    ]  # fmt: skip
    for said, wanted in [
        ("I have the degree, count it please", ["R13"]),
        ("count both please", ["R13", "R14"]),
        ("count 14", ["R14"]),
    ]:
        fake = FakeLLM()
        fake.queue("parse_answers", parse_reply(count=[13, 14]))
        batch = await parse_answers(said, [GapItem(1, _req("Sass"), "missing")], fake, others)
        assert batch.count_ids == wanted, said


async def test_chat_t79_work_with_an_open_skill_is_no_correction(cv_fixtures, tmp_path) -> None:
    """CHAT-T79: "I moved our styles from Less to Sass" answers the question about Sass; a
    message about dates stays a correction."""
    engine = await _two_open(tmp_path, cv_fixtures)
    for said, wanted in [
        ("I moved our styles from Less to Sass last year at Company A", "answer"),
        ("I joined Company A in 2018 and used Sass", "correct_fact"),
    ]:
        engine.ctx.llm.queue("route", {"intents": [{"intent": "correct_fact", "text": said}]})
        (intent,) = await route(said, [], state_of(engine), engine.ctx.llm)
        assert intent.intent == wanted, said


def test_chat_t80_a_misspelt_option_is_the_one_meant() -> None:
    """CHAT-T80: "powr bi" picks Power BI of two; another real skill is never a typo."""
    assert names_said(["Power BI", "Docker"], "powr bi ya at Company A") == ["Power BI"]
    assert names_said(["MySQL", "MSSQL"], "I use MySQL daily") == ["MySQL"]
    assert not misspelt("MSSQL", "I use MySQL daily")


def test_s13_t48_a_product_is_not_the_everyday_word() -> None:
    """S13-T48 (hard rule 1): "the outreach playbook" does not show the tool Outreach."""
    ask = _req("Salesloft or Outreach")
    plain = bank(fact("F1", "bullet", "Trained new staff on the outreach playbook."))
    tool = bank(fact("F1", "bullet", "Ran email sequences in Outreach for new leads."))
    assert exact_match(ask, plain) is None
    assert exact_match(ask, tool).status == "matched"


@pytest.mark.parametrize("second", ["unmapped", "unclear"])
async def test_chat_t81_a_place_is_no_unknown_skill(cv_fixtures, tmp_path, second) -> None:
    """CHAT-T81: "Company A" after "Where did you use Sass and Terraform?" is the answer for
    both, whatever else the model says about it."""
    engine = await _two_open(tmp_path, cv_fixtures)
    first, other = state_of(engine).questions[0].items
    await say(engine, "yes, both")  # read without the model
    assert state_of(engine).pending_followup
    mine = answer(first, where="Company A", level="used", text="Company A")
    reply = (
        parse_reply(mine, unmapped=["Company A"])
        if second == "unmapped"
        else parse_reply(mine, answer(other, "unclear", text="Company A"))
    )
    engine.ctx.llm.queue("parse_answers", reply)
    text = replies(await say(engine, "Company A"))[-1]
    assert "job's list" not in text and "couldn't tell" not in text
    assert {a.where for a in state_of(engine).answers} == {"Company A"}


async def test_chat_t82_a_take_back_is_not_also_unclear(cv_fixtures, tmp_path) -> None:
    """CHAT-T82: once the answer is taken back, "scratch that" is no open question."""
    engine, number = await _sass(
        tmp_path, cv_fixtures, where="Company A", level="used", text="Sass at Company A"
    )
    await say(engine, "Sass at Company A")
    back = "sorry, scratch that, Sass was only a one day course, I never used it at work"
    engine.ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(number, "no", text="Sass was only a one day course"),
            unmapped=["scratch that", "I never used it at work"],
        ),
    )
    text = replies(await say(engine, back))[-1]
    assert "won't claim Sass" in text
    assert "couldn't tell" not in text and "job's list" not in text


async def test_chat_t83_a_corrected_place_stays_a_yes(cv_fixtures, tmp_path) -> None:
    """CHAT-T83: taking back the place does not take back the skill."""
    engine, number = await _sass(
        tmp_path, cv_fixtures, where="Company A", level="used", text="Sass at Company A"
    )
    await say(engine, "Sass at Company A")
    fixed = "scratch that, Sass was at Company B"
    engine.ctx.llm.queue(
        "parse_answers", parse_reply(answer(number, where="Company B", level="used", text=fixed))
    )
    await say(engine, fixed)
    assert [a.status for a in state_of(engine).answers] == ["yes"]
