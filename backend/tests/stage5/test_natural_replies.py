"""CHAT-T01 to T12 (2026-12-21): replies that answer what was said.

The owner tried a real job and wrote that it did not feel like talking to an assistant: "count
them" was counted and then handed back as an answer nobody understood, replies listed fifteen
item numbers, and the letter claimed leadership the CV does not show. All text here is invented.
"""

from __future__ import annotations

import pytest

from conversation import wording
from conversation.router import route
from conversation.rules import is_letter_edit
from core.additions import uncounted
from core.config import Settings
from core.gaps import (
    GapItem,
    bare_reply,
    count_choice,
    names_said,
    none_of_them,
    plain_name,
    status_from_answer,
)
from core.jd import company_name, likely_company, role_title
from core.letters import overclaims, read_addressee, write_letter
from core.llm_fake import FakeLLM
from core.match import kind_match
from core.placement import find_role, place
from core.questions import build_questions, people_led, read_reply, split_reply
from core.results import build_view
from core.schemas import Answer, Fact, FactBank, Match, Requirement
from core.score import compute_score
from core.tools import call_tool
from tests.stage3.helpers import answer, parse_reply
from tests.stage5.helpers import make_engine, replies, say, state_of


async def _start(tmp_path, cv_fixtures, jd: str | None = None):
    engine = make_engine(tmp_path)
    jd = jd or (cv_fixtures.dir / "jd_reference.txt").read_text()
    events = await say(engine, jd, [str(cv_fixtures.path("cv_reference"))])
    return engine, events


async def test_chat_t01_count_them_is_understood(cv_fixtures, tmp_path) -> None:
    """CHAT-T01: "count them" counts the extra requirements, needs no model call, and the reply
    says what changed. It is never quoted back as unclear, and no numbers are listed."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    before = state_of(engine).score.score
    events = await say(engine, "count them")
    (text,) = replies(events)
    state = state_of(engine)
    assert not state.view.group("other") and state.score.score != before
    assert engine.ctx.llm.calls_for("parse_answers") == []
    assert engine.ctx.llm.calls_for("route") == []
    assert text.startswith("Done, both count now. Your CV ")
    assert f"Your score is now {state.score.score:g}/10" in text and f"from {before:g}" in text
    for robotic in ("wasn't sure", "can't match", "Which number", "You can still answer"):
        assert robotic not in text


async def test_chat_t02_count_them_from_the_model_as_unclear(cv_fixtures, tmp_path) -> None:
    """CHAT-T02: in a longer message the model may file "count them" as unclear; code reads it."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    engine.ctx.llm.queue("parse_answers", parse_reply(answer(12, "no"), unmapped=["count them"]))
    out = await call_tool("record_answers", engine.ctx, {"message": "12 no. count them"})
    assert out.clarification == "" and out.count == "all" and len(out.counted) == 2


@pytest.mark.parametrize(
    ("text", "asked", "expected"),
    [
        ("count them", False, "all"),
        ("Yes, count them all please", False, "all"),
        ("count all", False, "all"),
        ("include them in my score", False, "all"),
        ("don't count them", False, "none"),
        ("leave them out", True, "none"),
        ("include it", True, "all"),
        ("include it", False, None),  # may mean the CV line, not the score
        ("count it please", False, None),  # which one is the model's job
        ("count 13", False, None),
        ("count the degree, not the years", False, None),
    ],
)
def test_chat_t03_count_phrases(text, asked, expected) -> None:
    """CHAT-T03: only messages about all of them are decided in code."""
    assert count_choice(text, asked=asked) == expected


async def test_chat_t04_yes_and_no_answer_the_question_asked(cv_fixtures, tmp_path) -> None:
    """CHAT-T04: a plain yes or no answers the last question: first the extra requirements,
    then the items just named. "Yes" to several items asks which one."""
    engine, _ = await _start(tmp_path / "a", cv_fixtures)
    assert state_of(engine).asked == "count"
    await say(engine, "no")
    state = state_of(engine)
    assert len(state.view.group("other")) == 2 and state.answers == []
    asked = state.asked_items
    assert state.asked == "experience" and asked
    (text,) = replies(await say(engine, "yes"))
    assert "Which one" in text and state_of(engine).answers == []

    engine, _ = await _start(tmp_path / "b", cv_fixtures)
    await say(engine, "yes")
    state = state_of(engine)
    assert state.view.group("other") == [] and state.asked == "experience"
    asked = state.asked_items
    await say(engine, "nope")
    assert [(a.item_number, a.status) for a in state_of(engine).answers] == [
        (n, "no") for n in asked
    ]


async def test_chat_t05_none_of_them(cv_fixtures, tmp_path) -> None:
    """CHAT-T05: "none of them" is a no to every missing item; what the CV partly shows stays."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    view = state_of(engine).view
    missing = {i.number for i in view.group("missing")}
    partial = [i.number for i in view.group("partial")]
    (text, *_) = replies(await say(engine, "I have none of the missing ones"))
    state = state_of(engine)
    assert {a.item_number for a in state.answers} == missing
    assert all(a.status == "no" for a in state.answers)
    assert [i.number for i in state.view.group("partial")] == partial
    assert "I won't claim" in text
    assert none_of_them("no to all of them") and not none_of_them("no kafka")


async def test_chat_t06_a_later_yes_is_not_an_answer(cv_fixtures, tmp_path) -> None:
    """CHAT-T06: after something else was discussed, a yes no longer means the old question."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    engine.ctx.llm.queue("career", {"text": "Prepare a few stories."})
    await say(engine, "How should I prepare for the interview?")
    assert state_of(engine).asked == ""
    await say(engine, "yes")
    assert len(state_of(engine).view.group("other")) == 2
    assert bare_reply("yes at company B") is None


async def test_chat_t07_opening_message(cv_fixtures, tmp_path) -> None:
    """CHAT-T07: after the card comes a message that names strengths, the must-haves that are
    missing and the extra requirements. The card does not repeat the questions."""
    _, events = await _start(tmp_path, cv_fixtures)
    card, talk = [e for e in events if e.type == "reply"]
    assert card.data["closing"] == "" and card.data["other_question"] == ""
    assert "Answer any of" not in card.text
    assert "good fit" in talk.text and "Python" in talk.text
    assert "Kafka" in talk.text and "Kubernetes in production" in talk.text
    assert "BSc in Computer Science" in talk.text and "Should I count them?" in talk.text
    options = next(e.options for e in events if e.type == "quick_replies")
    assert options == ["Count them", "I have none of the missing ones", "Go ahead"]


async def test_chat_t08_every_button_works(cv_fixtures, tmp_path) -> None:
    """CHAT-T08: each suggested reply is understood without asking what it means."""
    for n, option in enumerate(("Count them", "I have none of the missing ones")):
        engine, _ = await _start(tmp_path / str(n), cv_fixtures)
        text = " ".join(replies(await say(engine, option)))
        assert "can't match" not in text and engine.ctx.llm.calls_for("parse_answers") == []


def test_chat_t09_names_read_like_speech() -> None:
    """CHAT-T09: requirements are shortened to how a person would say them."""
    names = {
        "Strong proficiency in Rust or Zig": "Rust or Zig",
        "Workflow tools (low-code) solutions such as Alpha, Beta, and Gamma": "Workflow tools "
        "solutions",
        "4+ years of experience in lab software, with a focus on imaging": "4+ years of "
        "experience in lab software",
        "Experience in finance, tax, or audit software": "finance, tax, or audit software",
        "Tools such as Splunk": "Tools such as Splunk",  # nothing left without the example
        "Team leadership": "team leadership",
        "Kafka": "Kafka",
    }
    assert {k: plain_name(k) for k in names} == names
    # What a requirement asks for is said without its lead-in...
    lead_ins = {
        "Exposure to cloud platforms": "cloud platforms",
        "Exposure to AWS": "AWS",
        "Strong background in data engineering": "data engineering",
        "Demonstrated proficiency with SQL tools": "SQL tools",
        "Experience designing APIs": "designing APIs",
        "Working with legacy systems": "legacy systems",
        "Familiar with Docker": "Docker",
        "Have worked with Kubernetes": "Kubernetes",
        "You have experience with Kafka": "Kafka",
        "Has experience in sales": "sales",
        "Have a strong background in finance": "finance",
        "Have used forklifts": "forklifts",
        "Worked in retail": "retail",
        "Using Excel": "Excel",
        "Used Salesforce": "Salesforce",
        "Experience SQL": "SQL",
    }
    assert {k: plain_name(k) for k in lead_ins} == lead_ins
    # ...but a name that only starts with such a word keeps it.
    whole = {
        "Work ethic": "Work ethic",
        "Knowledge sharing": "knowledge sharing",
        "Used car sales": "Used car sales",
        "Working capital management": "working capital management",
        "Background in": "Background in",
    }
    assert {k: plain_name(k) for k in whole} == whole
    assert wording.and_list(["a", "b", "c"]) == "a, b and c"
    assert wording.and_list(["a", "b", "c", "d", "e"]) == "a, b, c and 2 more"
    assert wording.and_list(["SQL", "Java or Kotlin"]) == "SQL, and Java or Kotlin"


async def test_chat_t10_thanks_and_why_this_score(cv_fixtures, tmp_path) -> None:
    """CHAT-T10: thanks gets a friendly reply, not the off-topic one; "why is my score low"
    is answered from the results."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    (text,) = replies(await say(engine, "ok thanks!"))
    assert text.startswith("You're welcome")
    engine.ctx.llm.queue(
        "route", {"intents": [{"intent": "question", "text": "why is my score so low?"}]}
    )
    (text,) = replies(await say(engine, "why is my score so low?"))
    assert "6.7/10" in text and "Kafka" in text and engine.ctx.llm.calls_for("career") == []
    for text in ("why is it still so low?", "Why 6.7/10?", "how can I improve my score"):
        assert wording.SCORE_QUESTION.search(text), text
    for text in ("why is the salary so low?", "how do I prepare?", "why did they ask for Kafka?"):
        assert not wording.SCORE_QUESTION.search(text), text
    routed = await route("thanks, now write an email", [], state_of(engine), _email_route())
    assert [i.intent for i in routed] == ["email"]


def _email_route() -> FakeLLM:
    return FakeLLM().queue("route", {"intents": [{"intent": "email", "text": "write an email"}]})


def test_chat_t11_the_finished_cv_says_what_changed() -> None:
    """CHAT-T11: the delivery message names the changes, or says plainly that there are none."""
    text = wording.built(['Added: "X"', 'Added: "Y"', "Added Go to your skills."])
    assert text == "I added 2 new lines and added 1 skill."
    assert "didn't find anything to change" in wording.built([])


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("tideline. i dont know the hiring manager name", ("Tideline", "", False)),
        (
            "It's for Tideline, the hiring manager is Sam Example",
            ("Tideline", "Sam Example", False),
        ),
        ("Example & Sons, Inc.", ("Example & Sons, Inc", "", False)),
        ("shop.example.com", ("Shop.example.com", "", False)),
        ("i don't know", ("", "", True)),
        ("", ("", "", False)),
    ],
)
def test_chat_t12_company_reply(reply, expected) -> None:
    """CHAT-T12: only the name is kept from the reply, for the letter and the file name."""
    assert read_addressee(reply) == expected


def test_chat_t13_role_and_company_from_the_post() -> None:
    """CHAT-T13: a labelled title is the role, never the company, also when copied lines run
    together; a company named again and again is offered as a guess."""
    post = (
        "Job Title: Team Lead - Harbour SystemsJob Grade: 4Reference Code: X-1\n"
        "You will run Tideline's booking platform. Work with Tideline’s partners.\n"
        "Improve the use of Tideline tools."
    )
    assert role_title(post) == "Team Lead - Harbour Systems"
    assert company_name(post) is None and likely_company(post) == "Tideline"
    assert role_title("Data Engineer, Tideline\n\nMust have SQL.") == "Data Engineer"
    assert role_title("Data Engineer at Tideline\n\nMust have SQL.") == "Data Engineer"
    assert company_name("Data Engineer\nCompany: Tideline\n") == "Tideline"
    assert role_title("We are hiring people who love boats and want to build things.") == ""
    assert likely_company("Our team's work. Our team's goals. Our team's tools.") == ""


async def test_chat_t14_letter_for_the_suggested_company(cv_fixtures, tmp_path) -> None:
    """CHAT-T14: the job post's company is offered; "yes" takes it. The letter opens with the
    role and company, keeps its closing line and drops a claim of leading the CV doesn't make."""
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text().split("\n", 1)[1]
    jd = (
        "Job Title: Senior Backend Engineer\nTideline's shop. Tideline's team. Join Tideline.\n"
    ) + jd
    engine, _ = await _start(tmp_path, cv_fixtures, jd)
    events = await say(engine, "Can you write a cover letter?")
    assert "Which company" in replies(events)[-1] and "Tideline" in replies(events)[-1]
    bank = engine.ctx.profile.load_fact_bank()
    rest = next(f for f in bank.facts if "REST APIs" in f.text)
    good = {"text": "I built REST APIs in Python.", "about": "user", "fact_ids": [rest.id]}
    strong = {
        "text": "I have experience leading development work in Python.",
        "about": "user",
        "fact_ids": [rest.id],
    }
    letter = {"subject": "", "paragraphs": [{"sentences": [good, strong]}]}
    engine.ctx.llm.queue("cover_letter", letter).queue("cover_letter", letter)
    events = await say(engine, "yes but i dont know who the manager is")
    text = next(e.text for e in events if e.kind == "cover_letter")
    assert "I'm applying for the Senior Backend Engineer role at Tideline." in text
    assert "I built REST APIs" in text and "leading" not in text
    assert "Thank you for your time." in text
    assert "cover letter for Tideline" in replies(events)[-1]
    assert next(e.path for e in events if e.type == "file").endswith("_Tideline_cover_letter.docx")
    needs = engine.ctx.llm.calls_for("cover_letter")[0].messages[-1]["content"]
    assert "Kafka" not in needs.split("<job_needs>")[1].split("</job_needs>")[0]


def test_chat_t15_overclaims() -> None:
    """CHAT-T15: rank and depth words need a cited line that uses the same kind of word."""
    team = ["The squad worked in two-week sprints and reviewed code in pairs."]
    assert overclaims("I led development in an agile team.", team) == ["led"]
    assert overclaims("I am proficient in Python.", ["Python"]) == ["proficient"]
    assert overclaims("I led a squad of four.", ["Led four developers."]) == []
    assert overclaims("I want the Team Lead role.", team, allowed=("Team Lead",)) == []
    assert overclaims("I worked in two-week sprints.", team) == []


async def test_chat_t16_no_question_twice(cv_fixtures, tmp_path) -> None:
    """CHAT-T16: items already asked about are not asked about again."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    first = set(state_of(engine).asked_before)
    texts = [replies(await say(engine, m))[-1] for m in ("count them", "yes")]
    assert first <= set(state_of(engine).asked_before)
    assert "My questions above are still open" in texts[0]
    assert texts[0].count("?") <= 1 and "Kafka" not in texts[0].split("/10")[-1]


async def test_chat_t17_a_lead_in_is_cut_not_the_whole_sentence() -> None:
    """CHAT-T17: a sentence that fails only because its lead-in repeats the job's word keeps its
    supported part; sentences that passed stay when the letter is drafted again; a sentence
    resting only on a skill name is dropped; a line's own job may be named with it."""
    texts = [
        "Added GitHub Actions checks so each merge is tested.",
        "Built parcel tracking APIs in Python for 40 warehouses.",
        "Wrote the depot stock report in Python.",
        "Moved the loans database to PostgreSQL.",
    ]
    facts = [Fact(id=f"F{n}", kind="bullet", text=t, role_id="R") for n, t in enumerate(texts, 1)]
    role = Fact(id="R", kind="role", text="Developer, Harbour Freight Tools, 2021 - Present")
    bank = FactBank(facts=[role, *facts, Fact(id="F9", kind="skill", text="Docker")])

    def draft(*sentences) -> dict:
        rows = [{"text": t, "about": "user", "fact_ids": [f]} for t, f in sentences]
        return {"subject": "", "paragraphs": [{"sentences": rows}]}

    fake = FakeLLM().respond("verify_line", lambda m: {"supported": True})
    fake.queue(
        "cover_letter",
        draft(
            (
                "Regarding CI/CD pipelines, I added GitHub Actions checks so each merge is tested.",
                "F1",
            ),
            ("I led the move of the loans database to PostgreSQL.", "F4"),
        ),
    ).queue(
        "cover_letter",
        draft(
            (
                "Furthermore, I built parcel tracking APIs in Python, which aligns with the "
                "need for RESTful APIs.",
                "F2",
            ),
            ("I added GitHub Actions checks.", "F1"),
            ("My work includes using Docker in deployments.", "F9"),
        ),
    )
    letter = await write_letter("cover_letter", bank, ["CI/CD"], "Tideline", fake, Settings())
    body = " ".join(letter.paragraphs)
    assert (
        "I added GitHub Actions checks so each merge is tested." in body and "Regarding" not in body
    )
    assert "I built parcel tracking APIs in Python." in body and "Furthermore" not in body
    assert body.count("GitHub Actions") == 1 and "I led" not in body
    checked = [c.messages[-1]["content"] for c in fake.calls_for("verify_line")]
    assert all("Harbour Freight Tools" in text for text in checked) and "Docker" not in body
    _, second = (c.messages[-1]["content"] for c in fake.calls_for("cover_letter"))
    assert "claims more than its lines (led)" in second


async def test_chat_t19_a_letter_edit_is_declined_not_rewritten(cv_fixtures, tmp_path) -> None:
    """CHAT-T19: asking to change a letter gets an honest no, never a silently new letter."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    (text,) = replies(await say(engine, "make the cover letter warmer"))
    assert "can't make that change" in text and engine.ctx.llm.calls_for("cover_letter") == []
    for edit in ("shorten the email", "Make my cover letter a bit more formal"):
        assert is_letter_edit(edit)
    for new in ("make my cover letter", "write the cover letter now", "make the email please"):
        assert not is_letter_edit(new)


async def test_chat_t20_no_sentence_points_at_a_missing_one() -> None:
    """CHAT-T20: "that experience" goes when the sentence it refers to was left out."""
    lines = ["Built the ferry timetable API in Python.", "Wrote the crew rota tool in Python."]
    facts = [Fact(id=f"F{n}", kind="bullet", text=t) for n, t in enumerate(lines, 1)]
    rows = [
        {"text": "I led the timetable team.", "about": "user", "fact_ids": ["F1"]},
        {"text": "I used that experience in Python.", "about": "user", "fact_ids": ["F1"]},
        {"text": "I wrote the crew rota tool in Python.", "about": "user", "fact_ids": ["F2"]},
    ]
    draft = {"subject": "", "paragraphs": [{"sentences": rows}]}
    fake = FakeLLM().respond("verify_line", lambda m: {"supported": True})
    fake.queue("cover_letter", draft).queue("cover_letter", draft)
    bank = FactBank(facts=facts)
    letter = await write_letter("cover_letter", bank, ["Python"], "", fake, Settings())
    body = " ".join(letter.paragraphs)
    assert "that experience" not in body and "I wrote the crew rota tool" in body


LOW_CODE = ["Alpha", "Beta", "Gamma"]
ASKS = [
    ("REST APIs", "must", [], "matched", []),
    ("Strong proficiency in Java or Kotlin", "must", [], "missing", []),
    ("low-code tools such as Alpha, Beta, and Gamma", "must", LOW_CODE, "missing", []),
    ("5+ years of experience with low-code tools such as Alpha, Beta, and Gamma", "must")
    + (LOW_CODE, "missing", []),
    ("Experience leading a software team in an Agile environment", "must", [], "partial", []),
    ("protocols (REST, SOAP, SFTP, Webhooks)", "nice", ["REST", "SOAP", "SFTP", "Webhooks"])
    + ("partial", ["REST"]),
    ("file formats (XML, CSV)", "nice", ["XML", "CSV"], "missing", []),
]


def _asks() -> tuple[list[Requirement], list[Match]]:
    reqs, matches = [], []
    for n, (text, kind, listed, status, shown) in enumerate(ASKS, 1):
        reqs.append(
            Requirement(
                id=f"R{n}", text=text, type=kind, category="skill", key=f"key{n}", listed=listed
            )
        )
        matches.append(
            Match(requirement_id=f"R{n}", status=status, evidence="A line.", shown=shown)
        )
    return reqs, matches


async def _asked(tmp_path, cv_fixtures):
    """A session after the results of an invented job with the asks above."""
    engine, _ = await _start(tmp_path, cv_fixtures)
    state = state_of(engine)
    state.requirements, state.original_matches = _asks()
    state.matches = state.original_matches
    state.score = compute_score(state.requirements, state.matches)
    bank = engine.ctx.profile.load_fact_bank()
    state.view = build_view(state.requirements, state.matches, state.score, bank)
    state.numbers = {i.requirement_id: i.number for i in state.view.items}
    state.count_other, state.asked = {}, "experience"
    state.questions = build_questions(state.view)
    state.asked_before = [n for q in state.questions for n in q.items]
    engine.ctx.sessions.save(state)
    return engine


def _status(engine) -> dict[str, str]:
    return {m.requirement_id: m.status for m in state_of(engine).matches}


def test_chat_t22_a_verdict_and_specific_questions() -> None:
    """CHAT-T22: the first message says how good the fit is, what blocks it, and asks numbered
    questions about it. Two lines that list the same tools are one gap and one question."""
    reqs, matches = _asks()
    score = compute_score(reqs, matches)
    text, questions = wording.opening(build_view(reqs, matches, score, FactBank(facts=[])))
    assert "Your CV fully shows 1 of the 7 things I scored and partly shows 2." in text
    assert "The real blockers are Java or Kotlin, and low-code tools:" in text
    assert "1. Have you used Java or Kotlin at work or in a project?" in text
    assert "2. Have you used Alpha, Beta, Gamma or anything similar on a real project?" in text
    assert "3. How many people have you led, where," in text
    assert "with, and where: SOAP, SFTP, Webhooks, XML or CSV?" in text  # REST is in the CV
    assert [q.kind for q in questions] == ["tool", "tool", "lead", "list"]
    assert len(questions[1].items) == 2


async def test_chat_t23_numbered_answers(cv_fixtures, tmp_path) -> None:
    """CHAT-T23: "1 no 2 no 3 4 at Company B 4 SOAP and XML at Company A" is read by question
    number without a model call. A no covers both low-code lines; SOAP is not SFTP."""
    engine = await _asked(tmp_path, cv_fixtures)
    text = "1. no\n2. no\n3. 4 at Company B\n4. SOAP and XML at Company A"
    (reply, *_) = replies(await say(engine, text))
    llm, state = engine.ctx.llm, state_of(engine)
    assert llm.calls_for("parse_answers") == [] and llm.calls_for("route") == []
    said = {a.key: a for a in state.answers}
    assert [said[k].status for k in ("key2", "key3", "key4")] == ["no"] * 3
    assert (said["key5"].level, said["key5"].what) == ("led", "4 people")
    assert (said["key6"].named, said["key6"].where) == (["SOAP"], "Company A")
    assert said["key7"].named == ["XML"]
    assert _status(engine)["R5"] == "matched" and _status(engine)["R2"] == "missing"
    assert "SOAP and XML at Company A" in reply and "SFTP" not in reply
    assert "won't claim Java or Kotlin" in reply and "can't match" not in reply


async def test_chat_t24_one_line_per_question(cv_fixtures, tmp_path) -> None:
    """CHAT-T24: without numbers, one line per question in order means the same."""
    engine = await _asked(tmp_path, cv_fixtures)
    await say(engine, "no\nno\nno\nSOAP at Company A")
    state = state_of(engine)
    assert {a.key: a.status for a in state.answers} == dict(
        key2="no", key3="no", key4="no", key6="yes"
    )
    assert _status(engine)["R5"] == "partial"  # a no never lowers what the CV shows
    assert split_reply("no\nno", state.questions, []) == []


async def test_chat_t25_details_go_to_the_model(cv_fixtures, tmp_path) -> None:
    """CHAT-T25: an answer that says what was done goes to the model under its item's number;
    a yes counts for both low-code lines, but not as five years."""
    engine = await _asked(tmp_path, cv_fixtures)
    number = state_of(engine).numbers["R3"]
    engine.ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(
                number,
                where="Company A",
                what="synced orders",
                level="",
                text=f"{number}: Beta at Company A, synced orders",
            )
        ),
    )
    await say(engine, "1 no, 2 Beta at Company A, synced orders")
    (call,) = engine.ctx.llm.calls_for("parse_answers")
    assert f"{number}: Beta at Company A" in call.messages[-1]["content"]
    said = {a.key: a for a in state_of(engine).answers}
    assert said["key3"].named == ["Beta"] and said["key3"].level == "used"
    assert said["key3"].text == "Beta at Company A, synced orders"
    assert _status(engine)["R4"] == "partial"


async def test_chat_t26_only_named_tools_reach_the_cv(cv_fixtures, tmp_path) -> None:
    """CHAT-T26: skills lines get the tools the user named, never the others in the list."""
    engine = await _asked(tmp_path, cv_fixtures)
    await say(engine, "1 no, 2 no, 3 no, 4 SOAP, XML at Company A, not SFTP")
    out = await call_tool("propose_additions", engine.ctx, {})
    assert {i.text for i in out.items} == {"SOAP", "XML"}
    assert all(i.kind == "skill" for i in out.items)
    bank = engine.ctx.profile.load_fact_bank()
    kept = " ".join(f.text for f in bank.facts if f.source == "user_answer")
    assert "SOAP" in kept and "SFTP" not in kept and "Webhooks" not in kept
    assert find_role("Company A", bank)


async def test_chat_t27_a_yes_asks_what_is_missing(cv_fixtures, tmp_path) -> None:
    """CHAT-T27: a plain yes to "Java or Kotlin" asks which one, never assumes both."""
    engine = await _asked(tmp_path, cv_fixtures)
    text = replies(await say(engine, "1 yes"))[-1]
    assert "Which one have you used: Java or Kotlin?" in text
    assert _status(engine)["R2"] == "missing" or state_of(engine).pending_followup == "key2"
    assert Answer(key="k", level="used", where="X", choices=["A", "B"]).needs() == ["which"]


def test_chat_t28_asking_for_the_score() -> None:
    """CHAT-T28: "provide me a score out of 10" is answered from the results."""
    for text in ("provide me a score out of 10", "what is my score?", "rate my cv"):
        assert wording.SCORE_QUESTION.search(text), text
    assert not wording.SCORE_QUESTION.search("what is the salary?")


def test_chat_t29_a_number_keeps_its_meaning() -> None:
    """CHAT-T29: a drafted line can't say what a number counts when the user didn't; numbers
    beyond the questions mean the list on the card."""
    said = "role: Company B\nwhat: order events\nuser_words: 3 at Company B, 4 devs"
    assert uncounted("Used the tool at Company B for 3 users.", said)
    assert uncounted("Led 4 developers on 3 events.", said) == []
    reqs, matches = _asks()
    view = build_view(reqs, matches, compute_score(reqs, matches), FactBank(facts=[]))
    questions = build_questions(view)
    assert split_reply("1 no\n9 yes at Company B", questions, []) == []
    assert [p for _, p in split_reply("3. 4 at Company B", questions, [])] == ["4 at Company B"]


async def test_chat_t30_the_score_during_a_follow_up(cv_fixtures, tmp_path) -> None:
    """CHAT-T30: asking for the score while a follow-up is open gets the score, in code."""
    engine = await _asked(tmp_path, cv_fixtures)
    await say(engine, "1 yes")
    (text,) = replies(await say(engine, "provide me a score out of 10"))
    assert text.startswith("It's ") and "/10. Your CV " in text
    assert state_of(engine).pending_followup == "key2" and not engine.ctx.llm.calls_for("reply")


async def test_chat_t31_new_experience_while_lines_wait(cv_fixtures, tmp_path) -> None:
    """CHAT-T31: "I also used ..." while lines wait for approval is recorded or answered, never
    dropped; an unclear change says how to change a line."""
    engine = await _asked(tmp_path, cv_fixtures)
    await say(engine, "1 no, 2 no, 3 no, 4 SOAP at Company A")
    await say(engine, "go ahead")
    assert state_of(engine).conv_state == "PROPOSE_ADDITIONS"
    llm = engine.ctx.llm
    for text in ("i also used Splunk at Company A", "make it nicer"):
        llm.queue("route", {"intents": [{"intent": "edit_request", "text": text}]})
    llm.queue("parse_answers", parse_reply(unmapped=["Splunk at Company A"]))
    (text,) = replies(await say(engine, "i also used Splunk at Company A"))
    assert "Splunk" in text and "isn't on this job's list" in text
    assert state_of(engine).conv_state == "PROPOSE_ADDITIONS" and state_of(engine).proposals
    (text,) = replies(await say(engine, "make it nicer"))
    assert "haven't changed anything" in text


async def test_chat_t32_score_does_not_ask_again(cv_fixtures, tmp_path) -> None:
    """CHAT-T32: the score explanation doesn't suggest what the user already said no to, or
    mention groups that are empty."""
    engine = await _asked(tmp_path, cv_fixtures)
    await say(engine, "1. no\n2. no\n3. 4 at Company B\n4. SOAP and XML at Company A")
    (text,) = replies(await say(engine, "what is my score?"))
    assert "You've told me you don't have Java or Kotlin" in text
    assert "biggest lift" not in text and " 0" not in text
    project = Answer(key="k", kind="project", level="used", where="Company A", what="a tool")
    bank = engine.ctx.profile.load_fact_bank()
    assert place(project, "travel software", bank, []).kind == "bullet"


def test_chat_t33_questions_use_what_the_cv_says() -> None:
    """CHAT-T33: the leadership question names the "Led ..." line; must-haves come first in the
    shared question; a tool's parts are not asked next to it; years are named as a strength."""
    bank = FactBank(
        facts=[
            Fact(id="F1", kind="role", text="Developer, Ferry Works", company="Ferry Works"),
            Fact(id="F2", kind="bullet", text="Led the timetable rebuild, on time.", role_id="F1"),
            Fact(id="F3", kind="skill", text="Large Language Models"),
        ]
    )
    stack = ["Log Stack", "Searcher", "Shipper", "Viewer"]
    reqs = [
        Requirement(id="R1", text="Leading a software team", type="must", category="skill"),
        Requirement(
            id="R2",
            text="tools like Log Stack (Searcher, Shipper) or Viewer",
            type="nice",
            category="skill",
            listed=stack,
        ),
        Requirement(
            id="R3",
            text="standards such as SAML and OpenID",
            type="must",
            category="skill",
            listed=["SAML", "OpenID"],
        ),
        Requirement(id="R4", text="5+ years of work", type="must", category="experience_years"),
    ]
    years = "Your CV shows about 8.5 years of work; the job asks for 5+."
    matches = [
        Match(requirement_id="R1", status="partial", evidence="A line."),
        Match(requirement_id="R2", status="missing"),
        Match(requirement_id="R3", status="partial"),
        Match(requirement_id="R4", status="matched", note=years),
    ]
    view = build_view(reqs, matches, compute_score(reqs, matches), bank)
    text, questions = wording.opening(view)
    assert 'Your CV says "Led the timetable rebuild". How many people did you lead there' in text
    assert "where: SAML, OpenID, Log Stack or Viewer?" in text
    assert "about 8.5 years of experience; they ask for 5+" in text
    items = [GapItem(i.number, reqs[0], "partial") for i in view.items if i.requirement_id == "R1"]
    lead = next(q for q in questions if q.kind == "lead")
    (said,) = read_reply([(lead, "3")], items, view, bank).batch.answers
    assert (said.where, said.level, said.what) == ("Ferry Works", "led", "3 people")
    ai = Requirement(id="R9", text="AI/ML", type="nice", category="skill")
    assert kind_match(ai, bank).status == "matched"
    strict = ai.model_copy(update={"text": "machine learning"})
    assert kind_match(strict, bank) is None


@pytest.mark.parametrize(
    ("reply", "claimed"),
    [
        ("REST yes, SOAP no", ["REST"]),
        ("REST yes SOAP no", ["REST"]),
        ("REST: yes\nSOAP: no", ["REST"]),
        ("SOAP no, REST at Company A", ["REST"]),
        ("SOAP at Company A, SFTP not", ["SOAP"]),
        ("REST at Company A, SOAP I haven't used", ["REST"]),
        ("REST at Company A, SOAP not yet", ["REST"]),
        ("never used SOAP, REST yes", ["REST"]),
        ("REST, SOAP no", []),  # unclear: maybe both
        ("REST no SOAP yes", []),  # unclear without a comma
        ("neither REST nor SOAP", []),
        ("everything except SOAP", []),
        ("REST without SOAP", ["REST"]),
        ("not SOAP, SFTP or REST", []),
        ("SOAP at Company A, not SFTP", ["SOAP"]),
        ("REST but no SOAP", ["REST"]),
        ("SOAP but not much", ["SOAP"]),
        ("REST, SOAP and SFTP at Company A", ["REST", "SOAP", "SFTP"]),
        ("REST and SOAP", ["REST", "SOAP"]),
    ],
)
def test_chat_t34_a_no_after_a_name_is_a_no(reply: str, claimed: list[str]) -> None:
    """CHAT-T34 (hard rule 1): a tool the user said no to is never claimed, also when the no
    comes after its name."""
    assert names_said(["REST", "SOAP", "SFTP"], reply) == claimed


@pytest.mark.parametrize(
    ("reply", "people"),
    [
        ("3", 3),
        ("about 3 at Company B", 3),
        ("3, at Company B", 3),
        ("2 junior developers at Company B", 2),
        ("0", 0),
        ("2 years at Company B", None),
        ("5 months, Company B", None),
        ("2 projects at Company B", None),
        ("3-4 people at Company B", None),
        ("2 or 3 at Company B", None),
        ("10% of the team", None),
        ("2.5 years", None),
    ],
)
def test_chat_t35_only_a_number_of_people_is_people_led(reply: str, people: int | None) -> None:
    """CHAT-T35 (hard rule 1): "2 years at Company B" is not "2 people"."""
    assert people_led(reply) == people


@pytest.mark.parametrize(
    ("first", "title", "company"),
    [
        ("About the job", "", None),
        ("Job Description", "", None),
        ("Overview:", "", None),
        ("Join our team!", "", None),
        ("Ferry Planner - Remote", "Ferry Planner", None),
        ("Ferry Planner | Full-time", "Ferry Planner", None),
        ("Ferry Planner (Remote)", "Ferry Planner", None),
        ("Ferry Planner - Hybrid - Oxhaven", "Ferry Planner", None),  # the post says "in Oxhaven"
        ("Ferry Planner, Tideline - Remote", "Ferry Planner", "Tideline"),
        ("Ferry Planner at Tideline, Oxhaven", "Ferry Planner", "Tideline"),
        ("Remote Sensing Engineer, Tideline", "Remote Sensing Engineer", "Tideline"),
        ("Contract Manager, Tideline", "Contract Manager", "Tideline"),
        ("Job Coach, Tideline", "Job Coach", "Tideline"),
        ("Team Lead", "Team Lead", None),
    ],
)
def test_chat_t36_a_header_or_place_is_no_role_or_company(first, title, company) -> None:
    """CHAT-T36: "About the job" is not a role, and "Remote" or the city is not the employer."""
    post = f"{first}\nYou will plan sailings. The office is in Oxhaven.\n"
    assert (role_title(post), company_name(post)) == (title, company)


async def test_chat_t37_no_company_in_the_reply(cv_fixtures, tmp_path) -> None:
    """CHAT-T37: "skip it" writes the letter without a name, "no" to the company offered asks
    for the right one, and "no thanks" writes nothing. None of them becomes a company."""
    for reply in ("skip it", "go ahead", "just write it", "any company", "leave it blank"):
        assert read_addressee(reply) == ("", "", True)
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text().split("\n", 1)[1]
    jd = f"About the job\nTideline's shop. Tideline's team. Join Tideline.\n{jd}"
    engine, _ = await _start(tmp_path, cv_fixtures, jd)
    llm = engine.ctx.llm
    for reply in ("no thanks", "not now"):
        assert "Which company" in replies(await say(engine, "Can you write a cover letter?"))[-1]
        assert "leave it" in replies(await say(engine, reply))[-1]
        assert state_of(engine).pending is None and not llm.calls_for("cover_letter")
    await say(engine, "Can you write a cover letter?")
    asked = replies(await say(engine, "no"))[-1]
    assert "Which company is it, then?" in asked and "Tideline" not in asked
    empty = {"subject": "", "paragraphs": []}
    llm.queue("cover_letter", empty).queue("cover_letter", empty)
    events = await say(engine, "skip")
    text = next(e.text for e in events if e.kind == "cover_letter")
    assert "I'm applying for this role." in text and state_of(engine).company is None


def test_chat_t38_years_ago_is_not_years_of() -> None:
    """CHAT-T38: "6 years ago" says when, not for how long."""
    asked = Requirement(id="R1", text="5+ years with Java", type="must", category="skill")
    said = {"used it 6 years ago": "partial", "6 years at Company A": "matched"}
    for text, status in said.items():
        assert status_from_answer(asked, Answer(key="java", text=text, level="used")) == status


def test_chat_t39_company_from_the_paragraph_about_the_employer() -> None:
    """CHAT-T39: "Tideline is a ... company" twice, never in lowercase, is offered as a guess;
    a general word or "There is a gym" is not a company."""
    post = (
        "About the job\nYou will plan sailings.\n\n"
        "Tideline is a ferry operator on four islands. Details: https://tideline.example\n"
        "Tideline is an equal opportunity employer.\n"
    )
    assert company_name(post) is None and likely_company(post) == "Tideline"
    assert (
        likely_company("Tideline is a ferry operator. Book a tideline trip.\nTideline is ok.") == ""
    )
    assert likely_company("Experience is a plus.\nExperience is a must.\nExperience with Go.") == ""
    assert likely_company("There is a gym.\nThere is a bar.") == ""
    assert likely_company("Tideline is a ferry operator.") == ""  # once is not enough


def test_chat_t40_role_from_the_opening_after_a_header() -> None:
    """CHAT-T40: after an "About the job" line, the title the opening text asks for is the role; a
    sentence without a capitalised job title gives none."""
    post = "About the job\nThe ferry desk is hiring a Senior Route Planner to plan winter sailings."
    assert role_title(post) == "Senior Route Planner"
    post = "About the job\nTideline is looking for a Booking Systems Engineer who likes boats."
    assert role_title(post) == "Booking Systems Engineer"
    assert role_title("About the job\nWe are looking for someone who loves the sea.") == ""


def test_chat_t41_letter_speaks_to_the_strongest_needs_first() -> None:
    """CHAT-T41: matched before partial, must-haves before nice to haves, a must-have skill
    before the degree, at most six; nothing the CV does not show."""
    from core.store.session import SessionState
    from core.tools import MAX_LETTER_NEEDS, _letter_needs

    asked = [
        ("Ruby", "nice", "skill", "matched"),
        ("Kotlin", "must", "skill", "missing"),
        ("Degree in computing", "must", "education", "matched"),
        ("Booking systems", "must", "skill", "partial"),
        ("Postgres", "must", "skill", "matched"),
        *((f"Tool {n}", "nice", "skill", "matched") for n in range(6)),
    ]
    state = SessionState(session_id="s")
    for n, (text, kind, category, status) in enumerate(asked, start=1):
        state.requirements.append(Requirement(id=f"R{n}", text=text, type=kind, category=category))
        state.matches.append(Match(requirement_id=f"R{n}", status=status))
    needs = _letter_needs(state)
    assert needs[:3] == ["Postgres", "Degree in computing", "Ruby"]
    assert len(needs) == MAX_LETTER_NEEDS and "Kotlin" not in needs
    assert "Booking systems" not in needs  # partial comes after every match


async def test_chat_t42_a_letter_already_written_is_not_offered_again(
    cv_fixtures, tmp_path
) -> None:
    """CHAT-T42: after the cover letter the email is offered; after both, neither is."""
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text()
    engine, _ = await _start(tmp_path, cv_fixtures, jd)
    letter = {"subject": "", "paragraphs": []}
    engine.ctx.llm.queue("cover_letter", letter).queue("cover_letter", letter)
    engine.ctx.llm.queue("email", letter).queue("email", letter)
    events = await say(engine, "Can you write a cover letter? The company is Tideline.")
    if "Which company" in replies(events)[-1]:
        events = await say(engine, "Tideline")
    assert replies(events)[-1].endswith("Want the email too?")
    events = await say(engine, "Email")
    assert "Want the" not in replies(events)[-1]
    assert not [e for e in events if e.type == "quick_replies"]
    assert state_of(engine).letters == ["cover_letter", "email"]
