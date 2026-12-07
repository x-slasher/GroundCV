"""Routing fixes from the Stage 11 error analysis (code decides, rule 9).

The baseline on old + new test cases (2026-12-06) showed routing misses that code can settle
without the model: replies to an open page choice or to a forget/delete question, "what
exactly did you change", "forget everything about me", a bare greeting and a short question
the model took for a job post. The wording here differs from the eval cases on purpose, so
the rules are checked as rules, not as copies of the test split.
"""

from __future__ import annotations

from conversation.router import (
    Intent,
    as_page_choice,
    confirm_reply,
    keep_confirm_no,
    page_choice_numbers,
    route,
    short_question_not_jd,
)
from core.llm_fake import FakeLLM
from core.store.session import SessionState

PAGE_OPTIONS = ["1. Experience, Company B: ...", "2. Skills: ...", "3. Experience, Company A: ..."]


def _page_state() -> SessionState:
    return SessionState(
        session_id="s",
        conv_state="BUILDING",
        analyzed=True,
        pending={"kind": "page_budget", "options": PAGE_OPTIONS},
    )


def _fake(intent: str, **extra) -> FakeLLM:
    fake = FakeLLM()
    fake.queue("route", {"intents": [{"intent": intent, "text": "x", **extra}]})
    return fake


async def test_yes_or_no_to_an_open_delete_or_forget_question_is_decided_in_code() -> None:
    """A short reply that starts with a yes or no word confirms without a model call."""
    fake = FakeLLM()
    cases = {
        ("delete", "nope"): "no",
        ("delete", "wait, no"): "no",
        ("delete", "don't do that"): "no",
        ("forget", "keep it please"): "no",
        ("forget", "yeah"): "yes",
        ("delete", "ok do it"): "yes",
        ("forget", "sure, go ahead"): "yes",
    }
    for (kind, text), want in cases.items():
        state = SessionState(session_id="s", pending={"kind": kind, "skill": "kafka"})
        intents = await route(text, [], state, fake)
        assert [(i.intent, i.option) for i in intents] == [("confirm", want)], text
    assert fake.calls_for("route") == []


def test_confirm_rule_needs_an_open_question_and_a_short_reply() -> None:
    assert confirm_reply("no", SessionState(session_id="s")) is None
    page = SessionState(session_id="s", pending={"kind": "page_budget", "options": []})
    assert confirm_reply("no", page) is None
    delete = SessionState(session_id="s", pending={"kind": "delete"})
    long_reply = "no I meant that I want you to delete only the kafka answer from last week"
    assert confirm_reply(long_reply, delete) is None
    assert confirm_reply("what would that remove?", delete) is None


async def test_confirm_reply_with_a_second_request_goes_to_the_model() -> None:
    """A yes or no that also asks for something else is not a bare confirm: the model routes
    it so the second request is not lost (fresh-case review, 2026-12-06)."""
    delete = SessionState(session_id="s", pending={"kind": "delete"})
    for text in ("nope but do the pdf", "yes, then make me a job email too"):
        assert confirm_reply(text, delete) is None, text
    fake = FakeLLM()
    fake.queue(
        "route",
        {"intents": [{"intent": "confirm", "option": "no"}, {"intent": "email", "text": "x"}]},
    )
    intents = await route("nope, but draft the email to them", [], delete, fake)
    assert [i.intent for i in intents] == ["confirm", "email"]
    assert len(fake.calls_for("route")) == 1


async def test_what_did_you_change_with_extra_words_lists_changes() -> None:
    fake = FakeLLM()
    state = SessionState(session_id="s", conv_state="DELIVERED")
    for text in (
        "what else did you change?",
        "so what have you actually changed",
        "what changes did you make to my CV?",
    ):
        intents = await route(text, [], state, fake)
        assert [i.intent for i in intents] == ["list_changes"], text
    assert fake.calls_for("route") == []


async def test_forget_everything_about_me_is_delete_profile() -> None:
    fake = FakeLLM()
    state = SessionState(session_id="s")
    for text in ("please forget all about me", "forget me", "erase everything"):
        intents = await route(text, [], state, fake)
        assert [i.intent for i in intents] == ["delete_profile"], text
    assert fake.calls_for("route") == []


async def test_forgetting_one_skill_still_goes_to_the_model() -> None:
    fake = _fake("forget", option="Docker")
    intents = await route("forget everything about Docker", [], SessionState(session_id="s"), fake)
    assert [i.intent for i in intents] == ["forget"]
    assert len(fake.calls_for("route")) == 1


async def test_bare_greeting_is_a_question() -> None:
    fake = FakeLLM()
    for text in ("hi", "Hey there!", "good morning"):
        intents = await route(text, [], SessionState(session_id="s"), fake)
        assert [i.intent for i in intents] == ["question"], text
    assert fake.calls_for("route") == []


async def test_greeting_with_more_words_goes_to_the_model() -> None:
    fake = _fake("question")
    await route("hi, can you write a poem?", [], SessionState(session_id="s"), fake)
    assert len(fake.calls_for("route")) == 1


def test_short_question_taken_for_a_job_post_becomes_a_question() -> None:
    routed = [Intent(intent="new_jd", text="could you adapt my CV to a role?")]
    out = short_question_not_jd(routed, "could you adapt my CV to a role?")
    assert [i.intent for i in out] == ["question"]


def test_long_or_unquestioned_job_posts_are_kept() -> None:
    jd = "Data Analyst at Example Retail. You will build dashboards in SQL and Power BI."
    assert short_question_not_jd([Intent(intent="new_jd", text=jd)], jd)[0].intent == "new_jd"
    long_jd = " ".join(["Requirements: SQL, Python and Excel."] * 6) + " Interested?"
    out = short_question_not_jd([Intent(intent="new_jd", text=long_jd)], long_jd)
    assert out[0].intent == "new_jd"


def test_page_choice_numbers_reads_digits_and_ordinals() -> None:
    assert page_choice_numbers("cut line 3", PAGE_OPTIONS) == [3]
    assert page_choice_numbers("drop the second one", PAGE_OPTIONS) == [2]
    assert page_choice_numbers("lose the last added line", PAGE_OPTIONS) == [3]
    assert page_choice_numbers("keep two pages", PAGE_OPTIONS) == []


async def test_open_page_choice_turns_edits_and_approvals_into_the_choice() -> None:
    """Approval or "fine" keeps the page; a removal with a number removes that line."""
    cases = [
        ("approve", "the extra page is ok", {}, "keep"),
        ("approve", "go ahead with 2 pages", {}, "keep"),
        ("confirm", "yes", {"option": "yes"}, "keep"),
        ("edit_request", "cut the second new line", {}, "remove 2"),
        ("edit_request", "get rid of 3", {"items": [3]}, "remove 3"),
        ("skip", "skip 1", {"items": [1]}, "remove 1"),
    ]
    for intent, text, extra, want in cases:
        intents = await route(text, [], _page_state(), _fake(intent, **extra))
        assert [(i.intent, i.option) for i in intents] == [("choose_option", want)], text


async def test_unclear_page_choice_reply_leaves_the_option_empty() -> None:
    """A plain "no" picks neither option; the engine then asks the question again."""
    intents = await route("no", [], _page_state(), _fake("confirm", option="no"))
    assert [(i.intent, i.option) for i in intents] == [("choose_option", "")]


def test_page_choice_leaves_other_intents_and_other_states_alone() -> None:
    state = _page_state()
    letter = [Intent(intent="cover_letter", text="write a cover letter")]
    assert as_page_choice(letter, "write a cover letter", state) == letter
    two = [Intent(intent="approve"), Intent(intent="cover_letter")]
    assert as_page_choice(two, "ok and a cover letter", state) == two
    edit = [Intent(intent="edit_request", text="remove 2")]
    delivered = SessionState(session_id="s", conv_state="DELIVERED")
    assert as_page_choice(edit, "remove 2", delivered) == edit


# Fresh held-out cases (cases_s11b.yaml, 2026-12-07) found more wording code can settle. The
# wording below differs from those cases on purpose.


async def test_which_or_what_with_edit_verbs_lists_changes() -> None:
    fake = FakeLLM()
    state = SessionState(session_id="s", conv_state="DELIVERED")
    for text in (
        "which bullets have you modified?",
        "what parts did you update",
        "Which sections did you alter in it?",
    ):
        intents = await route(text, [], state, fake)
        assert [i.intent for i in intents] == ["list_changes"], text
    assert fake.calls_for("route") == []


async def test_why_or_would_change_questions_still_go_to_the_model() -> None:
    fake = FakeLLM()
    state = SessionState(session_id="s", conv_state="DELIVERED")
    for text in ("why did you change my title?", "what would you change next?"):
        fake.queue("route", {"intents": [{"intent": "question", "text": "x"}]})
        await route(text, [], state, fake)
    assert len(fake.calls_for("route")) == 2


async def test_forget_me_with_a_wholly_word_is_delete_profile() -> None:
    fake = FakeLLM()
    for text in ("erase me for good", "please totally forget everything about me"):
        intents = await route(text, [], SessionState(session_id="s"), fake)
        assert [i.intent for i in intents] == ["delete_profile"], text
    assert fake.calls_for("route") == []


async def test_dropping_what_i_said_about_a_skill_is_forget() -> None:
    fake = FakeLLM()
    state = SessionState(session_id="s", conv_state="DELIVERED")
    intents = await route("remove what I answered about Terraform.", [], state, fake)
    assert [(i.intent, i.option) for i in intents] == [("forget", "Terraform")]
    assert fake.calls_for("route") == []


def _analyzed(conv_state: str) -> SessionState:
    from evals.prompt_evals import Situation, build_state

    return build_state(Situation(conv_state=conv_state, cv=True, jd=True, analyzed=True))


async def test_bare_build_request_after_the_analysis_is_approve() -> None:
    fake = FakeLLM()
    for conv_state in ("SHOW_RESULT", "GAP_QA", "PROPOSE_ADDITIONS"):
        for text in ("ok, build my resume please", "generate the tailored CV"):
            intents = await route(text, [], _analyzed(conv_state), fake)
            assert [i.intent for i in intents] == ["approve"], (conv_state, text)
    assert fake.calls_for("route") == []


async def test_build_request_elsewhere_or_with_more_words_goes_to_the_model() -> None:
    fake = FakeLLM()
    cases = [
        (_analyzed("DELIVERED"), "build my resume please"),
        (SessionState(session_id="s", conv_state="WAIT_INPUT"), "make my CV"),
        (_analyzed("SHOW_RESULT"), "make the CV but leave out the skills section"),
    ]
    for state, text in cases:
        fake.queue("route", {"intents": [{"intent": "question", "text": "x"}]})
        await route(text, [], state, fake)
    assert len(fake.calls_for("route")) == 3


async def test_no_with_a_second_request_keeps_the_no() -> None:
    """The model returned only the second request for "no, but ..." to an open delete
    question; code puts the no back, and turns a model yes into no."""
    delete = SessionState(session_id="s", pending={"kind": "delete"})
    fake = FakeLLM().queue("route", {"intents": [{"intent": "email", "text": "x"}]})
    intents = await route("nah, but draft the email to the recruiter", [], delete, fake)
    assert [(i.intent, i.option) for i in intents] == [("confirm", "no"), ("email", "")]
    routed = [Intent(intent="confirm", option="yes"), Intent(intent="export")]
    got = keep_confirm_no(routed, "don't, just send the pdf", delete)
    assert [(i.intent, i.option) for i in got] == [("confirm", "no"), ("export", "")]


def test_keep_confirm_no_leaves_yes_and_other_states_alone() -> None:
    delete = SessionState(session_id="s", pending={"kind": "delete"})
    routed = [Intent(intent="confirm", option="yes"), Intent(intent="cover_letter")]
    assert keep_confirm_no(routed, "yes, but write a cover letter", delete) == routed
    none_open = SessionState(session_id="s")
    assert keep_confirm_no(routed, "no, but write a cover letter", none_open) == routed
