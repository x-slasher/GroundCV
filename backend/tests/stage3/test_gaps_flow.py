"""S3-T01, T02, T03, T06, T07, T08, T14, T15, T16, T19, T20: gap answers in the tool flow."""

from __future__ import annotations

from core.gaps import GapItem, next_followup, parse_answers
from core.llm_fake import FakeLLM
from core.schemas import Answer
from core.tools import call_tool
from tests.stage2.helpers import req
from tests.stage3.helpers import analyze_reference, answer, make_ctx, parse_reply

BULK = (
    "10 yes, at company B for order events, about 50k a day. 12 no. "
    "9 i led 4 devs on the payments project. and yes count the degree"
)


def _items() -> list[GapItem]:
    return [
        GapItem(9, req("R5", "Team leadership", category="soft"), "partial", "Mentored two"),
        GapItem(10, req("R4", "Kafka"), "missing"),
        GapItem(11, req("R6", "Kubernetes in production"), "missing"),
    ]


async def test_s3_t01_bulk_answers_mixed_order() -> None:
    """S3-T01: one message answering 9, 10 and 11 in mixed order gives three answers mapped to
    the right items."""
    fake = FakeLLM().queue(
        "parse_answers",
        parse_reply(
            answer(11, level="used", kind="skill", text="11 only locally"),
            answer(9, where="Company B", level="led", what="led 4 devs", text="9 i led 4 devs"),
            answer(
                10, where="Company B", level="production", scale="about 50k a day", text="10 yes"
            ),
        ),
    )
    batch = await parse_answers(
        "11 only locally. 9 i led 4 devs at company B. 10 yes", _items(), fake
    )
    got = {a.item_number: a for a in batch.answers}
    assert set(got) == {9, 10, 11}
    assert (
        got[10].key == "kafka" and got[11].key == "kubernetes" and got[9].key == "team leadership"
    )
    assert got[10].level == "production" and got[9].where == "Company B"
    (call,) = fake.calls_for("parse_answers")
    assert (
        "<user_message>" in call.messages[1]["content"]
        and "10: Kafka" in call.messages[1]["content"]
    )


async def test_s3_t02_unmapped_text_asks_and_stores_nothing(tmp_path, cv_fixtures) -> None:
    """S3-T02: text the parser cannot map gives a clarification question and nothing is
    stored for it."""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(42, text="I also did some Rust at home"), unmapped=["and a bit of Haskell"]
        ),
    )
    out = await call_tool(
        "record_answers", ctx, {"message": "I also did some Rust at home and a bit of Haskell"}
    )
    assert out.saved == [] and ctx.profile.answers() == []
    assert "Rust at home" in out.clarification and "Haskell" in out.clarification
    assert "Which number" in out.clarification


def test_s3_t03_one_followup_at_a_time() -> None:
    """S3-T03: level used without where gives one follow-up; two incomplete answers still give
    only one follow-up at a time."""
    a = Answer(key="kafka", requirement_text="Kafka", level="used")
    b = Answer(key="redis", requirement_text="Redis", level="production")
    first = next_followup([a])
    assert first is not None and first[1] == "where" and "Kafka" in first[2]
    only = next_followup([a, b])
    assert only is not None and only[0].key == "kafka"
    assert next_followup([a.model_copy(update={"where": "Company B"}), b])[0].key == "redis"
    assert next_followup([Answer(key="x", level="familiar")]) is None
    assert next_followup([Answer(key="x", status="no")]) is None
    assert next_followup([Answer(key="x")])[1] == "level"


async def test_s3_t06_and_t16_stored_no_is_not_asked_again(tmp_path, cv_fixtures) -> None:
    """S3-T06: a "no" is stored, and a second JD with the same requirement does not ask about
    it and shows it as not in the profile. S3-T16: a "no" to Kafka also covers "Apache Kafka"
    (R35)."""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.llm.queue("parse_answers", parse_reply(answer(12, "no", text="12 no"), answer(10, "no")))
    await call_tool("record_answers", ctx, {"message": "12 no, 10 no"})
    assert {a.key: a.status for a in ctx.profile.answers()} == {"terraform": "no", "kafka": "no"}

    second = [
        ("Apache Kafka", "must", "skill"),
        ("Terraform", "nice", "skill"),
        ("Go", "must", "skill"),
    ]
    from tests.stage3.helpers import jd_reply

    ctx.llm.respond("extract_jd", lambda m: jd_reply(second))
    # Its own text: the same post again would reuse the first reading (DECISIONS 45).
    jd = (cv_fixtures.dir / "jd_reference.txt").read_text() + "\nThis is the second post.\n"
    out = await call_tool("analyze", ctx, {"jd_text": jd})
    assert all("Kafka" not in q and "Terraform" not in q for q in out.questions)
    assert any("Go" in q for q in out.questions)
    assert sorted(out.not_in_profile) == sorted(
        [
            f"{i.number}. {i.text} (not in your profile)"
            for i in out.view.items
            if i.text in ("Apache Kafka", "Terraform")
        ]
    )


async def test_s3_t07_conflict_with_stored_no(tmp_path, cv_fixtures) -> None:
    """S3-T07: an answer contradicting a stored "no" gives a conflict question and is not
    saved."""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.profile.save_answer(Answer(key="redis", requirement_text="Redis", status="no"))
    ctx.profile.save_answer(Answer(key="kafka", requirement_text="Kafka", status="no"))
    # Kafka is still an open item only if the stored "no" is ignored; ask through a new item.
    from core.gaps import check_conflicts

    new = Answer(
        key="kafka", requirement_text="Kafka", status="yes", where="Company B", level="used"
    )
    question = check_conflicts(
        new, {a.key: a for a in ctx.profile.answers()}, ctx.profile.load_fact_bank()
    )
    assert question and "Has that changed?" in question
    ctx.llm.queue("parse_answers", parse_reply(answer(12, where="Company B", level="used")))
    out = await call_tool("record_answers", ctx, {"message": "12 yes at company B"})
    assert out.saved == ["terraform"]
    assert ctx.profile.get_answer("kafka").status == "no"


async def test_s3_t08_correction_updates_role_and_rescores(tmp_path, cv_fixtures) -> None:
    """S3-T08: "I left Company B in 2024" updates the role end date and the score is
    recomputed (the years item uses the new date)."""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    state = ctx.sessions.get()
    years = next(r for r in state.requirements if r.category == "experience_years")
    before = next(m for m in state.matches if m.requirement_id == years.id).note
    ctx.llm.queue(
        "parse_correction",
        {"is_correction": True, "role": "Company B", "field": "end", "value": "2024"},
    )
    out = await call_tool("correct_fact", ctx, {"message": "I left Company B in 2024"})
    role = next(r for r in ctx.profile.load_fact_bank().roles() if r.company == "Company B")
    assert role.end == "2024"
    after = next(m for m in state.matches if m.requirement_id == years.id).note
    assert before != after and "7.5 years" in after
    assert out.changed == 'Change "Present" to "2024"' and out.score is not None


async def test_s3_t14_partial_items_get_confirmation_question(tmp_path, cv_fixtures) -> None:
    """S3-T14: partial items get "Your CV shows X. Does that cover Y?", not a gap question."""
    ctx = make_ctx(tmp_path)
    out = await analyze_reference(ctx, cv_fixtures)
    team = next(q for q in out.questions if "Team leadership" in q)
    assert team.startswith("9. Your CV shows ") and "Does that cover Team leadership?" in team
    kafka = next(q for q in out.questions if "Kafka" in q)
    assert "Your CV shows" not in kafka


async def test_s3_t15_reference_session_scores(tmp_path, cv_fixtures) -> None:
    """S3-T15 (R25): 6.7; after Kafka (production) and the degree counted 8.0; after team
    leadership (led, company confirmed) 8.5; after Kubernetes "only locally" 9.0."""
    ctx = make_ctx(tmp_path)
    out = await analyze_reference(ctx, cv_fixtures)
    assert out.view.score == 6.7
    numbers = {i.text: i.number for i in out.view.items}
    assert (
        numbers["Team leadership"],
        numbers["Kafka"],
        numbers["Kubernetes in production"],
        numbers["Terraform"],
    ) == (9, 10, 11, 12)
    degree = numbers["BSc in Computer Science"]

    ctx.llm.queue(
        "parse_answers",
        parse_reply(
            answer(
                10,
                where="company B",
                what="order events",
                scale="about 50k a day",
                level="production",
            ),
            answer(12, "no"),
            answer(9, what="led 4 devs on the payments project", level="led"),
            count=[degree],
        ),
    )
    first = await call_tool(
        "record_answers",
        ctx,
        {"message": BULK},
    )
    assert first.score == 8.0
    assert "Team leadership" in first.followup and "Where" in first.followup

    ctx.llm.queue("parse_answers", parse_reply(answer(9, where="company B")))
    second = await call_tool("record_answers", ctx, {"message": "company B"})
    assert second.score == 8.5 and second.followup == ""

    ctx.llm.queue(
        "parse_answers", parse_reply(answer(11, kind="skill", level="used", text="only locally"))
    )
    third = await call_tool("record_answers", ctx, {"message": "11 only locally"})
    assert third.score == 9.0
    stored = {a.key: a for a in ctx.profile.answers()}
    assert stored["team leadership"].where == "company B" and stored["kubernetes"].level == "used"


async def test_s3_t19_removed_addition_reverts_item(tmp_path, cv_fixtures) -> None:
    """S3-T19: "only locally" against "Kubernetes in production" is partial; removing the
    related addition at approval reverts the item to missing."""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.llm.queue("parse_answers", parse_reply(answer(11, kind="skill", level="used")))
    await call_tool("record_answers", ctx, {"message": "11 only locally"})
    state = ctx.sessions.get()
    k8s = next(r for r in state.requirements if r.text == "Kubernetes in production")
    assert next(m for m in state.matches if m.requirement_id == k8s.id).status == "partial"
    proposal = await call_tool("propose_additions", ctx)
    (item,) = [i for i in proposal.items if i.answer_key == "kubernetes"]
    assert item.kind == "skill"
    result = await call_tool("approve_additions", ctx, {"message": f"remove {item.number}"})
    assert result.removed == [item.number]
    assert next(m for m in state.matches if m.requirement_id == k8s.id).status == "missing"
    assert result.score == 6.7


async def test_s3_t20_correction_is_proposed_and_needs_approval(tmp_path, cv_fixtures) -> None:
    """S3-T20 (R39): "I left Company B in 2024" when the CV prints "Present" becomes a
    `correction` item; it is in the approved output only if approved."""
    ctx = make_ctx(tmp_path)
    await analyze_reference(ctx, cv_fixtures)
    ctx.llm.queue(
        "parse_correction",
        {"is_correction": True, "role": "Company B", "field": "end", "value": "2024"},
    )
    await call_tool("correct_fact", ctx, {"message": "I left Company B in 2024"})
    proposal = await call_tool("propose_additions", ctx)
    (item,) = [i for i in proposal.items if i.kind == "correction"]
    assert item.old_text == "Present" and item.text == "2024" and "Company B" in item.location
    removed = await call_tool(
        "approve_additions", ctx, {"message": f"remove {item.number} and approve"}
    )
    assert all(i.kind != "correction" for i in removed.approved)

    await call_tool("propose_additions", ctx)
    kept = await call_tool("approve_additions", ctx, {"message": "approve"})
    assert [i.kind for i in kept.approved] == ["correction"]

    ctx.llm.queue(
        "parse_correction",
        {"is_correction": True, "role": "Company B", "field": "title", "value": "CTO"},
    )
    declined = await call_tool("correct_fact", ctx, {"message": "My title at Company B was CTO"})
    assert declined.declined and declined.changed == ""
