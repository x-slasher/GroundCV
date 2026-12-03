"""S3-T11, T12, T13, T17, T18: profile store, tools, embedding cache."""

from __future__ import annotations

import sqlite3

import pytest

from core.config import Settings
from core.llm_fake import FakeLLM
from core.retrieval.dense import DenseIndex, EmbeddingCache
from core.schemas import Answer, Fact, FactBank, Region
from core.store.profile import Profile
from core.store.session import MemorySessionStore
from core.tools import REGISTRY, PreconditionFailed, ToolContext, call_tool, schemas


def _bank(*texts: str) -> FactBank:
    return FactBank(
        facts=[Fact(id=f"F{i:03d}", kind="bullet", text=t) for i, t in enumerate(texts, 1)]
    )


def test_s3_t11_profile_survives_restart(tmp_path) -> None:
    """S3-T11: a new connection reads the same data."""
    home = tmp_path / "home"
    with Profile(Settings(), home=home) as profile:
        profile.save_fact_bank(_bank("Built APIs."))
        profile.save_answer(Answer(key="kafka", status="no", requirement_text="Kafka"))
        profile.update_count_other({"degree": True})
        assert profile.version == 1
    with Profile(Settings(), home=home) as again:
        assert again.load_fact_bank().facts[0].text == "Built APIs."
        assert again.get_answer("kafka").status == "no"
        assert again.count_other() == {"degree": True}
        again.update_count_other({"years": False})
        assert again.count_other() == {"degree": True, "years": False}  # last choice per category


def test_s3_t12_replace_fact_bank_keeps_answers(tmp_path) -> None:
    """S3-T12: replace_fact_bank replaces facts, keeps answers, returns conflicts."""
    with Profile(Settings(), home=tmp_path / "home") as profile:
        role = Fact(id="F001", kind="role", text="Engineer, Company B", company="Company B")
        profile.save_fact_bank(FactBank(facts=[role]))
        profile.save_answer(
            Answer(key="kafka", requirement_text="Kafka", where="Company B", level="production")
        )
        profile.save_answer(Answer(key="redis", requirement_text="Redis", status="no"))
        new = FactBank(
            facts=[
                Fact(id="F001", kind="role", text="Engineer, Company C", company="Company C"),
                Fact(id="F002", kind="skill", text="Redis"),
            ]
        )
        conflicts = profile.replace_fact_bank(new)
        stored = profile.load_fact_bank()
        assert [f for f in stored.facts if f.source == "cv"] == new.facts
        assert [f.answer_key for f in stored.facts if f.source == "user_answer"] == ["kafka"]
        assert {a.key for a in profile.answers()} == {"kafka", "redis"}
        reasons = {a.key: why for a, why in conflicts}
        assert "Company B" in reasons["kafka"] and "Redis" in reasons["redis"]


def test_s3_t13_forget_and_delete_profile(tmp_path, cv_fixtures) -> None:
    """S3-T13: forget("Kafka") removes the answer and facts derived from it; delete_profile
    leaves no rows, no file contents, no stored base CV or region map (R61)."""
    from core.keys import skill_key

    home = tmp_path / "home"
    with Profile(Settings(), home=home) as profile:
        derived = Fact(
            id="F900",
            kind="bullet",
            text="Processed events on Kafka.",
            source="user_answer",
            answer_key="kafka",
        )
        profile.save_fact_bank(FactBank(facts=[*_bank("Built APIs.").facts, derived]))
        profile.save_answer(Answer(key=skill_key("Apache Kafka"), level="used", where="B"))
        profile.save_answer(Answer(key="redis", status="no"))
        kafka = Answer(
            key="kafka",
            requirement_text="Kafka",
            level="used",
            where="Company B",
            what="order events",
        )
        profile.save_answer(kafka)
        assert any(
            f.answer_key == "kafka" and f.source == "user_answer"
            for f in profile.load_fact_bank().facts
        )
        assert profile.forget(skill_key("Kafka"))
        assert profile.get_answer("kafka") is None and profile.get_answer("redis") is not None
        assert [f.id for f in profile.load_fact_bank().facts] == ["F001"]

        region = Region(
            address="body/p[0]",
            part="word/document.xml",
            region="body",
            section="contact",
            text="x",
        )
        profile.save_base_cv(cv_fixtures.path("cv_single_column"), [region], [])
        profile.put_embeddings("m", {"Built APIs.": [0.1, 0.2]})
        profile.set_setting("count_other", {"degree": True})
        assert profile.load_base_cv() is not None
        profile.delete_profile()
        assert profile.load_base_cv() is None and not profile.files.exists()
    conn = sqlite3.connect(home / "profile.db")
    for table in ("fact_bank", "answers", "settings", "embeddings"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    conn.close()
    raw = (home / "profile.db").read_bytes()
    assert b"Built APIs" not in raw and b"redis" not in raw


async def test_s3_t17_tool_schemas_and_preconditions(tmp_path) -> None:
    """S3-T17: every tool exposes valid JSON schemas; approve_additions before
    propose_additions raises PreconditionFailed with a readable reason."""
    expected = {
        "analyze",
        "record_answers",
        "correct_fact",
        "propose_additions",
        "approve_additions",
        "profile_view",
        "forget",
        "delete_profile",
    }
    assert expected <= set(REGISTRY)
    for name, schema in schemas().items():
        for side in ("input", "output"):
            assert schema[side]["type"] == "object", (name, side)
            assert "properties" in schema[side] or schema[side].get("title")
    ctx = ToolContext(
        llm=FakeLLM(),
        settings=Settings(),
        profile=Profile(Settings(), home=tmp_path / "h"),
        sessions=MemorySessionStore(),
    )
    with pytest.raises(PreconditionFailed) as info:
        await call_tool("approve_additions", ctx, {"message": "approve"})
    assert "no proposed lines" in info.value.reason
    with pytest.raises(PreconditionFailed, match="job post"):
        await call_tool("propose_additions", ctx)


async def test_s3_t18_embedding_cache(tmp_path) -> None:
    """S3-T18: a second analysis of the same profile makes zero embedding calls; changing one
    fact re-embeds only that fact; changing the embedding model re-embeds all."""
    profile = Profile(Settings(), home=tmp_path / "home")
    bank = _bank("Built APIs in Python.", "Ran Kafka in production.", "Mentored two developers.")
    fake = FakeLLM()
    first = EmbeddingCache(store=profile, model="embed-a")
    await DenseIndex(bank.facts, first).build(fake)
    assert sum(len(c) for c in fake.embed_calls) == 3

    fake.embed_calls.clear()
    second = EmbeddingCache(store=profile, model="embed-a")  # a later analysis, new process
    await DenseIndex(bank.facts, second).build(fake)
    assert fake.embed_calls == []

    changed = bank.model_copy(deep=True)
    changed.facts[1].text = "Ran Kafka in production at 50k events a day."
    await DenseIndex(changed.facts, EmbeddingCache(store=profile, model="embed-a")).build(fake)
    assert fake.embed_calls == [["Ran Kafka in production at 50k events a day."]]

    fake.embed_calls.clear()
    await DenseIndex(bank.facts, EmbeddingCache(store=profile, model="embed-b")).build(fake)
    assert sum(len(c) for c in fake.embed_calls) == 3

    # Requirement (job) texts are never written to the profile (hard rule 6).
    cache = EmbeddingCache(store=profile, model="embed-a")
    index = await DenseIndex(bank.facts, cache).build(fake)
    await index.rank(fake, "Kafka in production")
    rows = profile.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    assert rows == 7  # 3 + 1 changed for embed-a, 3 for embed-b
    profile.close()
