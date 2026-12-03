"""Stage 4 helpers: a build job for a fixture CV with a scripted model."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from core.build import BuildInput
from core.config import Settings
from core.extract import extract_facts
from core.ingest.pipeline import ingest
from core.llm_fake import FakeLLM
from core.schemas import Answer, Match, ProposedAddition
from tests.stage2.helpers import fake_extractor, req

TODAY = date(2026, 11, 1)


def build_llm(supported: bool = True) -> FakeLLM:
    fake = FakeLLM()
    fake.respond("verify_line", lambda m: {"supported": supported})
    fake.respond(
        "rewrite_summary",
        lambda m: {
            "text": m[-1]["content"].split("<summary>\n", 1)[1].split("\n</summary>")[0],
            "fact_ids": [],
        },
    )
    return fake


async def job_for(cv_fixtures, tmp_path: Path, name: str, *, insert: bool = True) -> BuildInput:
    """A build job: one requirement matched by the first bullet, one approved new bullet after
    the last bullet of the first role (if the CV has one), the JD company "Example Freight"."""
    result = ingest(cv_fixtures.path(name), tmp_path / f"in_{name}")
    bank = await extract_facts(result.region_map, fake_extractor(), Settings(), TODAY)
    bullets = [b for b in bank.by_kind("bullet") if b.address]
    requirements = [req("R1", "Python"), req("R2", "Kafka")]
    matches = [
        Match(requirement_id="R1", status="matched", fact_ids=[bullets[0].id] if bullets else []),
        Match(requirement_id="R2", status="matched", method="answer"),
    ]
    answers = [
        Answer(
            key="kafka",
            requirement_text="Kafka",
            level="used",
            where="the first role",
            what="order events",
            scale="about 50k a day",
        )
    ]
    approved = []
    roles = bank.roles()
    if insert and roles and bank.bullets_for(roles[0].id):
        last = bank.bullets_for(roles[0].id)[-1]
        approved.append(
            ProposedAddition(
                number=1,
                kind="bullet",
                location="first role, new bullet",
                text="Used Kafka for order events, about 50k a day.",
                answer_key="kafka",
                target_address=last.address,
                role_id=roles[0].id,
                approved=True,
            )
        )
    return BuildInput(
        baseline=result.baseline,
        original_name=f"{name}.docx",
        bank=bank,
        requirements=requirements,
        matches=matches,
        approved=approved,
        answers=answers,
        company="Example Freight",
    )
