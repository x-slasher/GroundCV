"""Stage 3 test helpers: the reference session (R25) through the tools with a scripted model."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from core.config import Settings
from core.llm_fake import FakeLLM
from core.match import MatchConfig
from core.store.profile import Profile
from core.store.session import MemorySessionStore
from core.tools import ToolContext, call_tool
from tests.stage2.helpers import extract_responder

TODAY = date(2026, 11, 1)

R25 = [
    ("Python", "must", "skill"),
    ("PostgreSQL", "must", "skill"),
    ("REST API design", "must", "skill"),
    ("Kafka", "must", "skill"),
    ("Team leadership", "must", "soft"),
    ("Kubernetes in production", "must", "skill"),
    ("BSc in Computer Science", "must", "education"),
    ("5+ years of backend development", "must", "experience_years"),
    ("Docker", "nice", "skill"),
    ("CI/CD", "nice", "skill"),
    ("AWS", "nice", "skill"),
    ("Redis", "nice", "skill"),
    ("Microservices", "nice", "skill"),
    ("Terraform", "nice", "skill"),
]


def jd_reply(items=R25) -> dict:
    return {"requirements": [{"text": t, "type": ty, "category": c} for t, ty, c in items]}


def judge_responder(messages: list[dict]) -> dict:
    """Team leadership is partial (mentoring), the degree is matched, the rest missing."""
    content = messages[-1]["content"]
    block = content.split("<requirements>\n", 1)[1].split("\n</requirements>", 1)[0]
    cands = content.split("<cv_text>\n", 1)[1]
    results = []
    for line in block.splitlines():
        rid, _, rest = line.partition(" ")
        text = rest.split(": ", 1)[1]
        own = cands.split(f"Candidates for {rid}:\n", 1)[1].split("Candidates for", 1)[0]
        ids = dict(re.findall(r"^(F\d+): (.*)$", own, re.M))
        status, fact_ids, note = "missing", [], ""
        if text == "Team leadership":
            fact_ids = [f for f, t in ids.items() if "Mentored" in t]
            status, note = "partial", "Your CV shows mentoring, not leading a team."
        elif text.startswith("BSc"):
            fact_ids = [f for f, t in ids.items() if "BSc" in t]
            status = "matched"
        results.append(
            {"requirement_id": rid, "status": status, "fact_ids": fact_ids, "note": note}
        )
    return {"results": results}


def scripted(**extra) -> FakeLLM:
    fake = FakeLLM()
    fake.respond("extract_cv", extract_responder)
    fake.respond("jd_check", lambda m: {"multiple": False, "titles": ["Senior Backend Engineer"]})
    fake.respond("extract_jd", lambda m: jd_reply())
    fake.respond("match_judge", judge_responder)
    fake.respond("score_reason", lambda m: {"reason": "Strong backend match, missing streaming."})
    return fake


def make_ctx(tmp_path: Path, fake: FakeLLM | None = None) -> ToolContext:
    settings = Settings()
    return ToolContext(
        llm=fake or scripted(),
        settings=settings,
        profile=Profile(settings, home=tmp_path / "home"),
        sessions=MemorySessionStore(),
        today=TODAY,
        match_config=MatchConfig(),  # no reranker in fast tests
    )


async def analyze_reference(ctx: ToolContext, fixtures, cv: bool = True):
    jd = (fixtures.dir / "jd_reference.txt").read_text()
    payload = {"jd_text": jd}
    if cv:
        payload["cv_path"] = str(fixtures.path("cv_reference"))
    return await call_tool("analyze", ctx, payload)


def answer(item: int, status: str = "yes", **fields) -> dict:
    base = {
        "item": item,
        "status": status,
        "kind": "work",
        "where": "",
        "what": "",
        "scale": "",
        "when": "",
        "level": "",
        "text": fields.pop("text", f"{item} {status}"),
    }
    return base | fields


def parse_reply(*answers, unmapped=(), count=(), count_all=False) -> dict:
    return {
        "answers": list(answers),
        "unmapped": list(unmapped),
        "count": list(count),
        "count_all": count_all,
    }
