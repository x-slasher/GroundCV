"""Stage 5 helpers: an engine with a scripted model and a keyword router."""

from __future__ import annotations

import re
from pathlib import Path

from conversation.engine import Engine, Event
from core.config import Settings
from core.match import MatchConfig
from core.store.profile import Profile
from core.store.session import FileSessionStore
from core.tools import ToolContext
from tests.stage3.helpers import TODAY, scripted


def _user(messages) -> str:
    content = messages[-1]["content"]
    return content.split("<user_message>\n", 1)[1].split("\n</user_message>", 1)[0]


def keyword_route(messages) -> dict:
    """Stand-in for the routing model: keywords to intents; answers and a correction split."""
    text = _user(messages)
    low = text.lower()
    intents = []

    def add(intent, part=text, option="", items=()):
        intents.append({"intent": intent, "text": part, "items": list(items), "option": option})

    correction = re.search(r"(I left .*)$", text)
    if re.search(r"\b(must have|requirements|nice to have)\b", low):
        add("new_jd")
    elif correction:
        before = text[: correction.start()].strip(" .,")
        if before:
            add("answer", before)
        add("correct_fact", correction.group(1))
    elif "title" in low:
        add("title_change")
    elif low.startswith(("approve", "looks good", "go ahead", "ok, approve")):
        add("approve")
    elif re.search(r"\b(drop|remove) bullet \d+", low) or low.startswith("change "):
        add("edit_request")
    elif "cover letter" in low:
        add("cover_letter")
    elif re.search(r"\bemail\b", low):
        add("email")
    elif "what do you know" in low:
        add("profile_view")
    elif low.startswith("forget "):
        add("forget", option=text[7:].strip(" ?."))
    elif "delete my profile" in low:
        add("delete_profile")
    elif low in ("yes", "no", "yes, delete"):
        add("confirm", option="yes" if low.startswith("yes") else "no")
    elif low.startswith(("keep", "remove ")):
        add("choose_option", option=low)
    elif "interview" in low:
        add("question")
    elif "weather" in low:
        add("off_topic")
    elif low in ("pdf", "docx", "both"):
        add("choose_format", option=low)
    elif low.startswith("acme"):
        add("answer")
    else:
        add("answer")
    return {"intents": intents}


def make_engine(tmp_path: Path, fake=None) -> Engine:
    fake = fake or scripted()
    fake.respond("route", keyword_route)
    fake.respond(
        "reply",
        lambda m: {"text": m[-1]["content"].split("<facts>\n", 1)[1].split("\n</facts>")[0]},
    )
    fake.respond("verify_line", lambda m: {"supported": True})
    fake.respond(
        "rewrite_summary",
        lambda m: {
            "text": m[-1]["content"].split("<summary>\n", 1)[1].split("\n</summary>")[0],
            "fact_ids": [],
        },
    )
    fake.respond(
        "draft_addition", lambda m: {"text": "Processed order events on Kafka, about 50k a day."}
    )
    settings = Settings()
    ctx = ToolContext(
        llm=fake,
        settings=settings,
        profile=Profile(settings, home=tmp_path / "home"),
        sessions=FileSessionStore(settings.home_dir / "sessions"),
        today=TODAY,
        match_config=MatchConfig(),
    )
    return Engine(ctx)


async def say(
    engine: Engine, message: str, attachments=(), session: str = "default"
) -> list[Event]:
    return [e async for e in engine.handle(session, message, attachments)]


def replies(events: list[Event]) -> list[str]:
    return [e.text for e in events if e.type == "reply"]


def state_of(engine: Engine, session: str = "default"):
    return engine.ctx.sessions.get(session)
