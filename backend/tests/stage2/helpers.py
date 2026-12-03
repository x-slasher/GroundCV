"""Helpers shared by the Stage 2 tests: scripted model replies and small fact banks."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from core.llm_fake import FakeLLM
from core.schemas import Fact, FactBank, Requirement

ROLE_LINE = re.compile(
    r"^(?P<title>[^,]+),\s*(?P<company>[^,]+),\s*(?P<start>[A-Za-z]{3,9} \d{4}|\d{4})\s+to\s+"
    r"(?P<end>[A-Za-z]{3,9} \d{4}|\d{4}|Present)$"
)


def _tag(content: str, name: str) -> str:
    match = re.search(rf"<{name}>\n(.*?)\n</{name}>", content, re.S)
    return match.group(1) if match else ""


def cv_lines(messages: list[dict]) -> tuple[str, list[tuple[str, str]]]:
    """(section, [(address, text)]) from an extract_cv call."""
    content = messages[-1]["content"]
    lines = []
    for line in _tag(content, "cv_text").splitlines():
        address, _, text = line.partition(" | ")
        lines.append((address, text))
    return _tag(content, "section"), lines


def extract_responder(messages: list[dict]) -> dict:
    """A well-behaved model: role lines parsed by pattern, everything else described plainly."""
    section, lines = cv_lines(messages)
    facts = []
    for address, text in lines:
        item: dict[str, Any] = {"address": address, "kind": "other"}
        if section == "experience":
            match = ROLE_LINE.match(text)
            item["kind"] = "role" if match else "bullet"
            if match:
                item.update(match.groupdict())
        elif section == "education":
            parts = [p.strip() for p in text.split(",")]
            item.update(
                kind="education", degree=parts[0], institute=parts[1] if len(parts) > 1 else ""
            )
            item["year"] = parts[-1] if parts[-1].isdigit() else ""
        elif section == "skills":
            item.update(kind="skill", name=text)
        facts.append(item)
    return {"facts": facts}


def fake_extractor(**kwargs: Any) -> FakeLLM:
    fake = FakeLLM(**kwargs)
    fake.respond("extract_cv", extract_responder)
    return fake


class RecordingFake(FakeLLM):
    """FakeLLM that also keeps every reply in call order (for writing CLI scripts)."""

    def __init__(self) -> None:
        super().__init__()
        self.replies: list[tuple[str, Any]] = []

    async def chat(self, prompt_name, messages, schema=None, temperature=0.1, **kwargs):  # type: ignore[override]
        result = await super().chat(prompt_name, messages, schema, temperature, **kwargs)
        stored = result.model_dump(mode="json") if isinstance(result, BaseModel) else result
        self.replies.append((prompt_name, stored))
        return result


def fact(fid: str, kind: str, text: str, **fields: Any) -> Fact:
    return Fact(id=fid, kind=kind, text=text, address=f"body/p[{int(fid[1:])}]", **fields)


def bank(*facts: Fact) -> FactBank:
    return FactBank(facts=list(facts))


def req(rid: str, text: str, type_: str = "must", category: str = "skill") -> Requirement:
    from core.keys import requirement_key

    r = Requirement(id=rid, text=text, type=type_, category=category)
    r.key = requirement_key(r)
    return r


def jd_words(n: int, prefix: str = "") -> str:
    """Plain English filler of `n` words for JD length checks."""
    base = [
        "We",
        "are",
        "looking",
        "for",
        "a",
        "backend",
        "engineer",
        "to",
        "join",
        "our",
        "team",
        "and",
        "work",
        "with",
        "you",
        "on",
        "the",
        "systems",
        "that",
        "our",
        "customers",
        "use",
        "every",
        "day",
        "in",
        "the",
        "office",
        "and",
        "at",
        "home",
    ]
    words = (prefix.split() + base * (n // len(base) + 2))[:n]
    return " ".join(words)
