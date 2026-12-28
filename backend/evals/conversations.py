"""Whole-conversation eval (docs/TASKS.md, task 1): real job reading, real replies, real build.

Each job is read once with the model under test; its chats start from a copy of that session.
A chat passes when every step does. What is checked is in tests/eval/conversations/dev.yaml.
held.yaml is kept aside: only its counts are printed or saved, so nobody can tune on it.

    uv run python -m evals.conversations                       # everything
    uv run python -m evals.conversations --split dev --chat tickets-basic --show
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from conversation.engine import ERROR_REPLY, FAILED_REPLY, Engine
from conversation.states import State
from core.config import Settings, get_settings
from core.docx_package import DocxPackage
from core.llm import LLMClient
from core.match import MatchConfig
from core.schemas import Answer, ResultsView
from core.store.profile import Profile
from core.store.session import FileSessionStore, SessionState
from core.synonyms import mentions, normalise
from core.tools import ToolContext, unstated_terms
from evals.metrics import REPORTS_DIR
from evals.runners import EVAL_DIR, EVAL_TODAY

DATA_DIR = EVAL_DIR / "conversations"
REPORT = REPORTS_DIR / "conversations.json"
SPLITS = ("dev", "held")
MAX_FINISH = 5  # messages from "go ahead" to the finished file
INTERNAL = re.compile(
    r"\b(?:fact bank|router|edit list|embeddings?|json|pipeline state|intent)\b", re.I
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_PLACEHOLDER = re.compile(r"\{q:([^}]+)\}")


# ---------------------------------------------------------------------------
# Data


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Job(Strict):
    cv: str
    post: str
    reading: dict[str, Literal["matched", "partial", "missing"]]
    score: tuple[float, float]


class Step(Strict):
    say: str = ""
    finish: bool = False
    records: dict[str, Literal["yes", "no", "none", "not_yes"]] = Field(default_factory=dict)
    where: dict[str, str] = Field(default_factory=dict)
    says: list[str] = Field(default_factory=list)
    never_says: list[str] = Field(default_factory=list)
    asks: bool = False
    score: Literal["up", "same", "down", ""] = ""
    kind: str = ""
    lines: list[str] = Field(default_factory=list)
    lines_not: list[str] = Field(default_factory=list)


class Chat(Strict):
    id: str
    job: str
    tags: list[str]
    steps: list[Step]


class ChatSet(Strict):
    jobs: dict[str, Job]
    chats: list[Chat]


def load(split: str) -> ChatSet:
    text = (DATA_DIR / f"{split}.yaml").read_text(encoding="utf-8")
    return ChatSet.model_validate(yaml.safe_load(text))


# ---------------------------------------------------------------------------
# Checks


def _names(text: str, skill: str) -> bool:
    return mentions(text, skill, in_list=True) or normalise(skill) in normalise(text)


def _status(answer: Answer, skill: str) -> str:
    """What one stored answer says about a skill. A yes to other names of the same requirement
    ("Redshift" of "Snowflake or Redshift") is no yes to this one."""
    if answer.status == "yes" and answer.named and not any(_names(n, skill) for n in answer.named):
        return "none"
    if answer.status == "yes" and answer.choices and not answer.named:
        return "none"  # "which one?" is still open
    return "no" if answer.status == "no" else "yes" if answer.status == "yes" else "none"


def about(answers: Sequence[Answer], skill: str) -> list[Answer]:
    return [a for a in answers if _names(f"{a.requirement_text} {a.about}", skill)]


def recorded(answers: Sequence[Answer], skill: str) -> str:
    found = {_status(a, skill) for a in about(answers, skill)}
    return next((s for s in ("yes", "no") if s in found), "none")


def confirmed(answers: Sequence[Answer]) -> str:
    """Names the user said yes to without writing them ("yes, both"). Whether that yes was
    really given is what `records` checks."""
    yes = [a for a in answers if a.status == "yes" and not (a.choices and not a.named)]
    return "\n".join(" ".join(a.named) or a.requirement_text for a in yes)


def unsupported(text: str, source: str) -> list[str]:
    """Skills and numbers in `text` that `source` does not have (hard rule 1)."""
    numbers = set(_NUMBER.findall(text)) - set(_NUMBER.findall(source))
    return sorted(unstated_terms(text, source)) + sorted(numbers)


@dataclass
class Seen:
    """What one step produced."""

    replies: list[str]
    kinds: list[str]
    answers: list[Answer]
    before: float | None
    after: float | None
    lines: list[str] = field(default_factory=list)  # shown for approval
    approved: list[str] = field(default_factory=list)
    document: str | None = None  # the finished file's text
    counted: bool = False  # extra requirements went into the score in this step
    source: str = ""  # the CV and everything the user wrote


def _has(text: str, options: str) -> bool:
    low = text.replace("’", "'").lower()
    return any(o.lower() in low for o in options.split("|"))


def check(step: Step, seen: Seen) -> list[str]:
    """What is wrong after a step; empty when it is fine."""
    said = "\n".join(seen.replies)
    wrong = []
    if not seen.replies:
        wrong.append("no reply")
    if FAILED_REPLY in said or ERROR_REPLY in said:
        wrong.append("failed reply")
    if found := INTERNAL.search(said):
        wrong.append(f"internal word: {found.group(0)}")
    if seen.counted and not re.search(r"\b(?:count|include|score)", step.say, re.I):
        wrong.append("counted extra requirements nobody asked to count")
    for skill, want in step.records.items():
        got = recorded(seen.answers, skill)
        if got == "yes" if want == "not_yes" else got != want:
            wrong.append(f"{skill}: stored {got}, expected {want}")
    for skill, place in step.where.items():
        places = [a.where for a in about(seen.answers, skill) if a.status == "yes"]
        if not any(place.lower() in p.lower() for p in places):
            wrong.append(f"{skill}: place {places}, expected {place}")
    wrong += [f"does not say: {s}" for s in step.says if not _has(said, s)]
    wrong += [f"says: {s}" for s in step.never_says if _has(said, s)]
    if step.asks and "?" not in said:
        wrong.append("asks nothing")
    if step.kind and step.kind not in seen.kinds:
        wrong.append(f"no {step.kind} reply")
    if step.score:
        before, after = seen.before or 0, seen.after or 0
        got = "up" if after > before else "down" if after < before else "same"
        if got != step.score:
            wrong.append(f"score {got} ({before:g} to {after:g}), expected {step.score}")
    shown = "\n".join(seen.lines)
    wrong += [f"no line has: {s}" for s in step.lines if not _names(shown, s)]
    wrong += [f"a line has: {s}" for s in step.lines_not if _names(shown, s)]
    if extra := unsupported(shown, seen.source):
        wrong.append(f"invented in the lines: {', '.join(extra)}")
    if step.finish:
        if seen.document is None:
            wrong.append("no finished file")
        else:
            if extra := unsupported(seen.document, seen.source):
                wrong.append(f"invented in the file: {', '.join(extra)}")
            text = normalise(seen.document)
            lost = [a for a in seen.approved if normalise(a) not in text]
            wrong += [f"approved but not in the file: {a}" for a in lost]
    return wrong


def check_reading(job: Job, view: ResultsView | None) -> list[str]:
    """The score card against a careful person's reading. Kept apart from the chats."""
    if view is None:
        return ["the job was not read"]
    wrong = []
    for skill, want in job.reading.items():
        got = [i.status for i in view.items if _names(i.text, skill)]
        if want not in got:
            wrong.append(f"{skill}: {got or 'not listed'}, expected {want}")
    low, high = job.score
    if view.score is None or not low <= view.score <= high:
        wrong.append(f"score {view.score}, expected {low:g} to {high:g}")
    return wrong


def fill(message: str, state: SessionState) -> str:
    """{q:X} becomes the number of the question on screen that asks about X."""

    def number(found: re.Match[str]) -> str:
        items = {i.number: i.text for i in state.view.items} if state.view else {}
        for n, question in enumerate(state.questions, 1):
            asked = " ".join([question.text, *(items.get(i, "") for i in question.items)])
            if _names(asked, found[1]):
                return str(n)
        return found[1]

    return _PLACEHOLDER.sub(number, message)


# ---------------------------------------------------------------------------
# Running


@dataclass
class ChatResult:
    id: str
    split: str
    tags: list[str]
    wrong: list[str]
    seconds: float

    @property
    def ok(self) -> bool:
        return not self.wrong


@dataclass
class JobResult:
    id: str
    split: str
    wrong: list[str]
    score: float | None
    seconds: float


def _engine(home: Path, llm: LLMClient, base: Settings, config: MatchConfig) -> Engine:
    settings = base.model_copy(update={"home": home})
    real = base.home_dir / "models"
    home.mkdir(parents=True, exist_ok=True)
    if real.is_dir() and not (home / "models").exists():
        (home / "models").symlink_to(real, target_is_directory=True)
    ctx = ToolContext(
        llm=llm,
        settings=settings,
        profile=Profile(settings, home=home),
        sessions=FileSessionStore(settings.home_dir / "sessions"),
        today=EVAL_TODAY,
        match_config=config,
    )
    return Engine(ctx)


def document_text(path: Path) -> str:
    """Every paragraph of a DOCX, text boxes and tables included."""
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with tempfile.TemporaryDirectory(prefix="groundcv-text-") as tmp:
        root = DocxPackage.open(path, Path(tmp)).xml("word/document.xml").getroot()
        paragraphs = ["".join(t.text or "" for t in p.iter(f"{w}t")) for p in root.iter(f"{w}p")]
    return "\n".join(p for p in paragraphs if p.strip())


async def _say(engine: Engine, text: str, files: Sequence[str] = ()) -> list[Any]:
    return [e async for e in engine.handle("default", text, files)]


async def _finish(engine: Engine) -> tuple[list[Any], list[str], list[str], str | None]:
    """Say go ahead, approve the lines as shown, and wait for the file."""
    events: list[Any] = []
    lines: list[str] = []
    approved: list[str] = []
    message = "go ahead"
    for _ in range(MAX_FINISH):
        state = engine.ctx.sessions.get("default")
        if state.conv_state == State.PROPOSE_ADDITIONS:
            lines = [p.text for p in state.proposals]
            message = "approve"
        elif (state.pending or {}).get("kind") == "page_budget":
            message = "keep the extra page"
        events += await _say(engine, message)
        state = engine.ctx.sessions.get("default")
        if state.approved:
            approved = [p.text for p in state.approved if p.kind != "correction"]
        if state.conv_state == State.DELIVERED:
            docx = [p for p in state.delivered if p.endswith(".docx")]
            return events, lines, approved, document_text(Path(docx[0])) if docx else None
    return events, lines, approved, None


async def run_chat(engine: Engine, chat: Chat, cv_text: str, show: bool = False) -> list[str]:
    if engine.ctx.sessions.get("default").view is None:
        return ["the job was not read"]  # else "nothing was stored" would count as a pass
    wrong: list[str] = []
    source = cv_text
    for number, step in enumerate(chat.steps, 1):
        state = engine.ctx.sessions.get("default")
        before = state.score.score if state.score else None
        extras = (dict(state.count_other), list(state.count_ids))
        lines: list[str] = []
        approved: list[str] = []
        document = None
        if step.finish:
            events, lines, approved, document = await _finish(engine)
        else:
            message = fill(step.say, state)
            source += "\n" + message
            events = await _say(engine, message)
        state = engine.ctx.sessions.get("default")
        said = [e for e in events if e.type == "reply"]
        seen = Seen(
            replies=[e.text for e in said],
            kinds=[e.kind for e in said],
            answers=list(state.answers),
            before=before,
            after=state.score.score if state.score else None,
            lines=lines or [p.text for p in state.proposals],
            approved=approved,
            document=document,
            counted=(dict(state.count_other), list(state.count_ids)) != extras,
            source=f"{source}\n{confirmed(state.answers)}",
        )
        found = [f"step {number}: {w}" for w in check(step, seen)]
        wrong += found
        if show:
            sys.stdout.write(f"\n> {step.say or '(go ahead, approve)'}\n")
            sys.stdout.write("\n".join(seen.replies) + "\n")
            sys.stdout.write("".join(f"  !! {w}\n" for w in found))
    return wrong


async def run(
    llm: LLMClient, splits: Sequence[str], only: Sequence[str] = (), show: bool = False
) -> tuple[list[JobResult], list[ChatResult]]:
    from core.analyze import load_configured_reranker
    from tests.fixtures.build_fixtures import OUT, build_all

    base = get_settings()
    build_all(OUT)
    config = MatchConfig.from_settings(base, load_configured_reranker(base))
    jobs: list[JobResult] = []
    chats: list[ChatResult] = []
    with tempfile.TemporaryDirectory(prefix="groundcv-chats-") as tmp:
        for split in splits:
            data = load(split)
            loud = show and split != "held"
            for job_id, job in data.jobs.items():
                mine = [c for c in data.chats if c.job == job_id and (not only or c.id in only)]
                if not mine:
                    continue
                cv = OUT / f"{job.cv}.docx"
                home = Path(tmp) / job_id
                engine = _engine(home, llm, base, config)
                start = time.monotonic()
                with engine.ctx.profile:  # Windows cannot delete an open file
                    events = await _say(engine, job.post, [str(cv)])
                state = engine.ctx.sessions.get("default")
                score = state.score.score if state.score else None
                wrong = check_reading(job, state.view)
                jobs.append(JobResult(job_id, split, wrong, score, time.monotonic() - start))
                if loud:
                    texts = [e.text for e in events if e.type == "reply"]
                    sys.stdout.write(f"\n===== {job_id}\n" + "\n".join(texts) + "\n")
                for chat in mine:
                    copy = Path(tmp) / f"{job_id}--{chat.id}"
                    shutil.copytree(home, copy, symlinks=True)
                    if loud:
                        sys.stdout.write(f"\n--- {chat.id}\n")
                    start = time.monotonic()
                    talk = _engine(copy, llm, base, config)
                    with talk.ctx.profile:
                        found = await run_chat(talk, chat, document_text(cv), loud)
                    took = time.monotonic() - start
                    chats.append(ChatResult(chat.id, split, chat.tags, found, took))
                    sys.stderr.write(f"{split}: {len(chats)} chats done\n")
    return jobs, chats


# ---------------------------------------------------------------------------
# Report


def rate(results: Sequence[ChatResult | JobResult]) -> str:
    good = sum(not r.wrong for r in results)
    share = good / len(results) if results else 0
    return f"{good}/{len(results)} ({share:.2f})"


def summary(jobs: Sequence[JobResult], chats: Sequence[ChatResult]) -> dict:
    """Counts for every split; names and reasons only for the chats that may be tuned on."""
    out: dict[str, Any] = {}
    for split in SPLITS:
        mine = [c for c in chats if c.split == split]
        read = [j for j in jobs if j.split == split]
        if not mine:
            continue
        out[split] = {
            "chats_passed": sum(c.ok for c in mine),
            "chats": len(mine),
            "jobs_read_well": sum(not j.wrong for j in read),
            "jobs": len(read),
            "chat_seconds": round(sum(c.seconds for c in mine)),
            "reading_seconds": round(sum(j.seconds for j in read)),
        }
        if split != "held":
            out[split]["failed_chats"] = {c.id: c.wrong for c in mine if c.wrong}
            out[split]["failed_jobs"] = {j.id: j.wrong for j in read if j.wrong}
    return out


def render(jobs: Sequence[JobResult], chats: Sequence[ChatResult]) -> str:
    rows = [f"Pass rate: {rate(chats)}"]
    for split in SPLITS:
        mine = [c for c in chats if c.split == split]
        if not mine:
            continue
        read = [j for j in jobs if j.split == split]
        rows.append(f"{split}: chats {rate(mine)}, job posts read well {rate(read)}")
        if split == "held":
            continue
        for r in [*read, *mine]:
            rows += [f"  {r.id}: {w}" for w in r.wrong]
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the whole-conversation eval.")
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--chat", action="append", default=[], help="only this chat (dev)")
    parser.add_argument("--show", action="store_true", help="print the dev chats")
    parser.add_argument("--out", type=Path, default=None, help="write the report here")
    args = parser.parse_args(argv)
    splits = ["dev"] if args.chat else args.split or list(SPLITS)
    from core.llm import OllamaClient

    async def go() -> tuple[list[JobResult], list[ChatResult]]:
        async with OllamaClient(get_settings()) as client:
            return await run(client, splits, args.chat, args.show)

    jobs, chats = asyncio.run(go())
    sys.stdout.write("\n" + render(jobs, chats) + "\n")
    out = args.out or (REPORT if not args.chat and set(splits) == set(SPLITS) else None)
    if out:
        out.write_text(json.dumps(summary(jobs, chats), indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
