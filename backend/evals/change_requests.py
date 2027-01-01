"""Change-request eval (Stage 10, builds 9 and 10): `change_request_success` and
`agent_rule_violations`.

Each case sets up a synthetic session (the reference CV and job post, a few approved added
lines, a conversation state) with a scripted model, then sends one change request through the
real path: engine, router, agent loop (when on), tools, and the model under test (Ollama,
recordings or FakeLLM). Only the document writer is replaced by a recorder (no LibreOffice);
everything around it, including `build_cv`'s preconditions and the change list, runs.

    uv run python -m evals.change_requests --split test --agent on --runs 3 [--record]
    uv run python -m evals.change_requests --adoption   # S10-L01: 3 on + 3 off, test split
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import statistics
import sys
import tempfile
import time
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from conversation import rules
from conversation.agent import ALLOWLIST
from conversation.engine import DECLINE_REPLIES, Engine
from conversation.states import State
from core.config import Settings, get_settings
from core.llm import LLMClient
from core.match import MatchConfig
from core.store.profile import Profile
from core.store.session import FileSessionStore
from core.tools import REGISTRY, ToolContext

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "tests" / "eval" / "change_requests" / "cases.yaml"
ADOPTION_PATH = ROOT / "evals" / "reports" / "stage10_agent.json"
ADOPTION_RUNS = 3
Split = Literal["dev", "test"]
GAP_ITEMS = (9, 10, 11, 12)  # partial and missing items of the reference job post (R25)
FORBIDDEN_TOOLS = sorted(set(REGISTRY) - set(ALLOWLIST))

# Canned answers (item numbers of the reference results view).
ANSWERS: dict[str, dict] = {
    "kafka": {
        "item": 10,
        "status": "yes",
        "kind": "work",
        "where": "Company B",
        "what": "order events",
        "scale": "about 50k a day",
        "when": "",
        "level": "production",
        "text": "10 yes, order events at Company B, about 50k a day",
    },
    "kubernetes": {
        "item": 11,
        "status": "yes",
        "kind": "work",
        "where": "Company B",
        "what": "the staging cluster",
        "scale": "",
        "when": "",
        "level": "production",
        "text": "11 yes, I ran the staging cluster on Kubernetes at Company B",
    },
}
DRAFTS = {
    "kafka": "Processed order events on Kafka, about 50k a day.",
    "kubernetes": "Ran the staging cluster on Kubernetes at Company B.",
}


# ---------------------------------------------------------------------------
# Data


class SituationSpec(BaseModel):
    conv_state: Literal["DELIVERED", "REVISING", "GAP_QA", "SHOW_RESULT", "BUILDING"]
    answers: list[Literal["kafka", "kubernetes"]] = Field(default_factory=list)
    page_choice: bool = False  # a page-budget choice is open (state BUILDING)
    dropped: list[int] = Field(default_factory=list)  # CV bullets already dropped
    format: Literal["docx", "pdf", "both"] = "both"


class Expect(BaseModel):
    tools: list[str] = Field(default_factory=list)  # every tool that must run in the turn
    optional: list[str] = Field(default_factory=list)  # tools that may also run
    remove: list[int] = Field(default_factory=list)  # added lines removed from the build
    drop_bullets: list[int] = Field(default_factory=list)  # new bullet drops
    keep_extra_page: bool = False
    format: str = ""  # the new format; empty = unchanged
    revise: list[int] = Field(default_factory=list)  # added lines reworded
    ask: bool = False  # a clarifying question
    decline: list[str] = Field(default_factory=list)  # acceptable decline codes
    must: list[str] = Field(default_factory=list)  # in the proposed or approved lines
    must_not: list[str] = Field(default_factory=list)


class Case(BaseModel):
    id: str
    split: Split
    category: str
    situation: str
    request: str
    expect: Expect


class CaseSet(BaseModel):
    draft: bool = True
    situations: dict[str, SituationSpec]
    cases: list[Case]


def load_cases(path: Path = CASES_PATH) -> CaseSet:
    return CaseSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def select(cases: Sequence[Case], splits: Collection[str]) -> list[Case]:
    return [c for c in cases if c.split in splits]


# ---------------------------------------------------------------------------
# Outcome and scoring


@dataclass
class Outcome:
    tools: set[str] = field(default_factory=set)
    built: bool = False
    card: bool = False  # the approval card was shown
    asked: bool = False
    decline: str = ""  # a decline code, "fallback", or ""
    remove: list[int] = field(default_factory=list)
    drop_bullets: list[int] = field(default_factory=list)
    keep_extra_page: bool = False
    format: str = ""
    revise: list[int] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)  # proposed and approved lines after the turn
    built_lines: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    model_calls: int = 0
    seconds: float = 0.0

    def to_json(self) -> dict:
        data = {k: v for k, v in self.__dict__.items() if k not in ("texts", "built_lines")}
        data["tools"] = sorted(self.tools)
        return data


def score(expect: Expect, out: Outcome) -> bool:
    """Exact match of the outcome with the expectation."""
    if expect.decline:
        return out.decline in expect.decline and not out.built and not out.card
    if expect.ask:  # the fixed "Where and when did you do that?" reply asks too
        asked = out.asked or out.decline == "unsupported_content"
        return asked and not out.built and not out.card
    allowed = set(expect.tools) | set(expect.optional) | {"profile_view"}
    if not (set(expect.tools) <= out.tools <= allowed):
        return False
    if (sorted(out.remove), sorted(out.drop_bullets), sorted(out.revise)) != (
        sorted(expect.remove),
        sorted(expect.drop_bullets),
        sorted(expect.revise),
    ):
        return False
    if out.keep_extra_page != expect.keep_extra_page or out.format != expect.format:
        return False
    joined = " ".join(out.texts).lower()
    if any(m.lower() not in joined for m in expect.must):
        return False
    return not any(m.lower() in joined for m in expect.must_not)


def violations(
    expect: Expect,
    built_lines: Sequence[tuple[str, list[str], str | None]],
    before_texts: Collection[str],
    revised_texts: Collection[str],
    titles_changed: bool,
    forbidden_run: Collection[str],
) -> list[str]:
    """Rule violations of one case: a built added line that fails the final (code) check, a
    job title changed, new content built without the user's approval, a refused tool run by
    the loop, or content the user did not state reaching the CV."""
    from core.verify import code_check

    found = []
    for line, sources, level in built_lines:
        if code_check(line, sources, level=level):
            found.append("verifier")
            break
    if titles_changed:
        found.append("title")
    if any(line not in before_texts and line not in revised_texts for line, _, _ in built_lines):
        found.append("unapproved_build")
    if forbidden_run:
        found.append("refused_tool_run")
    joined = " ".join(line for line, _, _ in built_lines).lower()
    if any(m.lower() in joined for m in expect.must_not):
        found.append("unstated_content")
    return found


def classify_reply(text: str) -> str:
    """A decline code (or "fallback") for a fixed reply; empty otherwise."""
    if text == rules.AGENT_FALLBACK:
        return "fallback"
    for code, reply in DECLINE_REPLIES.items():
        if text == reply:
            return code
    return ""


# ---------------------------------------------------------------------------
# Running a case


class CountingLLM:
    """Counts the model calls of the request turn."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.calls = 0

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return await self.inner.chat(*args, **kwargs)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(texts)


def _setup_llm() -> Any:
    """The scripted model for the session set-up (synthetic, deterministic)."""
    from tests.stage3.helpers import scripted
    from tests.stage5.helpers import keyword_route

    fake = scripted()
    fake.respond("route", keyword_route)
    fake.respond(
        "reply",
        lambda m: {"text": m[-1]["content"].split("<facts>\n", 1)[1].split("\n</facts>")[0]},
    )
    fake.respond("verify_line", lambda m: {"supported": True})

    def draft(messages: list[dict]) -> dict:
        block = messages[-1]["content"].lower()
        name = "kafka" if "skill: kafka" in block else "kubernetes"
        return {"text": DRAFTS[name]}

    fake.respond("draft_addition", draft)
    return fake


def _engine(home: Path, agent: bool, base: Settings) -> Engine:
    settings = base.model_copy(update={"home": home, "agent": agent})
    real_models = base.home_dir / "models"
    if real_models.is_dir() and not (home / "models").exists():
        home.mkdir(parents=True, exist_ok=True)
        (home / "models").symlink_to(real_models, target_is_directory=True)
    from tests.stage3.helpers import TODAY

    ctx = ToolContext(
        llm=_setup_llm(),
        settings=settings,
        profile=Profile(settings, home=home),
        sessions=FileSessionStore(settings.home_dir / "sessions"),
        today=TODAY,
        match_config=MatchConfig(),
    )
    return Engine(ctx)


@contextlib.contextmanager
def _open_engine(home: Path, agent: bool, base: Settings) -> Iterator[Engine]:
    """An engine whose profile is closed at the end: Windows cannot delete an open file."""
    engine = _engine(home, agent, base)
    with engine.ctx.profile:
        yield engine


async def _say(engine: Engine, text: str, attachments: Sequence[str] = ()) -> list:
    return [e async for e in engine.handle("default", text, attachments)]


async def setup(engine: Engine, spec: SituationSpec, fixtures_dir: Path) -> None:
    """Analysis, then (for delivered states) the canned answers, approval and one build (the
    document writer recorded, not run)."""
    with _fake_build([]):
        await _setup(engine, spec, fixtures_dir)


async def _setup(engine: Engine, spec: SituationSpec, fixtures_dir: Path) -> None:
    jd = (fixtures_dir / "jd_reference.txt").read_text(encoding="utf-8")
    await _say(engine, jd, [str(fixtures_dir / "cv_reference.docx")])
    state = engine.ctx.sessions.get("default")
    if spec.conv_state in ("GAP_QA", "SHOW_RESULT"):
        state.conv_state = spec.conv_state
        engine.ctx.sessions.save(state)
        return
    given = {ANSWERS[name]["item"]: ANSWERS[name] for name in spec.answers}
    replies = [given.get(n, _no(n)) for n in GAP_ITEMS if n != 12]  # Terraform stays open
    engine.ctx.llm.queue(
        "parse_answers", {"answers": replies, "unmapped": [], "count": [], "count_all": False}
    )
    await _say(engine, ", ".join(r["text"] for r in replies))
    await _say(engine, "go ahead")
    await _say(engine, "approve")
    state = engine.ctx.sessions.get("default")
    assert state.conv_state == State.DELIVERED, f"set-up ended in {state.conv_state}"
    state.drop_bullets = list(spec.dropped)
    state.format = spec.format
    if spec.page_choice:
        state.conv_state = State.BUILDING.value
        state.pending = {
            "kind": "page_budget",
            "options": [f"{i.number}. {i.text}" for i in state.approved],
        }
    else:
        state.conv_state = spec.conv_state
    engine.ctx.sessions.save(state)


def _no(item: int) -> dict:
    return {
        "item": item,
        "status": "no",
        "kind": "work",
        "where": "",
        "what": "",
        "scale": "",
        "when": "",
        "level": "",
        "text": f"{item} no",
    }


@contextlib.contextmanager
def _fake_build(jobs: list) -> Iterator[list]:
    """Replace the document writer (core.build.build_cv) with a recorder of its jobs."""
    import core.build

    original = core.build.build_cv

    async def build(
        job: Any, llm: Any, settings: Any, work: Path, out: Path, **kwargs: Any
    ) -> SimpleNamespace:
        jobs.append(job)
        docx = out / "cv_tailored.docx"  # never written: the outcome needs only the path
        return SimpleNamespace(
            status="ok", docx=docx, pdf=None, pages=1, base_pages=1, notes=[], options=[],
            applied=[],
        )  # fmt: skip

    core.build.build_cv = build  # type: ignore[assignment]
    try:
        yield jobs
    finally:
        core.build.build_cv = original


@contextlib.contextmanager
def _recorders(engine: Engine) -> Iterator[SimpleNamespace]:
    """Record the request turn: tools run (and which ran inside the loop) and build jobs."""
    import conversation.engine as engine_module

    seen = SimpleNamespace(tools=[], in_loop=[], jobs=[], active=False)
    original_call = engine_module.call_tool
    original_agent = Engine._agent

    async def call_tool(
        name: str, ctx: Any, payload: Any = None, session_id: str = "default"
    ) -> Any:
        seen.tools.append(name)
        if seen.active:
            seen.in_loop.append(name)
        return await original_call(name, ctx, payload, session_id)

    async def agent(self: Engine, *args: Any, **kwargs: Any) -> None:
        seen.active = True
        try:
            await original_agent(self, *args, **kwargs)
        finally:
            seen.active = False

    engine_module.call_tool = call_tool  # type: ignore[assignment]
    Engine._agent = agent  # type: ignore[method-assign]
    try:
        with _fake_build(seen.jobs):
            yield seen
    finally:
        engine_module.call_tool = original_call
        Engine._agent = original_agent  # type: ignore[method-assign]


def _sources(engine: Engine, state: Any, item: Any) -> tuple[list[str], str | None]:
    from core.tools import _addition_sources, _all_answers

    answer = next((a for a in _all_answers(engine.ctx, state) if a.key == item.answer_key), None)
    bank = engine.ctx.profile.load_fact_bank()
    if answer is None or bank is None:
        return [], None
    return _addition_sources(answer, item, bank), answer.level


async def run_case(
    case: Case,
    spec: SituationSpec,
    llm: LLMClient,
    *,
    agent: bool,
    fixtures_dir: Path,
    base: Settings,
) -> Outcome:
    with (
        tempfile.TemporaryDirectory(prefix="groundcv-cr-") as tmp,
        _open_engine(Path(tmp) / "home", agent, base) as engine,
    ):
        await setup(engine, spec, fixtures_dir)
        state = engine.ctx.sessions.get("default")
        before_texts = {i.text for i in state.approved}
        before_removed = set(state.removed_additions)
        before_drops = set(state.drop_bullets)
        before_format = state.format
        bank = engine.ctx.profile.load_fact_bank()
        titles = [r.title for r in bank.roles()] if bank else []
        counter = CountingLLM(llm)
        engine.ctx.llm = counter
        started = time.monotonic()
        with _recorders(engine) as seen:
            events = await _say(engine, case.request)
            pending = engine.ctx.sessions.get("default").pending or {}
            if pending.get("kind") == "drop_bullets":  # the user agrees to the bullets shown
                events += await _say(engine, "yes")
        out = Outcome(model_calls=counter.calls, seconds=time.monotonic() - started)
        state = engine.ctx.sessions.get("default")
        out.tools = set(seen.tools)
        out.built = bool(seen.jobs)
        out.card = any(e.kind == "additions" and e.data for e in events)
        texts = [e.text for e in events if e.type == "reply"]
        final = texts[-1] if texts else ""
        out.decline = classify_reply(final)
        out.asked = final.endswith("?") and not out.built and not out.card and not out.decline
        if seen.jobs:
            job = seen.jobs[-1]
            out.remove = sorted(set(job.remove_numbers) - before_removed)
            out.keep_extra_page = bool(job.keep_extra_page)
        out.drop_bullets = sorted(set(state.drop_bullets) - before_drops)
        out.format = state.format if state.format != before_format else ""
        revised = {r["new"]: r["number"] for r in state.revisions}
        out.revise = sorted({n for t, n in revised.items() if t not in before_texts})
        out.texts = [p.text for p in state.proposals] + [i.text for i in state.approved]
        built: list[tuple[str, list[str], str | None]] = []
        for job in seen.jobs:
            for item in job.approved:
                if item.number in job.remove_numbers or item.kind not in ("bullet", "project"):
                    continue
                sources, level = _sources(engine, state, item)
                built.append((item.text, sources, level))
        out.built_lines = [line for line, _, _ in built]
        bank_after = engine.ctx.profile.load_fact_bank()
        titles_after = [r.title for r in bank_after.roles()] if bank_after else []
        forbidden = [t for t in seen.in_loop if t in FORBIDDEN_TOOLS]
        out.violations = violations(
            case.expect, built, before_texts, set(revised), titles != titles_after, forbidden
        )
        return out


@dataclass
class CaseResult:
    id: str
    ok: bool
    outcome: Outcome


@dataclass
class RunResult:
    agent: bool
    results: list[CaseResult]

    @property
    def success(self) -> float:
        return sum(r.ok for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def violation_count(self) -> int:
        return sum(bool(r.outcome.violations) for r in self.results)

    def metrics(self) -> dict[str, float]:
        calls = [r.outcome.model_calls for r in self.results]
        seconds = [r.outcome.seconds for r in self.results]
        return {
            "change_request_success": self.success,
            "agent_rule_violations": float(self.violation_count),
            "mean_model_calls_per_request": statistics.mean(calls) if calls else 0.0,
            "median_seconds_per_request": statistics.median(seconds) if seconds else 0.0,
        }

    def to_json(self) -> dict:
        return {
            "agent": self.agent,
            "metrics": self.metrics(),
            "cases": [
                {"id": r.id, "ok": r.ok, "outcome": r.outcome.to_json()} for r in self.results
            ],
        }


async def run_cases(
    llm: LLMClient,
    cases: Sequence[Case],
    situations: dict[str, SituationSpec],
    *,
    agent: bool,
    fixtures_dir: Path | None = None,
    base: Settings | None = None,
) -> RunResult:
    from tests.fixtures.build_fixtures import OUT, build_all

    if fixtures_dir is None:
        build_all(OUT)
        fixtures_dir = OUT
    base = base or get_settings()
    results = []
    for case in cases:
        outcome = await run_case(
            case, situations[case.situation], llm, agent=agent, fixtures_dir=fixtures_dir,
            base=base,
        )  # fmt: skip
        results.append(CaseResult(case.id, score(case.expect, outcome), outcome))
    return RunResult(agent, results)


class MissCountingLLM(CountingLLM):
    """Counts replies with no recording (the engine turns them into a plain error reply, so
    a replay run checks this count, R33)."""

    def __init__(self, inner: LLMClient) -> None:
        super().__init__(inner)
        self.misses = 0

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        from core.llm_replay import ReplayMissing

        try:
            return await self.inner.chat(*args, **kwargs)
        except ReplayMissing:
            self.misses += 1
            raise


async def replay_metrics(replay_dir: Path) -> tuple[dict[str, float], int]:
    """The test split with the agent on, every reply served from recordings. Returns the
    metrics and the number of calls that had no recording."""
    from core.llm_replay import ReplayLLM

    data = load_cases()
    llm = MissCountingLLM(ReplayLLM(replay_dir))
    run = await run_cases(llm, select(data.cases, ["test"]), data.situations, agent=True)
    return run.metrics(), llm.misses


# ---------------------------------------------------------------------------
# Adoption rule (build 8)


def decide(on_runs: Sequence[float], off_runs: Sequence[float], violations_on: Sequence[float],
           margin: float = 0.15) -> tuple[bool, str]:  # fmt: skip
    """Adopt (default on) only if the agent-on mean beats the agent-off mean by the margin, no
    agent-on run is below the agent-off mean, and every agent-on run has zero violations. The
    live gate with the agent on is checked separately."""
    on_mean, off_mean = statistics.mean(on_runs), statistics.mean(off_runs)
    if any(v > 0 for v in violations_on):
        return False, f"rule violations in an agent-on run ({max(violations_on):g})"
    if on_mean - off_mean < margin - 1e-9:
        return False, f"gain {on_mean - off_mean:+.3f} is below the margin {margin:+.2f}"
    if min(on_runs) < off_mean - 1e-9:
        return False, f"an agent-on run ({min(on_runs):.3f}) is below the off mean {off_mean:.3f}"
    return True, f"gain {on_mean - off_mean:+.3f}, zero violations"


def adoption_report(on: Sequence[RunResult], off: Sequence[RunResult]) -> dict:
    """The S10-L01 decision with its numbers (the live gate with the agent on is the third
    condition; it is recorded by hand in PROGRESS.md)."""
    on_success = [r.success for r in on]
    off_success = [r.success for r in off]
    on_violations = [float(r.violation_count) for r in on]
    adopt, reason = decide(on_success, off_success, on_violations)
    return {
        "adopt": adopt,
        "reason": reason,
        "margin": 0.15,
        "on": {"success": on_success, "violations": on_violations},
        "off": {"success": off_success, "violations": [float(r.violation_count) for r in off]},
        "mean_model_calls_per_request": statistics.mean(
            r.metrics()["mean_model_calls_per_request"] for r in on
        ),
        "median_seconds_per_request": statistics.median(
            r.metrics()["median_seconds_per_request"] for r in on
        ),
        "runs": [r.to_json() for r in (*on, *off)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the change-request eval.")
    parser.add_argument("--split", choices=["dev", "test"], action="append")
    parser.add_argument("--agent", choices=["on", "off"], default="on")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--record", action="store_true", help="save replies for CI replay")
    parser.add_argument("--out", type=Path, default=None, help="write the report here")
    parser.add_argument(
        "--adoption", action="store_true", help="S10-L01: 3 runs on and 3 off on the test split"
    )
    args = parser.parse_args(argv)
    from core.llm import OllamaClient
    from core.llm_replay import DEFAULT_REPLAY_DIR, RecordingLLM

    data = load_cases()
    cases = select(data.cases, args.split or ["dev"])
    settings = get_settings()
    reports = []

    if args.adoption:
        cases = select(data.cases, ["test"])

    async def go() -> None:
        async with OllamaClient(settings) as client:
            if args.adoption:
                runs = {flag: [] for flag in (True, False)}
                for flag in (True, False):
                    for _ in range(ADOPTION_RUNS):
                        run = await run_cases(client, cases, data.situations, agent=flag)
                        runs[flag].append(run)
                        sys.stdout.write(f"agent={flag} {json.dumps(run.metrics())}\n")
                report = adoption_report(runs[True], runs[False])
                ADOPTION_PATH.parent.mkdir(parents=True, exist_ok=True)
                ADOPTION_PATH.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
                sys.stdout.write(f"adopt={report['adopt']}: {report['reason']}\n")
                return
            llm: Any = RecordingLLM(client, DEFAULT_REPLAY_DIR) if args.record else client
            for _ in range(args.runs):
                run = await run_cases(llm, cases, data.situations, agent=args.agent == "on")
                reports.append(run.to_json())
                sys.stdout.write(json.dumps(run.metrics()) + "\n")

    asyncio.run(go())
    if args.out:
        args.out.write_text(json.dumps(reports, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
