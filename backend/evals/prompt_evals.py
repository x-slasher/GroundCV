"""Routing and gap-answer evals (Stage 8): `routing_accuracy` and `answer_mapping_v2`.

Both run the real runtime path: `conversation.router.route` (code rules, then the `route`
prompt through the client) and `core.gaps.parse_answers` (the `parse_answers` prompt plus the
code guards around it). Cases are synthetic, in tests/eval/routing/ and tests/eval/answers/,
each with a fixed train/dev/test split.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from conversation.router import Intent, route
from core.gaps import GapItem, ParsedBatch, parse_answers
from core.keys import requirement_key
from core.llm import LLMClient, LLMError
from core.schemas import (
    ProposedAddition,
    Requirement,
    ResultItem,
    ResultsView,
    ScoreResult,
)
from core.store.session import SessionState

ROOT = Path(__file__).resolve().parent.parent
ROUTING_PATH = ROOT / "tests" / "eval" / "routing" / "cases.yaml"
ANSWERS_PATH = ROOT / "tests" / "eval" / "answers" / "cases.yaml"
Split = Literal["train", "dev", "test"]
SPLITS: tuple[Split, ...] = ("train", "dev", "test")


# ---------------------------------------------------------------------------
# Data


class Situation(BaseModel):
    conv_state: str = "WAIT_INPUT"
    cv: bool = False
    jd: bool = False
    analyzed: bool = False
    followup: str | None = None
    proposals: int = 0
    pending: dict | None = None
    delivered: bool = False
    last: str = ""


class RoutingCase(BaseModel):
    id: str
    split: Split
    situation: str
    message: str
    expect: list[str]


class RoutingSet(BaseModel):
    draft: bool = True
    situations: dict[str, Situation]
    cases: list[RoutingCase]


class ItemSpec(BaseModel):
    number: int
    text: str
    type: Literal["must", "nice"] = "must"
    category: str = "skill"
    status: Literal["partial", "missing"] = "missing"
    evidence: str = ""


class ItemSet(BaseModel):
    items: list[ItemSpec]
    others: list[ItemSpec] = Field(default_factory=list)


class AnswerCase(BaseModel):
    id: str
    split: Split
    items: str
    message: str
    expect: dict[int, str]
    count: list[int] | Literal["all"] = Field(default_factory=list)


class AnswerSet(BaseModel):
    draft: bool = True
    item_sets: dict[str, ItemSet]
    cases: list[AnswerCase]


def load_routing(path: Path = ROUTING_PATH) -> RoutingSet:
    return RoutingSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_answers(path: Path = ANSWERS_PATH) -> AnswerSet:
    return AnswerSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def select(cases: Sequence, splits: Collection[str]) -> list:
    return [c for c in cases if c.split in splits]


# ---------------------------------------------------------------------------
# Session situations for routing (no CV text: the router never sees any)

REFERENCE_VIEW = [
    (1, "matched", "Python"),
    (2, "matched", "PostgreSQL"),
    (3, "matched", "REST API design"),
    (4, "matched", "Docker"),
    (5, "matched", "CI/CD"),
    (6, "matched", "AWS"),
    (7, "matched", "Redis"),
    (8, "matched", "Microservices"),
    (9, "partial", "Team leadership"),
    (10, "missing", "Kafka"),
    (11, "missing", "Kubernetes in production"),
    (12, "missing", "Terraform"),
    (13, "other", "BSc in Computer Science"),
    (14, "other", "5+ years of backend development"),
]


def build_state(situation: Situation) -> SessionState:
    state = SessionState(conv_state=situation.conv_state)
    if situation.cv:
        state.cv_path = "session/cv.docx"
    if situation.jd:
        state.jd_text = "(job post)"
    if situation.analyzed:
        state.view = ResultsView(
            score=6.7,
            reason="",
            items=[
                ResultItem(
                    number=n,
                    group=group,  # type: ignore[arg-type]
                    requirement_id=f"R{n}",
                    text=text,
                    type="must",
                    category="skill",
                    status="matched"
                    if group == "matched"
                    else "partial"
                    if group == "partial"
                    else "missing",
                )
                for n, group, text in REFERENCE_VIEW
            ],
        )
        state.score = ScoreResult(score=6.7)
    state.pending_followup = situation.followup
    state.proposals = [
        ProposedAddition(number=n, kind="bullet", location=f"Company B, new bullet {n}", text="")
        for n in range(1, situation.proposals + 1)
    ]
    state.pending = situation.pending
    if situation.delivered:
        state.delivered = ["cv_ExampleCommerce.docx"]
    if situation.last:
        state.turns = [{"role": "assistant", "text": situation.last}]
    return state


# ---------------------------------------------------------------------------
# Scoring

_EXPECT = re.compile(r"^(?P<intent>[a-z_]+)(?:\[(?P<items>[\d,\s]*|\*)\]|=(?P<option>[a-z]+))?$")
ANY_ITEMS = "answer[*]"
_OPTION_INTENTS = ("choose_format", "confirm")


def _norm_option(intent: Intent) -> str:
    option = intent.option.strip().lower()
    if intent.intent == "confirm":
        return "yes" if option.startswith(("y", "ok", "sure")) else "no" if option else ""
    if intent.intent == "choose_format":
        if "both" in option or ("pdf" in option and ("doc" in option or "word" in option)):
            return "both"
        if "pdf" in option:
            return "pdf"
        if "doc" in option or "word" in option:
            return "docx"
    return option


def describe(intents: Sequence[Intent]) -> list[str]:
    """Intents in the same notation as the labels."""
    out = []
    for intent in intents:
        if intent.intent == "answer":
            out.append(f"answer[{','.join(str(n) for n in sorted(set(intent.items)))}]")
        elif intent.intent in _OPTION_INTENTS:
            out.append(f"{intent.intent}={_norm_option(intent)}")
        else:
            out.append(intent.intent)
    return out


def parse_expect(label: str) -> str:
    """A label in canonical form (item numbers sorted); raises on a malformed label."""
    match = _EXPECT.match(label.strip())
    if not match:
        raise ValueError(f"Bad routing label: {label!r}")
    intent = match["intent"]
    if match["items"] == "*":
        return ANY_ITEMS
    if match["items"] is not None:
        numbers = sorted({int(n) for n in re.findall(r"\d+", match["items"])})
        return f"{intent}[{','.join(str(n) for n in numbers)}]"
    if match["option"] is not None:
        return f"{intent}={match['option']}"
    if intent == "answer":
        return "answer[]"
    return intent


def score_routing(case: RoutingCase, intents: Sequence[Intent]) -> bool:
    """Exact match of the ordered intent list, with item numbers for answers (any numbers for
    `answer[*]`) and the option for choose_format and confirm."""
    got = describe(intents)
    want = [parse_expect(e) for e in case.expect]
    return len(got) == len(want) and all(
        g == w or (w == ANY_ITEMS and g.startswith("answer["))
        for g, w in zip(got, want, strict=True)
    )


def gap_items(item_set: ItemSet) -> tuple[list[GapItem], list[ResultItem]]:
    items = []
    for spec in item_set.items:
        requirement = Requirement(
            id=f"R{spec.number}",
            text=spec.text,
            type=spec.type,
            category=spec.category,  # type: ignore[arg-type]
        )
        requirement.key = requirement_key(requirement)
        items.append(GapItem(spec.number, requirement, spec.status, spec.evidence))
    others = [
        ResultItem(
            number=spec.number,
            group="other",
            requirement_id=f"R{spec.number}",
            text=spec.text,
            type=spec.type,
            category=spec.category,  # type: ignore[arg-type]
            status="missing",
        )
        for spec in item_set.others
    ]
    return items, others


def answer_outcome(batch: ParsedBatch, others: Sequence[ResultItem]) -> dict:
    got: dict[int, tuple[str, str]] = {
        a.item_number: (a.status, a.level or "") for a in batch.answers if a.item_number
    }
    got |= {n: ("skip", "") for n in batch.skipped}
    by_id = {o.requirement_id: o.number for o in others}
    count = (
        sorted(o.number for o in others)
        if batch.count_all
        else sorted(by_id[i] for i in batch.count_ids if i in by_id)
    )
    return {"items": got, "count": count}


def score_answers(case: AnswerCase, outcome: dict, others: Sequence[ResultItem]) -> bool:
    """Every expected item has the right status (and level, when the label gives one); no
    other item is touched; the counted "other" items match."""
    got: dict[int, tuple[str, str]] = outcome["items"]
    if set(got) != set(case.expect):
        return False
    for number, label in case.expect.items():
        status, _, level = label.partition(":")
        if got[number][0] != status:
            return False
        if level and got[number][1] != ("" if level == "-" else level):
            return False
    expected_count = sorted(o.number for o in others) if case.count == "all" else sorted(case.count)
    return outcome["count"] == expected_count


# ---------------------------------------------------------------------------
# Runners


@dataclass
class CaseResult:
    id: str
    ok: bool
    got: list[str] | dict = field(default_factory=list)


@dataclass
class EvalResult:
    metric: str
    results: list[CaseResult]
    errors: int = 0

    @property
    def value(self) -> float:
        return sum(r.ok for r in self.results) / len(self.results) if self.results else 0.0

    def to_json(self) -> dict:
        return {
            "metric": self.metric,
            "value": self.value,
            "errors": self.errors,
            "cases": [{"id": r.id, "ok": r.ok, "got": r.got} for r in self.results],
        }


async def run_routing(
    llm: LLMClient, cases: Sequence[RoutingCase], situations: dict[str, Situation]
) -> EvalResult:
    out = EvalResult("routing_accuracy", [])
    for case in cases:
        state = build_state(situations[case.situation])
        try:
            intents = await route(case.message, [], state, llm)
        except LLMError:
            out.errors += 1
            out.results.append(CaseResult(case.id, False, ["error"]))
            continue
        out.results.append(CaseResult(case.id, score_routing(case, intents), describe(intents)))
    return out


async def run_answers(
    llm: LLMClient, cases: Sequence[AnswerCase], item_sets: dict[str, ItemSet]
) -> EvalResult:
    out = EvalResult("answer_mapping_v2", [])
    for case in cases:
        items, others = gap_items(item_sets[case.items])
        try:
            batch = await parse_answers(case.message, items, llm, other_items=others)
        except LLMError:
            out.errors += 1
            out.results.append(CaseResult(case.id, False, {"error": True}))
            continue
        outcome = answer_outcome(batch, others)
        shown = {
            "items": {str(k): ":".join(v).rstrip(":") for k, v in sorted(outcome["items"].items())},
            "count": outcome["count"],
        }
        out.results.append(CaseResult(case.id, score_answers(case, outcome, others), shown))
    return out


def extra_paths(main: Path) -> list[Path]:
    """Added case files next to `main` (cases_s11.yaml, ...), in name order."""
    return sorted(main.parent.glob("cases_s*.yaml"))


def full_routing(main: Path = ROUTING_PATH) -> RoutingSet:
    """cases.yaml plus every reviewed added file (`draft: false`). A file still in draft is
    left out, so unreviewed labels never reach a metric. Situations must match."""
    data = load_routing(main)
    for path in extra_paths(main):
        extra = load_routing(path)
        if extra.draft:
            continue
        if extra.situations != data.situations:
            raise ValueError(f"{path.name}: situations differ from {main.name}")
        data.cases += extra.cases
    return data


def full_answers(main: Path = ANSWERS_PATH) -> AnswerSet:
    """cases.yaml plus every reviewed added file (`draft: false`); item sets are merged and a
    name used in both files must mean the same items."""
    data = load_answers(main)
    for path in extra_paths(main):
        extra = load_answers(path)
        if extra.draft:
            continue
        for name, item_set in extra.item_sets.items():
            if data.item_sets.setdefault(name, item_set) != item_set:
                raise ValueError(f"{path.name}: item set {name!r} differs from {main.name}")
        data.cases += extra.cases
    return data


async def run_set(
    llm: LLMClient, which: Literal["route", "parse_answers"], splits: Collection[str]
) -> EvalResult:
    """Run one eval set (by the prompt it measures) on the given splits. Reviewed added case
    files (Stage 11) count: they hold test cases only, so train and dev are unchanged."""
    if which == "route":
        data = full_routing()
        return await run_routing(llm, select(data.cases, splits), data.situations)
    answers = full_answers()
    return await run_answers(llm, select(answers.cases, splits), answers.item_sets)
