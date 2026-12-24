"""Optimizer data (Stage 8): only the `train` and `dev` splits, never `test`.

Each example carries the prompt variables exactly as the runtime builds them (so a few-shot
demo shows the model what it really sees) plus the case id the runner needs.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

from conversation.context import recent_turns, summary
from conversation.router import strip_invisible
from core.gaps import _render_items
from core.jd import sanitise
from evals.prompt_evals import (
    AnswerCase,
    RoutingCase,
    build_state,
    gap_items,
    load_answers,
    load_routing,
)

PromptName = Literal["route", "parse_answers"]
TARGETS: tuple[PromptName, ...] = ("route", "parse_answers")
ALLOWED_SPLITS = frozenset({"train", "dev"})
INPUT_FIELDS: dict[str, tuple[str, ...]] = {
    "route": ("session", "recent", "user_message"),
    "parse_answers": ("items", "user_message"),
}


class SplitRefused(ValueError):
    """The optimizer never sees the held-out test split (S8-T03)."""


@dataclass(frozen=True)
class OptExample:
    case_id: str
    split: str
    variables: dict[str, str]


def _check(splits: Collection[str]) -> None:
    bad = set(splits) - ALLOWED_SPLITS
    if bad:
        raise SplitRefused(
            f"The optimizer may load only train and dev, not {', '.join(sorted(bad))}. "
            "The test split is for optimize/evaluate.py."
        )


def route_variables(case: RoutingCase, situations: dict) -> dict[str, str]:
    state = build_state(situations[case.situation])
    return {
        "session": summary(state),
        "recent": recent_turns(state) or "(none)",
        "user_message": strip_invisible(case.message).strip(),
    }


def answer_variables(case: AnswerCase, item_sets: dict) -> dict[str, str]:
    items, others = gap_items(item_sets[case.items])
    return {
        "items": _render_items(items, others),
        "questions": "(none)",
        "user_message": sanitise(case.message),
    }


def load_split(prompt: PromptName, splits: Collection[str]) -> list[OptExample]:
    _check(splits)
    if prompt == "route":
        data = load_routing()
        return [
            OptExample(c.id, c.split, route_variables(c, data.situations))
            for c in data.cases
            if c.split in splits
        ]
    answers = load_answers()
    return [
        OptExample(c.id, c.split, answer_variables(c, answers.item_sets))
        for c in answers.cases
        if c.split in splits
    ]
