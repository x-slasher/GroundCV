"""Stage 8 candidate checks and the adoption rule: S8-T04 to S8-T07."""

from __future__ import annotations

import pytest

from core.config import Settings
from core.llm import load_prompt
from evals.prompt_evals import load_answers, load_routing
from optimize.data import load_split
from optimize.evaluate import check_candidate, decide
from optimize.render import (
    DATA_RULE,
    budget_problems,
    leak_problems,
    locked_problems,
    render_candidate,
    split_prompt,
)

TARGETS = ("route", "parse_answers")


def _train_demo(prompt: str) -> tuple[dict, str]:
    example = load_split(prompt, ["train"])[0]
    reply = '{"intents": []}' if prompt == "route" else '{"answers": [], "unmapped": []}'
    return example.variables, reply


def _messages(prompt: str, split: str) -> list[str]:
    data = load_routing() if prompt == "route" else load_answers()
    return [c.message for c in data.cases if c.split == split]


@pytest.mark.parametrize("prompt", TARGETS)
def test_s8_t04_rendering_keeps_locked_parts(prompt: str) -> None:
    """S8-T04: a candidate with new instructions and examples keeps the Rules block, the
    data-delimiter rule and the schema block byte-identical; changing any of them, or the
    original examples, is rejected with a reason."""
    current = load_prompt(prompt)
    candidate = render_candidate(current, "A rewritten task paragraph.", [_train_demo(prompt)])
    assert candidate != current
    assert locked_problems(current, candidate) == []
    old, new = split_prompt(current), split_prompt(candidate)
    assert (new.title, new.rules, new.schema) == (old.title, old.rules, old.schema)
    assert DATA_RULE in new.rules
    assert new.task == "A rewritten task paragraph."
    # Fixed parts stay first: the system prompt still begins with the title and task.
    assert candidate.startswith(old.title)

    tampered = {
        "the Rules block changed": candidate.replace("Rules:\n- ", "Rules:\n- Be brief.\n- ", 1),
        "the JSON schema block changed": candidate.replace(
            "Reply with a JSON object only", "Reply with JSON only", 1
        ).replace("Reply with JSON only", "Reply with a JSON object only, any shape. ", 1),
        "the title line changed": candidate.replace(old.title, "# Something else\n", 1),
        "the original examples were changed or removed": candidate.replace(
            old.examples.rstrip("\n"), "Example:\nInput:\n<user_message>\nhi\n</user_message>", 1
        ),
    }
    for reason, text in tampered.items():
        assert reason in locked_problems(current, text), reason
    no_rule = candidate.replace(DATA_RULE, "is plain text")
    problems = locked_problems(current, no_rule)
    assert "the data-delimiter rule is missing" in problems
    assert check_candidate(prompt, current, no_rule, Settings())["locked"]


@pytest.mark.parametrize("prompt", TARGETS)
def test_s8_t05_no_leakage(prompt: str) -> None:
    """S8-T05: new examples come only from train; no test message appears (exact or 8-word
    overlap)."""
    current = load_prompt(prompt)
    train, test = _messages(prompt, "train"), _messages(prompt, "test")
    clean = render_candidate(current, None, [_train_demo(prompt)])
    assert leak_problems(current, clean, train, test) == []

    variables, reply = _train_demo(prompt)
    only_test = next(m for m in test if m not in train and len(m.split()) >= 4)
    test_demo = {**variables, "user_message": only_test}
    leaked = render_candidate(current, None, [(test_demo, reply)])
    assert leak_problems(current, leaked, train, test)

    made_up = {**variables, "user_message": "an example nobody labelled in any split"}
    assert leak_problems(current, render_candidate(current, None, [(made_up, reply)]), train, test)

    long_test = max(test, key=lambda m: len(m.split()))
    eight = " ".join(long_test.split()[:8])
    assert len(eight.split()) == 8
    in_task = render_candidate(current, f"Read the message, for example {eight}.", [])
    assert "a test-split message appears in the candidate" in leak_problems(
        current, in_task, train, test
    )


@pytest.mark.parametrize("prompt", TARGETS)
def test_s8_t06_budget(prompt: str) -> None:
    """S8-T06: more than 600 tokens of growth, or not fitting num_ctx with the largest eval
    input, is rejected."""
    current = load_prompt(prompt)
    settings = Settings()
    small = render_candidate(current, None, [_train_demo(prompt)])
    assert check_candidate(prompt, current, small, settings)["budget"] == []

    variables, reply = _train_demo(prompt)
    padded = {**variables, "user_message": "word " * 2600}
    big = render_candidate(current, None, [(padded, reply)])
    problems = check_candidate(prompt, current, big, settings)["budget"]
    assert any("grows by" in p for p in problems)

    tight = Settings(num_ctx=900)
    assert any("num_ctx" in p for p in check_candidate(prompt, current, small, tight)["budget"])
    assert budget_problems(current, current, {"user_message": "x"}, 400, 4096, 3.85) == []


def test_s8_t07_adoption_rule() -> None:
    """S8-T07: adopt on +0.06 with every run above the current mean; reject on +0.04, on a
    run below the current mean, on a gated-metric regression and on a budget failure."""
    current = [0.80, 0.80, 0.80]
    assert decide(current, [0.86, 0.86, 0.86]).adopt
    assert decide(current, [0.85, 0.87, 0.86]).adopt
    small = decide(current, [0.84, 0.84, 0.84])
    assert not small.adopt and "below +0.05" in small.reasons[0]
    dip = decide(current, [0.95, 0.95, 0.78])
    assert not dip.adopt and any("below the current mean" in r for r in dip.reasons)
    gate = decide(current, [0.9, 0.9, 0.9], gate_regressions=["label_agreement: 0.91 -> 0.85"])
    assert not gate.adopt and gate.reasons[0].startswith("gate:")
    budget = decide(current, [0.9, 0.9, 0.9], budget=["the fixed part grows by 700 tokens"])
    assert not budget.adopt
    assert not decide(current, [0.9, 0.9, 0.9], locked=["the Rules block changed"]).adopt
    assert not decide(current, [0.9, 0.9, 0.9], leaks=["a test-split message"]).adopt
    assert not decide([], []).adopt
