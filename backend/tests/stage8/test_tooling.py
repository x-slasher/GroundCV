"""Stage 8 tooling: S8-T08 to S8-T11."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path

from core.llm import load_prompt
from core.llm_fake import FakeLLM
from core.llm_replay import DEFAULT_REPLAY_DIR, ReplayLLM
from evals.prompt_evals import run_set
from optimize import run as run_module
from optimize.render import locked_problems, split_prompt

ROOT = Path(__file__).resolve().parents[2]


def test_s8_t08_app_never_imports_dspy() -> None:
    """S8-T08: importing the app leaves no dspy, litellm or optuna in sys.modules, and no
    runtime file imports them."""
    code = (
        "import sys, core.cli, core.tools, conversation.engine, api.app, core.app_context\n"
        "bad = ('dspy', 'litellm', 'optuna', 'optimize')\n"
        "print(','.join(sorted(m for m in sys.modules if m.split('.')[0] in bad)))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-400:]
    assert out.stdout.strip() == ""
    users = []
    for folder in ("core", "conversation", "api"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if any(f"import {m}" in text or f"from {m}" in text for m in ("dspy", "litellm")):
                users.append(str(path.relative_to(ROOT)))
    assert users == []
    # Every stage of the image that users run; the development image may have them (DECISIONS 65).
    stages = (ROOT.parent / "Dockerfile").read_text(encoding="utf-8").split("\nFROM ")
    app = [stage for stage in stages if not stage.startswith("system AS dev\n")]
    assert len(app) == len(stages) - 1
    assert "optimize" not in "".join(app)


def _fake_factory(fake: FakeLLM):  # type: ignore[no-untyped-def]
    @asynccontextmanager
    async def make():  # type: ignore[no-untyped-def]
        yield fake

    return make


class StubOptimizer:
    """Stands in for MIPROv2: runs the real program on some train cases inside a DSPy trace
    (as BootstrapFewShot does), keeps the traced demos, and sets new instructions."""

    made: list[StubOptimizer] = []

    def __init__(self, metric, proposer, task_lm) -> None:  # type: ignore[no-untyped-def]
        self.metric = metric
        StubOptimizer.made.append(self)

    def compile(self, program, *, trainset, valset, **kwargs):  # type: ignore[no-untyped-def]
        import dspy

        demos = []
        for example in trainset[:6]:
            with dspy.context(trace=[]):
                prediction = program(**example.inputs())
                trace = list(dspy.settings.trace)
            if self.metric(example, prediction, trace):
                for _, inputs, outputs in trace:
                    demos.append(dspy.Example(augmented=True, **inputs, **outputs))
        program.predict.demos = demos[:2]
        program.predict.signature = program.predict.signature.with_instructions(
            "Read the message and list the intents."
        )
        return program


def _route_responder(messages: list[dict]) -> dict:
    return {"intents": [{"intent": "question", "text": "q", "items": [], "option": ""}]}


def test_s8_t09_run_is_local_asks_first_and_stops_at_the_cap(
    socket_guard, tmp_path, capsys
) -> None:
    """S8-T09: with a stubbed optimizer and the socket guard on, no connection except
    127.0.0.1; the call estimate is printed; nothing runs without --yes when the answer is
    "n"; the call cap stops the run with the best candidate kept."""
    StubOptimizer.made.clear()
    out = tmp_path / "out"
    code = run_module.main(
        ["--prompt", "route", "--out", str(out)],
        optimizer_factory=StubOptimizer,
        stdin=io.StringIO("n\n"),
    )
    printed = capsys.readouterr().out
    assert code == 0 and "model calls" in printed and "Nothing was run." in printed
    assert StubOptimizer.made == [] and not out.exists()

    fake = FakeLLM().respond("route", _route_responder)
    code = run_module.main(
        ["--prompt", "route", "--out", str(out), "--yes", "--max-calls", "2"],
        llm_factory=_fake_factory(fake),
        optimizer_factory=StubOptimizer,
    )
    assert code == 0
    assert len(fake.calls_for("route")) == 2  # the cap: no call after the second
    note = json.loads((out / "route.json").read_text())
    assert note["cap_reached"] is True and note["calls_used"] == 2
    candidate = (out / "route.md").read_text(encoding="utf-8")
    current = load_prompt("route")
    assert locked_problems(current, candidate) == []
    assert split_prompt(candidate).task == "Read the message and list the intents."
    assert "More examples:" in candidate  # demos from traced, correct train cases
    assert all(isinstance(a, tuple) and a[0] in ("127.0.0.1", "::1") for a in socket_guard.attempts)


def test_s8_t09_estimate_counts_only_model_cases() -> None:
    """S8-T09 support: code-decided routing cases cost no calls in the estimate."""
    from optimize.data import load_split

    train = load_split("route", ["train"])
    dev = load_split("route", ["dev"])
    model_cases = asyncio.run(run_module._model_cases("route", dev))
    assert 0 < model_cases < len(dev)
    assert run_module.estimate("route", train, dev).calls > 0


async def test_s8_t10_replays_exist_and_ci_checks_them() -> None:
    """S8-T10: the routing and answer replays exist for the current prompt hashes, and
    scripts/ci_evals.py checks both new metrics."""
    llm = ReplayLLM(DEFAULT_REPLAY_DIR)
    routing = await run_set(llm, "route", ["test"])
    answers = await run_set(llm, "parse_answers", ["test"])
    assert routing.results and answers.results
    assert routing.errors == 0 and answers.errors == 0
    sys.path.insert(0, str(ROOT / "scripts"))
    import ci_evals

    assert {"routing_accuracy", "answer_mapping_v2"} <= ci_evals.PROMPT_SCOPE


def test_s8_t11_license_check_with_optimize_extra() -> None:
    """S8-T11: the licence check passes with the optimize extra installed."""
    assert version("dspy") == "3.5.0"
    out = subprocess.run(
        [sys.executable, "scripts/check_licenses.py"], cwd=ROOT, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stdout[-600:]


class CrashingOptimizer:
    """Like the live smoke run (2026-11-27): the cap is reached while DSPy is still proposing
    instructions, the proposer gets empty replies and DSPy raises."""

    def __init__(self, metric, proposer, task_lm) -> None:  # type: ignore[no-untyped-def]
        pass

    def compile(self, program, *, trainset, valset, **kwargs):  # type: ignore[no-untyped-def]
        for example in trainset[:6]:
            program(**example.inputs())
        raise ValueError("The LM returned an empty or null response.")


def test_s8_t09_cap_during_proposal_keeps_current_prompt(socket_guard, tmp_path) -> None:
    """S8-T09: a run the cap ends before any candidate is scored stops cleanly and keeps the
    current prompt; an error with budget left is not hidden."""
    out = tmp_path / "out"
    fake = FakeLLM().respond("route", _route_responder)
    code = run_module.main(
        ["--prompt", "route", "--out", str(out), "--yes", "--max-calls", "2"],
        llm_factory=_fake_factory(fake),
        optimizer_factory=CrashingOptimizer,
    )
    assert code == 0
    note = json.loads((out / "route.json").read_text())
    assert note["cap_reached"] and note["stopped_early"]
    assert (out / "route.md").read_text(encoding="utf-8") == load_prompt("route")

    fake = FakeLLM().respond("route", _route_responder)
    try:
        run_module.main(
            ["--prompt", "route", "--out", str(out), "--yes", "--max-calls", "500"],
            llm_factory=_fake_factory(fake),
            optimizer_factory=CrashingOptimizer,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("an optimizer error with budget left must not be swallowed")
