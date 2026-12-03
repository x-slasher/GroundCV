"""Optimize one prompt with DSPy MIPROv2 against the train and dev splits (Stage 8, build 3).

Usage: uv run --extra optimize python -m optimize.run --prompt route|parse_answers [--yes]

Prints an estimate of model calls and time first and asks before running (`--yes` skips the
question). A hard cap (default 600 calls) stops the run cleanly: once it is reached, every
further case scores as failed without a call, so the best candidate so far is kept. The
candidate is written to optimize/out/<prompt>.md (a plain prompt file) with a JSON note
beside it. Only the local Ollama is ever contacted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "optimize" / "out"
DEFAULT_MAX_CALLS = 600
SECONDS_PER_CALL = {"route": 6.0, "parse_answers": 13.0}  # this machine, Stage 7 traces
N_CANDIDATES = 6  # MIPROv2 auto="light"
TRIALS = 10  # MIPROv2 light with one predictor: max(2*2*log2(6), 1.5*6)
MAX_DEMOS = 3
VIEW_BATCH = 5


@dataclass
class Estimate:
    calls: int
    seconds: float

    def text(self, max_calls: int) -> str:
        shown = min(self.calls, max_calls)
        minutes = round(self.seconds * shown / max(self.calls, 1) / 60)
        hours, mins = divmod(minutes, 60)
        when = f"{hours} h {mins} min" if hours else f"{mins} min"
        cap = f" (capped at {max_calls})" if self.calls > max_calls else ""
        return f"About {self.calls} model calls{cap}, about {when} on this machine."


async def _model_cases(prompt: str, examples: list) -> int:
    """How many cases reach the model (the rest are decided in code and cost nothing)."""
    from conversation.router import RouteReply, route
    from evals.prompt_evals import build_state, load_routing

    if prompt != "route":
        return len(examples)
    data = load_routing()
    cases = {c.id: c for c in data.cases}

    class Count:
        calls = 0

        async def chat(self, *args: Any, **kwargs: Any) -> Any:
            Count.calls += 1
            return RouteReply(intents=[])

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.0] for _ in texts]

    for ex in examples:
        case = cases[ex.case_id]
        await route(case.message, [], build_state(data.situations[case.situation]), Count())
    return Count.calls


def estimate(prompt: str, train: list, dev: list) -> Estimate:
    n_train = asyncio.run(_model_cases(prompt, train))
    n_dev = asyncio.run(_model_cases(prompt, dev))
    bootstrap = (N_CANDIDATES - 2) * min(n_train, 4 * MAX_DEMOS)
    proposer = N_CANDIDATES + math.ceil(len(train) / VIEW_BATCH) + 2
    trials = TRIALS * n_dev + math.ceil(TRIALS / 5) * n_dev + n_dev
    calls = bootstrap + proposer + trials
    seconds = (bootstrap + trials) * SECONDS_PER_CALL[prompt] + proposer * 20.0
    return Estimate(calls, seconds)


def make_optimizer(metric: Callable, proposer: Any, task_lm: Any) -> Any:
    from dspy.teleprompt import MIPROv2

    return MIPROv2(
        metric=metric,
        prompt_model=proposer,
        task_model=task_lm,
        auto="light",
        max_bootstrapped_demos=MAX_DEMOS,
        max_labeled_demos=0,  # demos are only examples the model got right, with its reply
        num_threads=1,  # one model on CPU; also keeps the prompt override safe
        verbose=False,
    )


def compile_program(optimizer: Any, program: Any, trainset: list, valset: list) -> Any:
    return optimizer.compile(
        program,
        trainset=trainset,
        valset=valset,
        requires_permission_to_run=False,
        program_aware_proposer=False,  # keeps proposer prompts small (num_ctx)
        view_data_batch_size=VIEW_BATCH,
    )


def main(
    argv: list[str] | None = None,
    *,
    llm_factory: Any = None,
    optimizer_factory: Callable[..., Any] = make_optimizer,
    stdin: TextIO | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, choices=("route", "parse_answers"))
    parser.add_argument("--budget", default="light", choices=("light",))
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    parser.add_argument("--yes", action="store_true", help="run without asking")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    from core.config import get_settings
    from core.llm import load_prompt
    from optimize.data import load_split

    train = load_split(args.prompt, ["train"])
    dev = load_split(args.prompt, ["dev"])
    guess = estimate(args.prompt, train, dev)
    print(f"Optimizing '{args.prompt}' on {len(train)} train and {len(dev)} dev cases.")
    print(guess.text(args.max_calls))
    if not args.yes:
        print("Run it? [y/N] ", end="", flush=True)
        answer = (stdin or sys.stdin).readline().strip().lower()
        if answer not in ("y", "yes"):
            print("Nothing was run.")
            return 0

    from optimize.guard import local_only

    settings = get_settings()
    current = load_prompt(args.prompt)
    with local_only(), tempfile.TemporaryDirectory(prefix="groundcv-dspy-") as cache:
        import os

        os.environ["DSPY_CACHEDIR"] = cache  # nothing lands in ~/.dspy_cache
        import dspy

        from optimize.lm import CallBudget, make_proposer_lm
        from optimize.program import (
            CandidateRunner,
            candidate_from,
            make_program,
            metric,
            ollama_factory,
            to_dspy,
        )

        dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
        budget = CallBudget(args.max_calls)
        proposer = make_proposer_lm(settings, budget)
        runner = CandidateRunner(args.prompt, budget, llm_factory or ollama_factory(settings))
        program = make_program(args.prompt, current, runner)
        optimizer = optimizer_factory(metric, proposer, proposer)
        stopped = ""
        try:
            best = compile_program(optimizer, program, to_dspy(train), to_dspy(dev))
        except Exception as e:
            if not budget.exhausted:
                raise
            # The cap ended the run before DSPy had scored any candidate (for example while
            # it was still proposing instructions): the best candidate so far is the current
            # prompt, so nothing changes.
            stopped = f"call cap reached during optimization ({type(e).__name__})"
            print(f"Stopped early: {stopped}. Keeping the current prompt.")
            best = make_program(args.prompt, current, runner)
        text = candidate_from(args.prompt, current, best.predict)

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.prompt}.md"
    out.write_text(text, encoding="utf-8")
    note = {
        "prompt": args.prompt,
        "calls_used": budget.used,
        "max_calls": args.max_calls,
        "cap_reached": budget.exhausted,
        "stopped_early": stopped,
        "demos": len(best.predict.demos),
        "estimate_calls": guess.calls,
    }
    (args.out / f"{args.prompt}.json").write_text(json.dumps(note, indent=1) + "\n")
    print(f"Wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}.")
    print(f"Model calls used: {budget.used} of {args.max_calls}.")
    print(f"Next: uv run --extra optimize python -m optimize.evaluate --prompt {args.prompt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
