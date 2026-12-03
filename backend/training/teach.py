"""Teacher labelling (Stage 9, builds 2 and 3).

    uv run --extra training python -m training.teach --task route [--limit N] [--yes] [--resume]

Runs every generated input of a task through the real runtime path with the teacher model
(training/tasks.py) and writes training/data/teacher/<task>.jsonl: one outcome per input,
with the kept (messages, reply) pairs and, for dropped inputs, the reason (schema, guard,
label, no_call). Prints an estimate and asks before starting; `--yes` skips the question.
Inputs whose expected labels are all in `exclude` (training/config.yaml) are written as
"excluded" without a model call; `--refilter` applies that to an existing <task>.jsonl
without running the model (the file changes, so its review must be redone).
`--resume` keeps the outcomes already in <task>.partial.jsonl (a stopped run) and labels only the
inputs it does not have yet; the finished file is <task>.jsonl and the partial file is removed.

The teacher runs in Ollama on the same machine, so the network guard allows only 127.0.0.1
(hard rule 5); on a rented GPU the only data on the machine is the committed synthetic set.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

from core.config import Settings, get_settings
from core.llm import LLMClient, OllamaClient
from evals.prompt_evals import load_routing
from optimize.guard import local_only
from training.config import DATA_DIR, check_licence, load_config
from training.tasks import TASKS, Outcome, TaskInput, load_input, run_input

INPUTS_DIR = DATA_DIR / "inputs"
TEACHER_DIR = DATA_DIR / "teacher"
DEFAULT_SECONDS_PER_CALL = 8.0  # gemma4:e4b on the i5-10500T (2026-11-29 trial); an estimate


def load_inputs(task: str, directory: Path = INPUTS_DIR) -> list[TaskInput]:
    path = directory / f"{task}.jsonl"
    return [
        load_input(task, line) for line in path.read_text(encoding="utf-8").splitlines() if line
    ]


def estimate(inputs: Sequence[TaskInput], seconds_per_call: float) -> tuple[int, float]:
    """(model calls, minutes): one call per input, more for job posts split into parts."""
    calls = sum(max(1, len(getattr(i, "text", "").split()) // 900 + 1) for i in inputs)
    return calls, calls * seconds_per_call / 60


def load_done(path: Path, inputs: Sequence[TaskInput]) -> list[Outcome]:
    """Valid outcomes of a stopped run, in input order, for inputs still in this run. A broken
    last line (the run was killed mid-write) and outcomes for other ids are left out."""
    wanted = {i.id for i in inputs}
    found: dict[str, Outcome] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                outcome = Outcome.model_validate_json(line)
            except ValueError:
                continue
            if outcome.input_id in wanted:
                found.setdefault(outcome.input_id, outcome)
    return [found[i.id] for i in inputs if i.id in found]


def is_excluded(item: TaskInput, excluded: Collection[str]) -> bool:
    """True when every expected label of the input is excluded (route inputs only: their
    `expect` is a list of intent labels)."""
    expect = getattr(item, "expect", None)
    if not excluded or not isinstance(expect, list) or not expect:
        return False
    return all(isinstance(e, str) and e.split("[")[0].split("=")[0] in excluded for e in expect)


def refilter(task: str, inputs: Sequence[TaskInput], path: Path, excluded: Collection[str]) -> int:
    """Mark the excluded inputs of an existing teacher file; returns how many changed."""
    wanted = {i.id for i in inputs if is_excluded(i, excluded)}
    lines, changed = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        outcome = Outcome.model_validate_json(line)
        if outcome.input_id in wanted and outcome.reason != "excluded":
            outcome = Outcome(task=task, input_id=outcome.input_id, reason="excluded")
            changed += 1
        lines.append(outcome.model_dump_json())
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return changed


async def teach(
    task: str,
    inputs: Sequence[TaskInput],
    llm: LLMClient,
    out: Path,
    done: Sequence[Outcome] = (),
    excluded: Collection[str] = (),
) -> Counter:
    """Write one outcome per input to `out`. Outcomes in `done` are written first as they are,
    and their inputs are not run again."""
    situations = load_routing().situations
    counts: Counter = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {o.input_id for o in done}
    with out.open("w", encoding="utf-8") as handle:
        for outcome in done:
            counts[outcome.reason] += 1
            handle.write(outcome.model_dump_json() + "\n")
        handle.flush()
        for item in inputs:
            if item.id in have:
                continue
            if is_excluded(item, excluded):
                counts["excluded"] += 1
                handle.write(
                    Outcome(task=task, input_id=item.id, reason="excluded").model_dump_json() + "\n"
                )
                continue
            outcome: Outcome = await run_input(item, llm, situations)
            counts[outcome.reason] += 1
            handle.write(outcome.model_dump_json() + "\n")
    return counts


def main(
    argv: list[str] | None = None,
    *,
    llm_factory: Callable[[Settings, str], Any] | None = None,
    ask: Callable[[str], str] = input,
) -> int:
    parser = argparse.ArgumentParser(description="Label synthetic inputs with the teacher model.")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--teacher", default="", help="Ollama tag (default: training/config.yaml)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seconds-per-call", type=float, default=DEFAULT_SECONDS_PER_CALL)
    parser.add_argument("--yes", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="keep the outcomes in <task>.partial.jsonl"
    )
    parser.add_argument(
        "--refilter", action="store_true", help="apply `exclude` to <task>.jsonl, no model"
    )
    args = parser.parse_args(argv)
    config = load_config()
    teacher = config.teacher.model_copy(
        update={"ollama_tag": args.teacher or config.teacher.ollama_tag}
    )
    if not teacher.ollama_tag:
        sys.stdout.write("No teacher model set: pass --teacher or set teacher.ollama_tag.\n")
        return 2
    check_licence(teacher, config, "teacher")
    inputs = load_inputs(args.task)[: args.limit or config.teach_per_task]
    out = TEACHER_DIR / f"{args.task}.jsonl"
    excluded = config.exclude.get(args.task, [])
    if args.refilter:
        changed = refilter(args.task, inputs, out, excluded)
        sys.stdout.write(f"{args.task}: marked {changed} input(s) excluded; review it again.\n")
        return 0
    partial = TEACHER_DIR / f"{args.task}.partial.jsonl"
    done = load_done(partial, inputs) if args.resume else []
    have = {o.input_id for o in done}
    todo = [i for i in inputs if i.id not in have and not is_excluded(i, excluded)]
    calls, minutes = estimate(todo, args.seconds_per_call)
    kept_note = f" ({len(done)} already labelled, kept)" if done else ""
    sys.stdout.write(
        f"{args.task}: {len(todo)} inputs to label{kept_note}, about {calls} model calls, "
        f"about {minutes:.0f} min with {teacher.ollama_tag}.\n"
    )
    if not args.yes and ask("Start? [y/N] ").strip().lower() not in ("y", "yes"):
        sys.stdout.write("Nothing run.\n")
        return 1
    settings = get_settings()
    factory = llm_factory or (lambda s, model: OllamaClient(s, model=model))
    with local_only():
        counts = asyncio.run(
            teach(args.task, inputs, factory(settings, teacher.ollama_tag), out, done, excluded)
        )
    if done and partial.is_file():
        partial.unlink()
    shown = ", ".join(
        f"{k} {counts.get(k, 0)}"
        for k in ("kept", "schema", "guard", "label", "no_call", "excluded")
    )
    root = DATA_DIR.parent.parent
    shown_path = out.relative_to(root) if out.is_relative_to(root) else out
    sys.stdout.write(f"Wrote {shown_path}: {shown}.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
