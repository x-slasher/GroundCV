"""Held-out evaluation and the adoption decision for an optimized prompt (Stage 8, build 4-5).

Usage: uv run --extra optimize python -m optimize.evaluate --prompt route|parse_answers
       [--candidate optimize/out/<prompt>.md] [--runs 3] [--adopt]

Checks the candidate first (locked parts, leakage, token budget), then runs the `test` split
`--runs` times with the current prompt and with the candidate, both through `core/llm.py`.
Writes evals/reports/stage8_<prompt>.json and the prompt's section of
docs/PROMPT-OPTIMIZATION.md. With `--adopt`, a candidate that passes is copied to
core/prompts/<prompt>.md; the live gate must then pass with it (adoption rule), and the replay
recordings for the prompt are refreshed with scripts/rerecord.py (R33).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.budget import estimate_tokens
from core.config import Settings, get_settings
from core.llm import PROMPTS_DIR, LLMClient, load_prompt
from evals.metrics import REPORTS_DIR, ROOT
from evals.prompt_evals import EvalResult, full_answers, full_routing, run_set, select
from optimize.data import answer_variables, route_variables
from optimize.render import (
    budget_problems,
    leak_problems,
    locked_problems,
    prompt_override,
)

DOC_PATH = ROOT.parent / "docs" / "PROMPT-OPTIMIZATION.md"
OUT_DIR = ROOT / "optimize" / "out"
MIN_GAIN = 0.05
OUTPUT_TOKENS = {"route": 400, "parse_answers": 1024}
METRIC = {"route": "routing_accuracy", "parse_answers": "answer_mapping_v2"}


@dataclass
class Decision:
    adopt: bool
    reasons: list[str] = field(default_factory=list)


def decide(
    current_runs: Sequence[float],
    candidate_runs: Sequence[float],
    *,
    gate_regressions: Sequence[str] = (),
    budget: Sequence[str] = (),
    locked: Sequence[str] = (),
    leaks: Sequence[str] = (),
) -> Decision:
    """The adoption rule (hard rule 13, DECISIONS 38): mean gain of at least 0.05 on the test
    split, no candidate run below the current mean, no gated-metric regression, within the
    token budget, locked parts unchanged, no leakage."""
    reasons = [*locked, *leaks, *budget, *(f"gate: {r}" for r in gate_regressions)]
    if not current_runs or not candidate_runs:
        reasons.append("no evaluation runs")
        return Decision(False, reasons)
    base = statistics.mean(current_runs)
    gain = statistics.mean(candidate_runs) - base
    if gain < MIN_GAIN - 1e-9:
        reasons.append(f"mean gain {gain:+.3f} is below {MIN_GAIN:+.2f}")
    worst = min(candidate_runs)
    if worst < base - 1e-9:
        reasons.append(f"a candidate run ({worst:.3f}) is below the current mean ({base:.3f})")
    return Decision(not reasons, reasons)


def largest_variables(prompt: str) -> dict[str, str]:
    """The biggest variable set any eval case produces for this prompt (all splits)."""
    if prompt == "route":
        data = full_routing()
        sets = [route_variables(c, data.situations) for c in data.cases]
    else:
        answers = full_answers()
        sets = [answer_variables(c, answers.item_sets) for c in answers.cases]
    return max(sets, key=lambda v: sum(len(x) for x in v.values()))


def split_messages(prompt: str, split: str) -> list[str]:
    data = full_routing() if prompt == "route" else full_answers()
    return [c.message for c in select(data.cases, [split])]


def check_candidate(prompt: str, current: str, candidate: str, settings: Settings) -> dict:
    return {
        "locked": locked_problems(current, candidate),
        "leaks": leak_problems(
            current, candidate, split_messages(prompt, "train"), split_messages(prompt, "test")
        ),
        "budget": budget_problems(
            current,
            candidate,
            largest_variables(prompt),
            OUTPUT_TOKENS[prompt],
            settings.num_ctx,
            settings.chars_per_token,
        ),
    }


async def run_test_split(prompt: str, llm: LLMClient, text: str | None = None) -> EvalResult:
    if text is None:
        return await run_set(llm, prompt, ["test"])  # type: ignore[arg-type]
    with prompt_override(prompt, text):
        return await run_set(llm, prompt, ["test"])  # type: ignore[arg-type]


async def evaluate(
    prompt: str, candidate: str, llm: LLMClient, runs: int, settings: Settings
) -> dict:
    current = load_prompt(prompt)
    checks = check_candidate(prompt, current, candidate, settings)
    current_runs: list[float] = []
    candidate_runs: list[float] = []
    seconds: dict[str, list[float]] = {"current": [], "candidate": []}
    if not any(checks.values()):
        for _ in range(runs):
            for label, text, bucket in (
                ("current", None, current_runs),
                ("candidate", candidate, candidate_runs),
            ):
                start = time.perf_counter()
                result = await run_test_split(prompt, llm, text)
                calls = max(len(result.results), 1)
                seconds[label].append((time.perf_counter() - start) / calls)
                bucket.append(result.value)
    decision = decide(current_runs, candidate_runs, **checks)
    return {
        "prompt": prompt,
        "metric": METRIC[prompt],
        "current_runs": current_runs,
        "candidate_runs": candidate_runs,
        "current_mean": statistics.mean(current_runs) if current_runs else None,
        "candidate_mean": statistics.mean(candidate_runs) if candidate_runs else None,
        "fixed_tokens": {
            "current": estimate_tokens(current, settings.chars_per_token),
            "candidate": estimate_tokens(candidate, settings.chars_per_token),
        },
        "median_seconds_per_case": {
            k: statistics.median(v) if v else None for k, v in seconds.items()
        },
        "checks": checks,
        "decision": asdict(decision),
        "candidate_sha256": hashlib.sha256(candidate.encode("utf-8")).hexdigest(),
        "adopted": False,
    }


def doc_section(report: dict) -> str:
    def runs(values: list[float]) -> str:
        return ", ".join(f"{v:.3f}" for v in values) or "not run"

    decision = report["decision"]
    verdict = "passes the held-out rule" if decision["adopt"] else "not adopted"
    if report.get("adopted"):
        verdict = "adopted (the live gate must pass with it)"
    lines = [
        f"## {report['prompt']}",
        "",
        f"Metric `{report['metric']}` on the test split, {len(report['current_runs'])} runs each.",
        "",
        "| Prompt | Runs | Mean | Fixed tokens | Median s per case |",
        "|---|---|---|---|---|",
    ]
    for label in ("current", "candidate"):
        mean = report[f"{label}_mean"]
        secs = report["median_seconds_per_case"][label]
        lines.append(
            f"| {label} | {runs(report[f'{label}_runs'])} | "
            f"{'' if mean is None else f'{mean:.3f}'} | {report['fixed_tokens'][label]} | "
            f"{'' if secs is None else f'{secs:.1f}'} |"
        )
    lines += ["", f"**Decision: {verdict}.**"]
    if decision["reasons"]:
        lines.append(" ".join(f"{r}." for r in decision["reasons"]))
    return "\n".join(lines) + "\n"


def write_doc(section: str, prompt: str, path: Path = DOC_PATH) -> None:
    header = (
        "# Prompt optimization\n\nWritten by `optimize/evaluate.py` (Stage 8). Synthetic eval "
        "data only. A tuned prompt is adopted only if it beats the current one on the held-out "
        "test split (mean gain of at least 0.05, no run below the current mean) and the live "
        "gate passes with it. Timings are informational (R48).\n"
    )
    text = path.read_text(encoding="utf-8") if path.is_file() else header
    start = text.find(f"\n## {prompt}\n")
    if start == -1:
        text = text.rstrip("\n") + "\n\n" + section
    else:
        end = text.find("\n## ", start + 1)
        end = len(text) if end == -1 else end
        text = text[: start + 1] + section + text[end:]
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None, *, llm: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, choices=("route", "parse_answers"))
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--adopt", action="store_true")
    args = parser.parse_args(argv)
    path = args.candidate or OUT_DIR / f"{args.prompt}.md"
    if not path.is_file():
        print(f"No candidate at {path}. Run optimize.run first.")
        return 2
    candidate = path.read_text(encoding="utf-8")
    settings = get_settings()

    async def go() -> dict:
        if llm is not None:
            return await evaluate(args.prompt, candidate, llm, args.runs, settings)
        from core.llm import OllamaClient

        async with OllamaClient(settings) as client:
            return await evaluate(args.prompt, candidate, client, args.runs, settings)

    report = asyncio.run(go())
    if report["decision"]["adopt"] and args.adopt:
        (PROMPTS_DIR / f"{args.prompt}.md").write_text(candidate, encoding="utf-8")
        report["adopted"] = True
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"stage8_{args.prompt}.json").write_text(json.dumps(report, indent=1) + "\n")
    write_doc(doc_section(report), args.prompt)
    print(doc_section(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
