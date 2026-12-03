"""Held-out evaluation and the adoption decision for the tuned model (Stage 9, build 8 and
amendment A1).

    uv run python -m training.evaluate --helper groundcv-ft:<tag> [--runs 3] [--gate]
    uv run python -m training.evaluate --model groundcv-ft:<tag> ...   (full replacement)

Runs the three target metrics on their held-out data, `--runs` times each, through
core/llm.py: `routing_accuracy` and `answer_mapping_v2` on the test split, `label_agreement`
on the Stage 2 eval set (job posts the generator never used). `--helper` (amendment A1)
compares the app as shipped with the app using the tuned model as GROUNDCV_HELPER_MODEL for
the three JSON prompts, and also times every call to those prompts. `--model` compares a full
replacement under the build 8 rule. Peak memory of the Ollama runners is sampled. With
`--gate`, the full live gate (`scripts/gate.sh 9 --live`) also runs with the tuned model set.
Writes evals/reports/stage9_finetune.json and docs/FINETUNE.md. One model job at a time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from core.config import get_settings
from core.llm import HELPER_PROMPTS, LLMClient, OllamaClient
from evals.metrics import METRICS, REPORTS_DIR
from training.config import ROOT, load_config

MIN_GAIN = 0.05
TOLERANCE = 0.03
RAM_LIMIT_GB = 14.0
MAX_SPEED_RATIO = 0.7  # amendment A1: the helper must be at least 30% faster per target call
REPORT_PATH = REPORTS_DIR / "stage9_finetune.json"
TEACHER_CHECK_PATH = ROOT / "training" / "data" / "teacher_check.json"
TEACHER_CHECK_JDS = 50
DOC_PATH = ROOT.parent / "docs" / "FINETUNE.md"
TARGETS = {
    "route": "routing_accuracy",
    "parse_answers": "answer_mapping_v2",
    "extract_jd": "label_agreement",
}


@dataclass
class Decision:
    adopt: bool
    reasons: list[str] = field(default_factory=list)
    gains: dict[str, float] = field(default_factory=dict)


def decide(
    runs: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    live_gate_passed: bool,
    verifier_failures: int,
    peak_ram_gb: float,
    ram_limit_gb: float = RAM_LIMIT_GB,
) -> Decision:
    """The adoption rule (hard rule 13, DECISIONS 38, Stage 9 build 8).

    `runs` maps each target metric to (base runs, tuned runs). Adopt only if at least one
    target gains at least 0.05 on the mean with no tuned run below the base mean, no other
    target drops by more than 0.03, the full live gate passes with the tuned model, no line
    fails the final verifier, and peak RAM stays under the limit."""
    reasons: list[str] = []
    gains: dict[str, float] = {}
    winners = []
    for metric, (base_runs, tuned_runs) in runs.items():
        if not base_runs or not tuned_runs:
            reasons.append(f"{metric}: no evaluation runs")
            continue
        base = statistics.mean(base_runs)
        gain = statistics.mean(tuned_runs) - base
        gains[metric] = round(gain, 4)
        if gain >= MIN_GAIN - 1e-9 and min(tuned_runs) >= base - 1e-9:
            winners.append(metric)
        elif gain < -TOLERANCE - 1e-9:
            reasons.append(f"{metric} drops by {-gain:.3f} (tolerance {TOLERANCE})")
    if not winners:
        reasons.append(f"no target gains {MIN_GAIN:+.2f} with every tuned run above the base mean")
    if not live_gate_passed:
        reasons.append("the full live gate did not pass with the tuned model")
    if verifier_failures:
        reasons.append(f"{verifier_failures} lines failed the final verifier")
    if peak_ram_gb >= ram_limit_gb:
        reasons.append(f"peak RAM {peak_ram_gb:.1f} GB is not under {ram_limit_gb:.0f} GB")
    return Decision(not reasons, reasons, gains)


def decide_helper(
    runs: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    base_seconds: float,
    helper_seconds: float,
    live_gate_passed: bool,
    verifier_failures: int,
    peak_ram_gb: float,
    ram_limit_gb: float = RAM_LIMIT_GB,
) -> Decision:
    """The helper adoption rule (Stage 9 amendment A1, DECISIONS 40).

    `runs` maps each target metric to (shipped app runs, helper runs). Adopt only if no
    metric's mean falls below the base mean by more than its tolerance (evals/metrics.py), no
    helper run falls below the base mean by more than twice it, the median seconds per target
    call is at most 0.7 times the base's, the live gate passes with the helper set, no line
    fails the final verifier, and peak RAM with both models loaded is under the limit."""
    reasons: list[str] = []
    gains: dict[str, float] = {}
    for metric, (base_runs, helper_runs) in runs.items():
        if not base_runs or not helper_runs:
            reasons.append(f"{metric}: no evaluation runs")
            continue
        tolerance = METRICS[metric].tolerance
        base = statistics.mean(base_runs)
        gain = statistics.mean(helper_runs) - base
        gains[metric] = round(gain, 4)
        if gain < -tolerance - 1e-9:
            reasons.append(f"{metric} drops by {-gain:.3f} (tolerance {tolerance})")
        elif min(helper_runs) < base - 2 * tolerance - 1e-9:
            reasons.append(f"a {metric} run ({min(helper_runs):.3f}) is far below the base mean")
    if base_seconds <= 0 or helper_seconds > MAX_SPEED_RATIO * base_seconds + 1e-9:
        ratio = helper_seconds / base_seconds if base_seconds > 0 else float("inf")
        reasons.append(
            f"median seconds per target call {helper_seconds:.2f} vs {base_seconds:.2f} "
            f"(ratio {ratio:.2f}, needs at most {MAX_SPEED_RATIO})"
        )
    if not live_gate_passed:
        reasons.append("the full live gate did not pass with the helper set")
    if verifier_failures:
        reasons.append(f"{verifier_failures} lines failed the final verifier")
    if peak_ram_gb >= ram_limit_gb:
        reasons.append(f"peak RAM {peak_ram_gb:.1f} GB is not under {ram_limit_gb:.0f} GB")
    return Decision(not reasons, reasons, gains)


# ---------------------------------------------------------------------------
# Running


class TimedClient:
    """Times every call to the helper prompts (wall clock, including retries)."""

    def __init__(self, inner: OllamaClient) -> None:
        self.inner = inner
        self.seconds: list[float] = []

    async def chat(self, prompt_name: str, *args: object, **kwargs: object) -> object:
        started = time.monotonic()
        try:
            return await self.inner.chat(prompt_name, *args, **kwargs)  # type: ignore[arg-type]
        finally:
            if prompt_name in HELPER_PROMPTS:
                self.seconds.append(time.monotonic() - started)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(texts)


class RamSampler:
    """Peak resident memory of the Ollama runner processes, sampled every second (Linux)."""

    NAMES = ("llama-server", "ollama")

    def __init__(self) -> None:
        self.peak_gb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _total(self) -> float:
        total = 0
        for status in Path("/proc").glob("[0-9]*/status"):
            try:
                text = status.read_text()
            except OSError:
                continue
            name = text.split("\n", 1)[0].split(":", 1)[-1].strip()
            if name in self.NAMES:
                for line in text.splitlines():
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
        return total / 1024 / 1024

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            self.peak_gb = max(self.peak_gb, self._total())

    def __enter__(self) -> RamSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


async def label_agreement(llm: LLMClient) -> float:
    """The Stage 2 eval set (10 synthetic job posts x 5 fixture CVs) with the configured
    reranker and thresholds, as in evals/replay_scenarios.py."""
    from core.analyze import load_configured_reranker
    from core.match import MatchConfig
    from evals.runners import run_eval
    from tests.fixtures.build_fixtures import OUT, build_all

    settings = get_settings()
    reranker = load_configured_reranker(settings)
    build_all(OUT)
    with tempfile.TemporaryDirectory(prefix="groundcv-ft-eval-") as tmp:
        reports = await run_eval(
            llm,
            settings,
            {"configured": lambda: MatchConfig.from_settings(settings, reranker)},
            fixtures_dir=OUT,
            work_dir=Path(tmp),
        )
    return float(reports["configured"].metrics["label_agreement"])


async def target_metrics(llm: LLMClient) -> dict[str, float]:
    from evals.prompt_evals import run_set

    route = await run_set(llm, "route", ["test"])
    answers = await run_set(llm, "parse_answers", ["test"])
    return {
        "routing_accuracy": route.value,
        "answer_mapping_v2": answers.value,
        "label_agreement": await label_agreement(llm),
    }


async def collect_runs(
    run_once: Callable[[int], Awaitable[dict[str, float]]], runs: int
) -> dict[str, tuple[list[float], list[float]]]:
    """`run_once(0)` measures the base, `run_once(1)` the tuned setup; alternated per run."""
    out: dict[str, tuple[list[float], list[float]]] = {m: ([], []) for m in TARGETS.values()}
    for _ in range(runs):
        for which in (0, 1):
            values = await run_once(which)
            for metric, value in values.items():
                out[metric][which].append(value)
    return out


async def teacher_check(
    teacher: LLMClient, base: LLMClient, jd_inputs: Sequence[object], n_jds: int = TEACHER_CHECK_JDS
) -> dict[str, dict]:
    """S9-L01: the teacher must be at least as good as the base on each task before its
    labels are used. `route` and `parse_answers` use their dev split; `extract_jd` uses the
    share of the first `n_jds` generated job posts whose requirements match their labels
    (the Stage 2 job posts stay held out for the final evaluation)."""
    from evals.prompt_evals import load_routing, run_set
    from training.tasks import run_input

    situations = load_routing().situations
    out: dict[str, dict] = {}
    for task in ("route", "parse_answers"):
        t = (await run_set(teacher, task, ["dev"])).value  # type: ignore[arg-type]
        b = (await run_set(base, task, ["dev"])).value  # type: ignore[arg-type]
        out[task] = {"teacher": t, "base": b, "use": t >= b}
    sample = list(jd_inputs)[:n_jds]
    scores = []
    for llm in (teacher, base):
        kept = [(await run_input(i, llm, situations)).reason == "kept" for i in sample]  # type: ignore[arg-type]
        scores.append(sum(kept) / len(kept) if kept else 0.0)
    out["extract_jd"] = {"teacher": scores[0], "base": scores[1], "use": scores[0] >= scores[1]}
    return out


def run_live_gate(model: str, variable: str = "GROUNDCV_MODEL") -> tuple[bool, int]:
    """(passed, lines failing the final verifier) for `scripts/gate.sh 9 --live` with
    `variable` (GROUNDCV_MODEL or GROUNDCV_HELPER_MODEL) set to `model`."""
    env = {**os.environ, variable: model}
    done = subprocess.run(["scripts/gate.sh", "9", "--live"], cwd=ROOT, env=env, check=False)
    tailor = REPORTS_DIR / "stage4_tailor.json"  # written by S4-L01 during the live gate
    failures = 0
    if tailor.is_file():
        failures = int(json.loads(tailor.read_text()).get("lines_failing_final_verifier", 0) or 0)
    return done.returncode == 0, failures


def write_doc(report: dict, path: Path = DOC_PATH) -> None:
    rows = "\n".join(
        f"| {metric} | {', '.join(f'{v:.3f}' for v in r['base'])} | "
        f"{', '.join(f'{v:.3f}' for v in r['tuned'])} | {r['gain']:+.3f} |"
        for metric, r in report["metrics"].items()
    )
    decision = "adopted" if report["decision"]["adopt"] else "not adopted"
    speed = ""
    if report.get("mode") == "helper":
        speed = (
            f"Median seconds per target call: shipped {report['base_seconds']:.2f}, with the "
            f"helper {report['helper_seconds']:.2f}.\n\n"
        )
    reasons = "\n".join(f"- {r}" for r in report["decision"]["reasons"]) or "- all checks passed"
    marker = "<!-- results -->"
    results = (
        f"{marker}\n## Results\n\nBase `{report['base']}`, tuned `{report['tuned']}`, "
        f"{report['runs']} runs each.\n\n| Metric | Base runs | Tuned runs | Mean gain |\n"
        f"|---|---|---|---|\n{rows}\n\n{speed}Peak runner RAM {report['peak_ram_gb']:.1f} GB "
        f"(information). Live gate with the tuned model: "
        f"{'passed' if report['live_gate_passed'] else 'not passed or not run'}.\n\n"
        f"**Decision: {decision}.**\n\n{reasons}\n"
    )
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    head = text.split(marker, 1)[0].rstrip("\n")
    path.write_text(f"{head}\n\n{results}", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the tuned model against the base.")
    parser.add_argument("--helper", default="", help="tuned model as GROUNDCV_HELPER_MODEL (A1)")
    parser.add_argument("--model", default="", help="tuned model as a full replacement")
    parser.add_argument(
        "--teacher-check",
        default="",
        metavar="TEACHER",
        help="S9-L01: compare this teacher with the untuned student and stop",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--gate", action="store_true", help="also run the live gate with it")
    args = parser.parse_args(argv)
    config = load_config()
    settings = get_settings()
    if args.teacher_check:
        from training.teach import load_inputs

        result = asyncio.run(
            teacher_check(
                OllamaClient(settings, model=args.teacher_check),
                OllamaClient(settings, model=config.base.ollama_tag),
                load_inputs("extract_jd"),
            )
        )
        TEACHER_CHECK_PATH.write_text(
            json.dumps({"teacher": args.teacher_check, "tasks": result}, indent=1) + "\n"
        )
        sys.stdout.write(json.dumps(result) + "\n")
        return 0
    if bool(args.helper) == bool(args.model):
        parser.error("give exactly one of --helper or --model (or --teacher-check)")
    tuned = args.helper or args.model
    shipped = settings.model_copy(update={"helper_model": ""})
    if args.helper:
        setups = [shipped, settings.model_copy(update={"helper_model": tuned})]
    else:
        setups = [shipped, settings.model_copy(update={"model": tuned, "helper_model": ""})]
    timings: tuple[list[float], list[float]] = ([], [])

    async def run_once(which: int) -> dict[str, float]:
        client = TimedClient(OllamaClient(setups[which]))
        try:
            return await target_metrics(client)  # type: ignore[arg-type]
        finally:
            timings[which].extend(client.seconds)
            await client.inner.aclose()

    with RamSampler() as ram:
        runs = asyncio.run(collect_runs(run_once, args.runs))
    variable = "GROUNDCV_HELPER_MODEL" if args.helper else "GROUNDCV_MODEL"
    base_s = statistics.median(timings[0]) if timings[0] else 0.0
    tuned_s = statistics.median(timings[1]) if timings[1] else 0.0

    def make_report(gate_ok: bool, failures: int) -> dict:
        common = {"live_gate_passed": gate_ok, "verifier_failures": failures,
                  "peak_ram_gb": ram.peak_gb}  # fmt: skip
        if args.helper:
            decision = decide_helper(runs, base_seconds=base_s, helper_seconds=tuned_s, **common)
        else:
            decision = decide(runs, **common)
        return {
            "mode": "helper" if args.helper else "replace",
            "base": config.main_model,
            "tuned": tuned,
            "runs": args.runs,
            "metrics": {
                m: {"base": b, "tuned": t, "gain": decision.gains.get(m, 0.0)}
                for m, (b, t) in runs.items()
            },
            "base_seconds": round(base_s, 3),
            "helper_seconds": round(tuned_s, 3),
            "peak_ram_gb": round(ram.peak_gb, 2),
            "live_gate_passed": gate_ok,
            "verifier_failures": failures,
            "decision": {"adopt": decision.adopt, "reasons": decision.reasons},
        }

    gate_ok, failures = False, 0
    if args.gate:
        # The Stage 9 live tests read this report, so a provisional one (gate not passed yet)
        # is written first; otherwise the gate run here could never pass (found 2026-12-01).
        REPORT_PATH.write_text(json.dumps(make_report(False, 0), indent=1) + "\n", "utf-8")
        gate_ok, failures = run_live_gate(tuned, variable)
    report = make_report(gate_ok, failures)
    REPORT_PATH.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    write_doc(report)
    sys.stdout.write(json.dumps(report["decision"]) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
