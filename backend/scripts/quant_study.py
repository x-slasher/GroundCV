"""Quantization study (Stage 7, PLAN 12.1): eval quality, speed and memory per model tag.

For each model tag it runs, on synthetic data only:
  - the Stage 2 eval (label agreement, recall@5, schema errors, seconds per JD,
    prompt-eval seconds), and
  - the Stage 3 answer-mapping set (5 bulk-answer messages),
and records tokens per second and memory: Ollama's own figure for the loaded model
(/api/ps) and the runner's peak resident memory (VmHWM in /proc).

Then it writes docs/PERFORMANCE.md with one row per tag and a recommendation. A tag is
recommended over the current default only if every gated metric is within baseline tolerance
(evals/baseline.json) and it is faster or uses less memory (hard rule 13). Changing the default
stays a separate, explicit step (core/config.py and evals/accept.py).

Model downloads happen only after asking (shows the size when known); --yes skips the question.
Developer tool: never part of the app at run time.

Usage:
  uv run python scripts/quant_study.py --tags gemma4:e4b,gemma4:e4b-it-q8_0 [--yes]
  uv run python scripts/quant_study.py --dry-run --tags ...
  uv run python scripts/quant_study.py --replay tests/eval/replay --tags a,b   (CI/tests)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from core.config import Settings, get_settings  # noqa: E402
from evals.metrics import compare, load_baseline  # noqa: E402

DEFAULT_OUT = ROOT.parent / "docs" / "PERFORMANCE.md"
REPORT_JSON = ROOT / "evals" / "reports" / "stage7_quant.json"
# Download sizes shown before asking (same figures as docs/SETUP.md). Other tags: Ollama shows
# the size when the download starts, and the question says so.
KNOWN_SIZES = {
    "gemma4:e4b": "6.6 GB",
    "qwen3.5:4b": "3.3 GB",
}
STUDY_SCOPE = {"label_agreement", "recall_at_5", "schema_errors", "answer_mapping"}


@dataclass
class TagResult:
    tag: str
    metrics: dict[str, float] = field(default_factory=dict)
    prompt_tps: float | None = None
    eval_tps: float | None = None
    model_mem_gb: float | None = None  # Ollama's size for the loaded model (/api/ps)
    runner_peak_gb: float | None = None  # VmHWM of the runner process
    quantization: str = ""
    seconds: float = 0.0
    error: str = ""


# ---------------------------------------------------------------------------
# Machine and Ollama


def machine() -> dict[str, str]:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram = ""
    try:
        kb = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))  # type: ignore[union-attr]
        ram = f"{kb / 1024 / 1024:.0f} GB"
    except (OSError, AttributeError):
        pass
    gpu = ""
    if shutil.which("lspci"):
        out = subprocess.run(["lspci"], capture_output=True, text=True).stdout
        gpu = next((x.split(": ", 1)[-1] for x in out.splitlines() if " VGA " in x), "")
    return {"cpu": cpu, "cores": str(os.cpu_count() or ""), "ram": ram, "gpu": gpu}


def installed_tags(settings: Settings) -> dict[str, str]:
    """Installed tag -> quantization level."""
    data = httpx.get(f"{settings.ollama_host}/api/tags", timeout=10).json()
    return {
        m["name"]: (m.get("details") or {}).get("quantization_level", "")
        for m in data.get("models", [])
    }


def ask(question: str, yes: bool) -> bool:
    if yes:
        return True
    try:
        reply = input(f"{question} [y/N] ")
    except EOFError:
        return False
    return reply.strip().lower() in ("y", "yes")


def ensure_model(tag: str, settings: Settings, args: argparse.Namespace) -> bool:
    if tag in installed_tags(settings):
        return True
    size = KNOWN_SIZES.get(tag, "size shown when the download starts")
    if args.dry_run:
        print(f"  Would download {tag} ({size}).")
        return False
    if not ask(f"  Download {tag} ({size})?", args.yes):
        print(f"  Skipped {tag}.")
        return False
    return subprocess.run(["ollama", "pull", tag]).returncode == 0


def unload_chat_models(settings: Settings) -> list[str]:
    """Unload every loaded model except the embedding model (keep_alive 0), so the next model
    has the memory to itself. Two 4B builds do not fit together in 14 GB (the first live study
    run was OOM-killed loading the Q8 build while the default was still loaded)."""
    unloaded = []
    try:
        loaded = httpx.get(f"{settings.ollama_host}/api/ps", timeout=10).json().get("models", [])
        for m in loaded:
            name = m.get("name") or m.get("model", "")
            if not name or name == settings.embed_model:
                continue
            httpx.post(
                f"{settings.ollama_host}/api/generate",
                json={"model": name, "keep_alive": 0},
                timeout=60,
            )
            unloaded.append(name)
    except (httpx.HTTPError, ValueError):
        pass
    return unloaded


def ollama_memory(settings: Settings, tag: str) -> tuple[float | None, float | None]:
    """(model size in memory from /api/ps, runner peak RSS) in GB."""
    model_gb = runner_gb = None
    try:
        for m in httpx.get(f"{settings.ollama_host}/api/ps", timeout=10).json().get("models", []):
            if m.get("name") == tag or m.get("model") == tag:
                model_gb = round(m.get("size", 0) / 1e9, 2)
        blobs = [
            line.split()[-1]
            for line in httpx.post(
                f"{settings.ollama_host}/api/show", json={"model": tag}, timeout=10
            )
            .json()
            .get("modelfile", "")
            .splitlines()
            if line.startswith("FROM ")
        ]
    except (httpx.HTTPError, ValueError):
        return model_gb, None
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            # The runner is `ollama runner` in older releases and `llama-server` since 0.40.
            if not blobs or blobs[0] not in cmd:
                continue
            match = re.search(r"VmHWM:\s+(\d+)", (proc / "status").read_text())
        except OSError:
            continue
        if match:
            runner_gb = round(int(match.group(1)) / 1024 / 1024, 2)
    return model_gb, runner_gb


# ---------------------------------------------------------------------------
# Measuring


class StatsLLM:
    """Collects token rates from the Ollama client's per-call stats."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.embed_model = getattr(inner, "embed_model", "")
        self.prompt_tps: list[float] = []
        self.eval_tps: list[float] = []

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        result = await self.inner.chat(*args, **kwargs)
        stats = getattr(self.inner, "last_stats", None)
        if stats is not None and stats.prompt_eval_duration_s > 0:
            self.prompt_tps.append(stats.prompt_eval_count / stats.prompt_eval_duration_s)
        if stats is not None and stats.eval_duration_s > 0:
            self.eval_tps.append(stats.eval_count / stats.eval_duration_s)
        return result

    @property
    def last_stats(self) -> Any:
        """Passed through, so the eval runner's timing wrapper still sees the per-call stats
        (without it the report's prompt-eval column was empty)."""
        return getattr(self.inner, "last_stats", None)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(texts)


async def measure(tag: str, llm: Any, settings: Settings) -> TagResult:
    from core.analyze import load_configured_reranker
    from core.gaps import parse_answers
    from core.match import MatchConfig
    from evals.runners import run_eval
    from tests.fixtures.build_fixtures import OUT, build_all
    from tests.stage3.test_live import ITEMS, MESSAGES

    result = TagResult(tag)
    started = time.monotonic()
    wrapped = StatsLLM(llm)
    reranker = load_configured_reranker(settings)
    build_all(OUT)
    with tempfile.TemporaryDirectory(prefix="groundcv-quant-") as tmp:
        reports = await run_eval(
            wrapped,
            settings,
            {"configured": lambda: MatchConfig.from_settings(settings, reranker)},
            fixtures_dir=OUT,
            work_dir=Path(tmp),
        )
    result.metrics = dict(reports["configured"].metrics)
    correct = 0
    for message, expected in MESSAGES:
        try:
            batch = await parse_answers(message, ITEMS, wrapped)
        except Exception as exc:  # noqa: BLE001 - one failed message counts as wrong
            print(f"  answer mapping failed ({type(exc).__name__})")
            continue
        got = {a.item_number: a.status for a in batch.answers}
        got |= {n: "skip" for n in batch.skipped}
        correct += got == expected
    result.metrics["answer_mapping"] = correct / len(MESSAGES)
    if wrapped.prompt_tps:
        result.prompt_tps = round(statistics.median(wrapped.prompt_tps), 1)
    if wrapped.eval_tps:
        result.eval_tps = round(statistics.median(wrapped.eval_tps), 1)
    result.seconds = round(time.monotonic() - started, 1)
    return result


# ---------------------------------------------------------------------------
# Recommendation and report


def acceptable(result: TagResult, baseline: dict[str, float] | None) -> list[str]:
    if result.error:
        return [result.error]
    if baseline is None:
        return []
    return [str(r) for r in compare(baseline, result.metrics, STUDY_SCOPE)]


def recommend(
    results: list[TagResult], default: str, baseline: dict[str, float] | None
) -> tuple[str, str]:
    """(tag, reason). Stays with the default unless another tag passes every gated metric
    and is faster or uses less memory."""
    by_tag = {r.tag: r for r in results}
    base = by_tag.get(default)
    ok = [r for r in results if not acceptable(r, baseline)]
    if base is None or base not in ok:
        if not ok:
            return default, "No tag passed the eval gates; keep the current default."
        best = min(ok, key=lambda r: r.metrics.get("median_seconds_per_jd", float("inf")))
        return best.tag, "The current default was not measured or failed; this tag passed."
    better = []
    for r in ok:
        if r is base:
            continue
        faster = r.metrics.get("median_seconds_per_jd", float("inf")) < base.metrics.get(
            "median_seconds_per_jd", float("inf")
        )
        smaller = (r.model_mem_gb or float("inf")) < (base.model_mem_gb or float("inf"))
        if faster or smaller:
            better.append(r)
    if not better:
        return default, "No other tag passed the eval gates and was faster or smaller."
    best = min(better, key=lambda r: r.metrics.get("median_seconds_per_jd", float("inf")))
    return best.tag, "Passes every eval gate and is faster or uses less memory than the default."


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}g}"


def render(
    results: list[TagResult],
    info: dict[str, str],
    default: str,
    baseline: dict[str, float] | None,
    replay: bool,
) -> str:
    tag, reason = recommend(results, default, baseline)
    lines = [
        "# Performance",
        "",
        "Written by `scripts/quant_study.py` (Stage 7). Synthetic eval data only. Timings are",
        "informational and never gate (R48); quality metrics are compared with",
        "`evals/baseline.json`.",
        "",
        "## Machine",
        "",
        f"- CPU: {info.get('cpu') or 'unknown'} ({info.get('cores') or '?'} logical cores)",
        f"- RAM: {info.get('ram') or 'unknown'}",
        f"- GPU: {info.get('gpu') or 'none found'} (Ollama runs on the CPU here)",
        "",
        "## Results",
        "",
    ]
    if replay:
        lines += ["Replay run (recorded model replies): timings and memory are not real.", ""]
    lines += [
        "| Tag | Quant | Label agreement | Recall@5 | Answer mapping | Schema errors "
        "| s per JD | Prompt-eval s | Prompt tok/s | Output tok/s | Model memory GB "
        "| Runner peak GB | Gates |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        m = r.metrics
        problems = acceptable(r, baseline)
        lines.append(
            f"| `{r.tag}` | {r.quantization or 'n/a'} | {_fmt(m.get('label_agreement'))} "
            f"| {_fmt(m.get('recall_at_5'))} | {_fmt(m.get('answer_mapping'))} "
            f"| {_fmt(m.get('schema_errors'))} | {_fmt(m.get('median_seconds_per_jd'))} "
            f"| {_fmt(m.get('median_prompt_eval_seconds'))} | {_fmt(r.prompt_tps)} "
            f"| {_fmt(r.eval_tps)} | {_fmt(r.model_mem_gb)} | {_fmt(r.runner_peak_gb)} "
            f"| {'pass' if not problems else 'fail'} |"
        )
    lines += ["", "## Recommendation", "", f"`{tag}`: {reason}", ""]
    failures = [(r.tag, acceptable(r, baseline)) for r in results if acceptable(r, baseline)]
    if failures:
        lines += ["Gate failures:", ""]
        for name, problems in failures:
            lines += [f"- `{name}`: " + "; ".join(problems)]
        lines.append("")
    lines += [
        "Changing the default model is a separate step: update `core/config.py` and",
        "DECISIONS.md, then accept the new baseline with `evals/accept.py`.",
        "",
    ]
    return "\n".join(lines)


async def study(args: argparse.Namespace) -> int:
    settings = get_settings()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] or [settings.model]
    baseline = load_baseline()
    print(f"Quantization study: {', '.join(tags)}")
    if args.dry_run:
        print("Steps per tag: check it is installed (ask before downloading), run the Stage 2")
        print("eval and the answer-mapping set, read memory from Ollama, write the report.")
    results: list[TagResult] = []
    for tag in tags:
        print(f"- {tag}")
        if args.replay is not None:
            from core.llm_replay import ReplayLLM

            if args.dry_run:
                continue
            result = await measure(tag, ReplayLLM(args.replay, settings.embed_model), settings)
            results.append(result)
            continue
        if not ensure_model(tag, settings, args) or args.dry_run:
            continue
        from core.llm import OllamaClient

        tag_settings = settings.model_copy(update={"model": tag})
        unload_chat_models(settings)
        try:
            async with OllamaClient(tag_settings) as llm:
                result = await measure(tag, llm, tag_settings)
        except Exception as exc:  # noqa: BLE001 - recorded in the report
            result = TagResult(tag, error=f"run failed ({type(exc).__name__})")
        result.quantization = installed_tags(settings).get(tag, "")
        result.model_mem_gb, result.runner_peak_gb = ollama_memory(settings, tag)
        print(f"  done in {result.seconds:.0f} s")
        results.append(result)
    if args.dry_run or not results:
        print("Dry run: nothing downloaded or measured." if args.dry_run else "Nothing measured.")
        return 0
    text = render(results, machine(), settings.model, baseline, args.replay is not None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    if args.replay is None:
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps([asdict(r) for r in results], indent=1) + "\n")
    print(f"Report written to {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tags", default="", help="comma-separated Ollama tags")
    parser.add_argument("--dry-run", action="store_true", help="print the steps only")
    parser.add_argument("--yes", action="store_true", help="download without asking")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--replay", type=Path, default=None, help="recorded replies (tests)")
    return asyncio.run(study(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
