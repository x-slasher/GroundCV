"""Parallel decision (Stage 11, S11-L02): first-analysis time with `llm_parallel` 1 and 2.

Times the analyze tool on the synthetic reference CV and JD (a new CV upload, so the CV and
JD branches both run), on a fresh profile every run, so no stored extraction or embedding is
reused. Runs alternate between the limits so drift on the machine affects both alike. A short
probe first records whether two requests sent together finish sooner than one after another
(`server_parallel`); it is information only, the decision comes from the analysis times. Run it
against Ollama with `OLLAMA_NUM_PARALLEL=2`, or the comparison only measures queueing.

Rule (hard rule 13): `llm_parallel` keeps the default 2 only if the median first-analysis time
drops by at least 15%; otherwise the default becomes 1. Timings only, synthetic data only
(R48). Writes evals/reports/stage11_parallel.json.

Usage (from backend/):
  uv run python scripts/bench_parallel.py [--runs 3] [--host http://127.0.0.1:11435]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import Settings  # noqa: E402
from core.llm import OllamaClient, build_messages  # noqa: E402
from evals.metrics import REPORTS_DIR  # noqa: E402

REPORT = REPORTS_DIR / "stage11_parallel.json"
MIN_GAIN = 0.15
SERIAL_RATIO = 1.7  # two requests at once taking >= 1.7x one request: the server is serial
TODAY = date(2026, 11, 1)


@dataclass
class Result:
    host: str
    model: str
    runs: int
    probe_single_s: float = 0.0
    probe_pair_s: float = 0.0
    server_parallel: bool = False
    seconds: dict[str, list[float]] = field(default_factory=dict)
    median: dict[str, float] = field(default_factory=dict)
    gain: float = 0.0
    decision: int = 1
    reason: str = ""


def decide(median_one: float, median_two: float) -> tuple[float, int]:
    """(gain, default llm_parallel) by the S11-L02 rule."""
    gain = 1.0 - median_two / median_one if median_one > 0 else 0.0
    return gain, 2 if gain >= MIN_GAIN else 1


async def _probe(settings: Settings) -> tuple[float, float]:
    """Seconds for one short request, and for two sent together."""
    client = OllamaClient(settings.model_copy(update={"llm_parallel": 2}))
    messages = build_messages("ping", {"word": "hello"})

    async def one() -> None:
        await client.chat_raw(messages, num_predict=48, temperature=0.0)

    try:
        await one()  # load the model
        started = time.monotonic()
        await one()
        single = time.monotonic() - started
        started = time.monotonic()
        await asyncio.gather(one(), one())
        pair = time.monotonic() - started
    finally:
        await client.aclose()
    return single, pair


async def _analysis_seconds(settings: Settings, limit: int, fixtures: Any) -> float:
    from core.store.profile import Profile
    from core.store.session import MemorySessionStore
    from core.tools import ToolContext, call_tool

    client = OllamaClient(settings.model_copy(update={"llm_parallel": limit}))
    with tempfile.TemporaryDirectory(prefix="groundcv-bench-") as tmp:
        ctx = ToolContext(
            client,
            client.settings,
            Profile(client.settings, home=Path(tmp) / "home"),
            MemorySessionStore(),
            today=TODAY,
        )
        payload = {
            "jd_text": (fixtures.dir / "jd_reference.txt").read_text(encoding="utf-8"),
            "cv_path": str(fixtures.path("cv_reference")),
        }
        try:
            started = time.monotonic()
            out = await call_tool("analyze", ctx, payload)
            seconds = time.monotonic() - started
        finally:
            ctx.profile.close()
            await client.aclose()
    if not getattr(out, "ok", False):
        raise RuntimeError("the reference analysis did not finish")
    return seconds


async def run(settings: Settings, runs: int) -> Result:
    from tests.conftest import FixtureSet
    from tests.fixtures.build_fixtures import OUT, build_all

    fixtures = FixtureSet(OUT, build_all(OUT))
    result = Result(host=settings.ollama_host, model=settings.model, runs=runs)
    result.probe_single_s, result.probe_pair_s = await _probe(settings)
    result.server_parallel = result.probe_pair_s < SERIAL_RATIO * result.probe_single_s
    await _analysis_seconds(settings, 2, fixtures)  # warm-up: loads both models, not timed
    result.seconds = {"1": [], "2": []}
    for _ in range(runs):
        for limit in (1, 2):
            seconds = await _analysis_seconds(settings, limit, fixtures)
            result.seconds[str(limit)].append(round(seconds, 2))
            print(f"llm_parallel={limit}: {seconds:.1f} s", flush=True)
    result.median = {k: round(statistics.median(v), 2) for k, v in result.seconds.items()}
    result.gain, result.decision = decide(result.median["1"], result.median["2"])
    result.reason = (
        f"median {result.median['1']} s with 1, {result.median['2']} s with 2: "
        f"{result.gain:+.0%} (rule: at least {MIN_GAIN:.0%} faster to keep 2); probe: one "
        f"request {result.probe_single_s:.1f} s, two together {result.probe_pair_s:.1f} s"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--host", default="", help="Ollama on this machine (default: settings)")
    args = parser.parse_args(argv)
    if args.host:
        os.environ["OLLAMA_HOST"] = args.host
    settings = Settings()
    result = asyncio.run(run(settings, args.runs))
    REPORT.write_text(json.dumps(asdict(result), indent=1) + "\n", encoding="utf-8")
    print(result.reason)
    print(f"decision: llm_parallel default {result.decision}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
