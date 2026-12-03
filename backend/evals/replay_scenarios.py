"""Recording scenarios for scripts/rerecord.py (R33). Synthetic data only.

`stage2_eval` runs the Stage 2 eval set (10 synthetic job posts x 5 fixture CVs) with the
configured model, reranker and thresholds, so every model reply it needs is recorded.
`routing_eval` and `answers_eval` (Stage 8) run the routing and gap-answer eval sets on their
test split, which is what scripts/ci_evals.py replays.
"""

from __future__ import annotations

import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path

from core.analyze import load_configured_reranker
from core.config import get_settings
from core.llm import LLMClient
from core.match import MatchConfig
from evals.runners import run_eval


async def stage2_eval(llm: LLMClient) -> None:
    from tests.fixtures.build_fixtures import OUT, build_all

    settings = get_settings()
    reranker = load_configured_reranker(settings)
    build_all(OUT)
    with tempfile.TemporaryDirectory(prefix="groundcv-record-") as tmp:
        await run_eval(
            llm,
            settings,
            {"configured": lambda: MatchConfig.from_settings(settings, reranker)},
            fixtures_dir=OUT,
            work_dir=Path(tmp),
        )


async def routing_eval(llm: LLMClient) -> None:
    from evals.prompt_evals import run_set

    await run_set(llm, "route", ["test"])


async def answers_eval(llm: LLMClient) -> None:
    from evals.prompt_evals import run_set

    await run_set(llm, "parse_answers", ["test"])


async def change_requests_eval(llm: LLMClient) -> None:
    """Stage 10: the change-request eval, test split, agent on (replayed by ci_evals)."""
    from evals.change_requests import load_cases, run_cases, select

    data = load_cases()
    await run_cases(llm, select(data.cases, ["test"]), data.situations, agent=True)


SCENARIOS: dict[str, Callable[[LLMClient], Awaitable[None]]] = {
    "stage2_eval": stage2_eval,
    "routing_eval": routing_eval,
    "answers_eval": answers_eval,
    "change_requests_eval": change_requests_eval,
}
