"""Stage 8 live tests: S8-L01, S8-L02. Synthetic data only; Ollama with the configured model."""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics

import pytest

from core.config import Settings
from core.llm import PROMPTS_DIR, OllamaClient
from evals.metrics import REPORTS_DIR, compare, load_baseline
from evals.prompt_evals import run_set
from optimize.evaluate import decide

pytestmark = pytest.mark.live
RUNS = 3
SCOPE = {"routing_accuracy", "answer_mapping_v2"}


def test_s8_l01_current_prompts_on_the_test_split() -> None:
    """S8-L01: the routing and answer evals on the test split with the current prompts, 3
    runs each; routing_accuracy and answer_mapping_v2 within tolerance of the baseline. Writes
    evals/reports/stage8_current.json (the report evals/accept.py reads)."""

    async def run() -> dict:
        out: dict = {"runs": {}, "errors": {}, "failed_cases": {}}
        async with OllamaClient(Settings()) as llm:
            for prompt in ("route", "parse_answers"):
                values, errors, failed = [], 0, set()
                for _ in range(RUNS):
                    result = await run_set(llm, prompt, ["test"])
                    values.append(result.value)
                    errors += result.errors
                    failed |= {r.id for r in result.results if not r.ok}
                out["runs"][result.metric] = values
                out["errors"][result.metric] = errors
                out["failed_cases"][result.metric] = sorted(failed)
        return out

    out = asyncio.run(run())
    metrics = {name: statistics.mean(values) for name, values in out["runs"].items()}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "stage8_current.json").write_text(
        json.dumps({"metrics": metrics, **out}, indent=1) + "\n"
    )
    print(json.dumps({"metrics": metrics, **out}, indent=1))
    assert all(e == 0 for e in out["errors"].values()), out["errors"]
    baseline = load_baseline()
    if baseline is not None:
        regressions = compare(baseline, metrics, SCOPE)
        assert not regressions, "; ".join(str(r) for r in regressions)


@pytest.mark.parametrize("prompt", ["route", "parse_answers"])
def test_s8_l02_optimization_decision_recorded(prompt: str) -> None:
    """S8-L02: the optimization result for each target prompt was evaluated on the test split,
    the decision follows the adoption rule, and an adopted prompt is the file in core/prompts.
    (The optimization run itself is outside the gate: optimize.run, then optimize.evaluate.)"""
    path = REPORTS_DIR / f"stage8_{prompt}.json"
    assert path.is_file(), f"no decision recorded for {prompt}: run optimize.run and evaluate"
    report = json.loads(path.read_text(encoding="utf-8"))
    again = decide(report["current_runs"], report["candidate_runs"], **report["checks"])
    assert again.adopt == report["decision"]["adopt"]
    assert again.reasons == report["decision"]["reasons"]
    if report["adopted"]:
        assert report["decision"]["adopt"]
        text = (PROMPTS_DIR / f"{prompt}.md").read_text(encoding="utf-8")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == report["candidate_sha256"]
