"""CI evals without Ollama (PLAN 12.4, R33): compare with evals/baseline.json.

1. Replay eval: the Stage 2 eval set through the full pipeline, with every model reply and
   embedding served from tests/eval/replay/ (recorded on synthetic data). No Ollama, no network.
2. Prompt replay evals (Stage 8): the routing and gap-answer eval sets (test split) with the
   `route` and `parse_answers` replies served from the same recordings.
3. Change-request eval (Stage 10): the test split with the agent loop on, every reply served
   from the recordings; a call with no recording is an error. Runs once its metrics are in
   the baseline.
4. Offline grounding eval: the verifier on tests/eval/grounding/ with the NLI model only; a call
   to a language model is an error.

Exits 1 when a gate metric is worse than the baseline beyond its tolerance.

Usage: uv run python scripts/ci_evals.py [--baseline evals/baseline.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analyze import load_configured_reranker  # noqa: E402
from core.config import get_settings  # noqa: E402
from core.llm import LLMError  # noqa: E402
from core.llm_replay import DEFAULT_REPLAY_DIR, ReplayLLM  # noqa: E402
from core.match import MatchConfig  # noqa: E402
from evals.grounding import run_grounding  # noqa: E402
from evals.metrics import BASELINE_PATH, compare, load_baseline  # noqa: E402
from evals.runners import run_eval  # noqa: E402

REPLAY_SCOPE = {"label_agreement", "recall_at_5", "schema_errors"}
PROMPT_SCOPE = {"routing_accuracy", "answer_mapping_v2"}
GROUNDING_SCOPE = {"unsupported_line_recall", "false_reject_rate"}
CHANGE_SCOPE = {"change_request_success", "agent_rule_violations"}


class NoModel:
    """The offline grounding eval must not reach a language model."""

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        raise LLMError("The offline grounding eval called a language model.")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise LLMError("The offline grounding eval asked for embeddings.")


async def replay_metrics(replay_dir: Path) -> dict[str, float]:
    from tests.fixtures.build_fixtures import OUT, build_all

    settings = get_settings()
    reranker = load_configured_reranker(settings)
    build_all(OUT)
    llm = ReplayLLM(replay_dir, embed_model=settings.embed_model)
    with tempfile.TemporaryDirectory(prefix="groundcv-replay-") as tmp:
        reports = await run_eval(
            llm,
            settings,
            {"configured": lambda: MatchConfig.from_settings(settings, reranker)},
            fixtures_dir=OUT,
            work_dir=Path(tmp),
        )
    return reports["configured"].metrics


async def prompt_metrics(replay_dir: Path) -> dict[str, float]:
    """routing_accuracy and answer_mapping_v2 on the test split, from recordings (R33)."""
    from evals.prompt_evals import run_set

    llm = ReplayLLM(replay_dir, embed_model=get_settings().embed_model)
    out = {}
    for prompt in ("route", "parse_answers"):
        result = await run_set(llm, prompt, ["test"])  # type: ignore[arg-type]
        out[result.metric] = result.value
    return out


async def change_metrics(replay_dir: Path) -> tuple[dict[str, float], int]:
    from evals.change_requests import replay_metrics as change_replay

    return await change_replay(replay_dir)


async def grounding_metrics() -> dict[str, float] | None:
    from core.tools import load_configured_nli

    nli = load_configured_nli(get_settings())
    if nli is None:
        return None
    return (await run_grounding(NoModel(), nli)).metrics  # type: ignore[arg-type]


async def main_async(args: argparse.Namespace) -> int:
    baseline = load_baseline(args.baseline)
    if baseline is None:
        print(f"No baseline at {args.baseline}.")
        return 1
    replay = await replay_metrics(args.replay)
    prompts = await prompt_metrics(args.replay)
    # Compared once the metrics are in the baseline (after the first live run and
    # evals/accept.py); S10-T16 checks the recordings themselves.
    changes: dict[str, float] | None = None
    misses = 0
    if CHANGE_SCOPE & set(baseline):
        changes, misses = await change_metrics(args.replay)
    grounding = await grounding_metrics()
    problems = [str(r) for r in compare(baseline, replay, REPLAY_SCOPE)]
    problems += [str(r) for r in compare(baseline, prompts, PROMPT_SCOPE)]
    if changes is not None:
        problems += [str(r) for r in compare(baseline, changes, CHANGE_SCOPE)]
    if misses:
        problems.append(f"change requests: {misses} model calls had no recording")
    if grounding is not None:
        problems += [str(r) for r in compare(baseline, grounding, GROUNDING_SCOPE)]
    print(
        json.dumps(
            {"replay": replay, "prompts": prompts, "changes": changes, "grounding": grounding},
            indent=1,
            sort_keys=True,
        )
    )
    for problem in problems:
        print(f"REGRESSION {problem}")
    print("CI evals: " + ("FAILED" if problems else "OK"))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY_DIR)
    return asyncio.run(main_async(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
