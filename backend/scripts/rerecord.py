"""Refresh recorded LLM responses in tests/eval/replay/ from synthetic data only (R33).

Recording scenarios are registered in `evals/replay_scenarios.py` (from Stage 2 on). Each
scenario is an async function that takes an LLM client and runs part of the pipeline on
synthetic inputs from tests/. Needs Ollama running with the configured models.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import get_settings  # noqa: E402
from core.llm import OllamaClient  # noqa: E402
from core.llm_replay import DEFAULT_REPLAY_DIR, RecordingLLM  # noqa: E402


def load_scenarios() -> dict:
    try:
        from evals.replay_scenarios import SCENARIOS
    except ImportError:
        return {}
    return dict(SCENARIOS)


async def run(names: list[str], clean: bool, out: Path) -> int:
    scenarios = load_scenarios()
    if not scenarios:
        print("No recording scenarios are registered yet (evals/replay_scenarios.py).")
        return 0
    chosen = names or sorted(scenarios)
    unknown = [n for n in chosen if n not in scenarios]
    if unknown:
        print(f"Unknown scenarios: {', '.join(unknown)}")
        return 2
    if clean:
        shutil.rmtree(out, ignore_errors=True)
    settings = get_settings()
    async with OllamaClient(settings) as client:
        recorder = RecordingLLM(client, out, embed_model=settings.embed_model)
        for name in chosen:
            print(f"Recording {name}...")
            await scenarios[name](recorder)
    print(f"Wrote {len(recorder.written)} recordings to {out}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*", help="scenario names (default: all)")
    parser.add_argument("--clean", action="store_true", help="delete old recordings first")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPLAY_DIR)
    args = parser.parse_args(argv)
    if "private" in args.out.resolve().parts:
        print("Recordings are made from synthetic data only; refusing a path in private/.")
        return 2
    return asyncio.run(run(args.scenarios, args.clean, args.out))


if __name__ == "__main__":
    raise SystemExit(main())
