"""Stage 2 retrieval ablation (PLAN 12.2): embeddings only, BM25 + embeddings, + reranker.

    uv run python -m evals.ablation            # needs Ollama and the reranker models

1. Runs "embeddings only" and "BM25 + embeddings" (no reranker: the model judges every item
   that code cannot decide).
2. For each installed reranker, scores the same candidates and tunes `rerank_low` and
   `rerank_high` on the eval set by simulation: above high matched, below low missing, in
   between the model's judgement from step 1.
3. Confirms the best reranker with a real run at the tuned thresholds.
4. Keeps the reranker only if it improves label agreement, or cuts judge calls by at least
   30% without lowering agreement (S2-L02, R24).

Writes evals/reports/stage2_ablation.md, stage2_ablation.json and latest.json (the chosen
configuration, ready for evals/accept.py).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import get_settings  # noqa: E402
from core.llm import LLMClient, OllamaClient  # noqa: E402
from core.llm_replay import call_key  # noqa: E402
from core.match import JUDGE_BATCH_MAX, MatchConfig, Retriever  # noqa: E402
from core.models.loader import is_installed, load_registry  # noqa: E402
from core.retrieval.dense import EmbeddingCache  # noqa: E402
from core.retrieval.rerank import load_reranker, rerank_top  # noqa: E402
from evals.metrics import REPORTS_DIR  # noqa: E402
from evals.runners import (  # noqa: E402
    EVAL_CVS,
    EVAL_DIR,
    EvalReport,
    TimedLLM,
    load_labels,
    prepare,
    run_config,
)

GRID = [round(x * 0.05, 2) for x in range(1, 20)]
CUT_NEEDED = 0.30


class MemoLLM:
    """Reuses replies for identical calls (same prompt, inputs and temperature)."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.memo: dict[tuple[str, str, str], Any] = {}
        self.hits = 0

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Any = None,
        temperature: float = 0.1,
        **kwargs: Any,
    ) -> Any:
        key = (prompt_name, *call_key(prompt_name, messages, schema, temperature))
        if key in self.memo:
            self.hits += 1
            return self.memo[key]
        result = await self.inner.chat(prompt_name, messages, schema, temperature, **kwargs)
        self.memo[key] = result
        return result

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(texts)

    @property
    def last_stats(self) -> Any:
        return getattr(self.inner, "last_stats", None)


@dataclass
class Simulated:
    low: float
    high: float
    agreement: float
    judge_calls: int


def simulate(
    base: EvalReport, scores: dict[tuple[str, str, str], float], low: float, high: float
) -> Simulated:
    """Agreement and judge calls if items judged in `base` were first decided by score."""
    total = agreed = 0
    band: dict[tuple[str, str], int] = defaultdict(int)
    for pair in base.pairs:
        for row in pair.rows:
            total += 1
            if row.got in ("unparsed", "error"):
                continue
            key = (pair.jd, pair.cv, row.requirement_id)
            if key not in scores or not base.judged.get(key, {}).get("judged"):
                agreed += row.expected == row.got
                continue
            s = scores[key]
            status = "matched" if s > high else "missing" if s < low else row.got
            if low <= s <= high:
                band[(pair.jd, pair.cv)] += 1
            agreed += row.expected == status
    calls = sum(math.ceil(n / JUDGE_BATCH_MAX) for n in band.values())
    return Simulated(low, high, agreed / total if total else 0.0, calls)


def tune(base: EvalReport, scores: dict[tuple[str, str, str], float]) -> Simulated:
    best: Simulated | None = None
    for low in GRID:
        for high in GRID:
            if high <= low:
                continue
            sim = simulate(base, scores, low, high)
            if best is None or (sim.agreement, -sim.judge_calls) > (
                best.agreement,
                -best.judge_calls,
            ):
                best = sim
    assert best is not None
    return best


async def rerank_scores(
    name: str, base: EvalReport, prepared: Any, llm: LLMClient, cache: EmbeddingCache
) -> tuple[dict[tuple[str, str, str], float], float]:
    """Best reranker score for every item the model judged in `base`; and seconds taken."""
    reranker = load_reranker(name)
    out: dict[tuple[str, str, str], float] = {}
    started = time.monotonic()
    for (jd, cv, rid), info in base.judged.items():
        if not info["judged"]:
            continue
        bank = prepared.banks[cv]
        requirement = next(r for r in prepared.requirements[jd] if r.id == rid)
        retriever = await Retriever(bank, llm, cache, MatchConfig()).prepare()
        ranked = await retriever.fused(requirement)
        head = [(fid, retriever.text(fid)) for fid in ranked]
        scored = rerank_top(reranker, requirement.text, head)
        out[(jd, cv, rid)] = scored[0][1] if scored else 0.0
    return out, time.monotonic() - started


def row_line(name: str, report: EvalReport) -> str:
    m = report.metrics
    return (
        f"| {name} | {m.get('label_agreement', 0):.3f} | {m.get('recall_at_5', 0):.3f} | "
        f"{int(m.get('judge_calls', 0))} | {m.get('median_seconds_per_jd', 0):.1f} |"
    )


async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    labels = [s for s in load_labels(EVAL_DIR / "labels") if s.cv in EVAL_CVS]
    if args.jds:
        labels = [s for s in labels if s.jd in args.jds]
    from tests.fixtures.build_fixtures import OUT, build_all

    build_all(OUT)
    rerankers = [s.name for s in load_registry() if s.kind == "reranker" and is_installed(s.name)]
    cache = EmbeddingCache()
    with tempfile.TemporaryDirectory(prefix="groundcv-ablation-") as tmp:
        async with OllamaClient(settings) as client:
            llm = TimedLLM(MemoLLM(client))
            print(f"Preparing {len(labels)} pairs...", flush=True)
            prepared = await prepare(
                llm,
                settings,
                labels,
                jds_dir=EVAL_DIR / "jds",
                fixtures_dir=OUT,
                work_dir=Path(tmp),
                cache=cache,
            )
            reports: dict[str, EvalReport] = {}
            for name, make in (
                ("embeddings only", lambda: MatchConfig(use_bm25=False)),
                ("BM25 + embeddings", MatchConfig),
            ):
                print(f"Running: {name}", flush=True)
                reports[name] = await run_config(name, make, llm, settings, labels, prepared, cache)
            base = reports["BM25 + embeddings"]
            tuned: dict[str, tuple[Simulated, float]] = {}
            for name in rerankers:
                print(f"Scoring with reranker {name}", flush=True)
                scores, seconds = await rerank_scores(name, base, prepared, llm, cache)
                tuned[name] = (tune(base, scores), seconds)
            chosen = None
            if tuned:
                chosen = max(
                    tuned,
                    key=lambda n: (tuned[n][0].agreement, -tuned[n][0].judge_calls, -tuned[n][1]),
                )
                sim = tuned[chosen][0]
                reranker = load_reranker(chosen)
                print(f"Confirming {chosen} at low={sim.low} high={sim.high}", flush=True)

                def with_reranker() -> MatchConfig:
                    return MatchConfig(reranker=reranker, rerank_low=sim.low, rerank_high=sim.high)

                label = f"+ reranker ({chosen})"
                reports[label] = await run_config(
                    label, with_reranker, llm, settings, labels, prepared, cache
                )
    base_m = reports["BM25 + embeddings"].metrics
    keep = False
    if chosen:
        rr = reports[f"+ reranker ({chosen})"].metrics
        better = rr["label_agreement"] > base_m["label_agreement"] + 1e-9
        cut = 1 - rr["judge_calls"] / base_m["judge_calls"] if base_m["judge_calls"] else 0.0
        keep = better or (
            cut >= CUT_NEEDED and rr["label_agreement"] >= base_m["label_agreement"] - 1e-9
        )
    final = reports[f"+ reranker ({chosen})"] if keep else reports["BM25 + embeddings"]

    if keep and chosen:
        sim = tuned[chosen][0]
        decision = f"keep the reranker `{chosen}` (rerank_low={sim.low}, rerank_high={sim.high})."
    else:
        decision = (
            "switch the reranker off: it neither improved agreement nor cut judge calls by "
            "30% without lowering agreement."
        )
    tuning_rows = [
        f"| {n} | {s.low} | {s.high} | {s.agreement:.3f} | {s.judge_calls} | {sec:.1f} |"
        for n, (s, sec) in tuned.items()
    ]
    lines = [
        "# Stage 2 retrieval ablation",
        "",
        f"Eval set: {len(labels)} pairs ({len({s.jd for s in labels})} synthetic job posts x "
        f"{len({s.cv for s in labels})} fixture CVs), model `{settings.model}`, embeddings "
        f"`{settings.embed_model}`. Same extracted facts and parsed requirements for every row.",
        "",
        "| Configuration | Label agreement | Recall@5 | Judge calls | Median s per pair |",
        "|---|---|---|---|---|",
        *[row_line(n, r) for n, r in reports.items()],
        "",
        "Reranker threshold tuning (simulated on the BM25 + embeddings judgements):",
        "",
        "| Reranker | low | high | Simulated agreement | Simulated judge calls | Scoring s |",
        "|---|---|---|---|---|---|",
        *tuning_rows,
        "",
        f"Decision: {decision}",
        f"Identical model calls reused across configurations: {llm.inner.hits}.",
    ]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "stage2_ablation.md").write_text("\n".join(lines) + "\n")
    tuning = {
        n: {
            "low": s.low,
            "high": s.high,
            "agreement": s.agreement,
            "judge_calls": s.judge_calls,
            "seconds": sec,
        }
        for n, (s, sec) in tuned.items()
    }
    payload = {
        "reports": {n: r.to_json() for n, r in reports.items()},
        "tuning": tuning,
        "decision": {"keep": keep, "reranker": chosen if keep else ""},
    }
    (REPORTS_DIR / "stage2_ablation.json").write_text(json.dumps(payload, indent=1) + "\n")
    latest = final.to_json()
    latest["metrics"] = dict(final.metrics)
    if llm.prompt_eval_s:
        import statistics

        latest["metrics"]["median_prompt_eval_seconds"] = statistics.median(llm.prompt_eval_s)
    latest["metrics"]["schema_errors"] += float(llm.schema_errors)
    (REPORTS_DIR / "latest.json").write_text(json.dumps(latest, indent=1) + "\n")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jds", nargs="*", help="only these job posts (for a quick check)")
    return asyncio.run(main_async(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
