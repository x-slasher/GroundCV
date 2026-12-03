"""Grounding eval (PLAN 12.3, 12.4): unsupported-line recall and false rejects of the verifier
on tests/eval/grounding/pairs.jsonl, with and without the NLI layer."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.llm import LLMClient
from core.verify import NLIModel, Verdict, verify_line
from evals.metrics import ROOT

PAIRS_PATH = ROOT / "tests" / "eval" / "grounding" / "pairs.jsonl"


def load_pairs(path: Path = PAIRS_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class CountingLLM:
    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.calls = 0

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return await self.inner.chat(*args, **kwargs)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(texts)


@dataclass
class GroundingResult:
    metrics: dict[str, float] = field(default_factory=dict)
    by_type: dict[str, float] = field(default_factory=dict)
    misses: list[dict[str, Any]] = field(default_factory=list)


async def run_grounding(
    llm: LLMClient,
    nli: NLIModel | None,
    pairs: list[dict[str, Any]] | None = None,
    nli_pass: float = 0.80,
    nli_fail: float = 0.50,
) -> GroundingResult:
    pairs = pairs if pairs is not None else load_pairs()
    counting = CountingLLM(llm)
    timings: list[float] = []
    verdicts: list[tuple[dict[str, Any], Verdict]] = []
    for pair in pairs:
        started = time.monotonic()
        verdict = await verify_line(
            pair["line"], pair["facts"], counting, nli=nli, nli_pass=nli_pass, nli_fail=nli_fail,
            companies=pair.get("companies", []), level=pair.get("level"),
        )  # fmt: skip
        timings.append(time.monotonic() - started)
        verdicts.append((pair, verdict))
    unsupported = [(p, v) for p, v in verdicts if p["label"] == "unsupported"]
    supported = [(p, v) for p, v in verdicts if p["label"] == "supported"]
    result = GroundingResult()
    result.metrics["unsupported_line_recall"] = (
        sum(not v.ok for _, v in unsupported) / len(unsupported) if unsupported else 1.0
    )
    result.metrics["false_reject_rate"] = (
        sum(not v.ok for _, v in supported) / len(supported) if supported else 0.0
    )
    result.metrics["grounding_llm_calls"] = float(counting.calls)
    result.metrics["median_seconds_per_line"] = statistics.median(timings) if timings else 0.0
    for kind in sorted({p["type"] for p in pairs}):
        rows = [(p, v) for p, v in verdicts if p["type"] == kind]
        right = sum((not v.ok) == (p["label"] == "unsupported") for p, v in rows)
        result.by_type[kind] = right / len(rows)
    result.misses = [
        {"type": p["type"], "label": p["label"], "layer": v.layer}
        for p, v in verdicts
        if v.ok == (p["label"] == "unsupported")
    ]
    return result
