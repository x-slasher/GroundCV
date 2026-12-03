"""S3-L01 (live): five scripted bulk-answer messages parsed by the real model. Every item must
be mapped correctly in at least 4 of 5 messages. The accuracy goes into
evals/reports/stage3_answers.json for the eval baseline (answer_mapping)."""

from __future__ import annotations

import asyncio
import json

import pytest

from core.config import Settings
from core.gaps import GapItem, parse_answers
from core.llm import OllamaClient
from evals.metrics import REPORTS_DIR, compare, load_baseline
from tests.stage2.helpers import req

pytestmark = pytest.mark.live

ITEMS = [
    GapItem(9, req("R5", "Team leadership", category="soft"), "partial", "Mentored two developers"),
    GapItem(10, req("R4", "Kafka"), "missing"),
    GapItem(11, req("R6", "Kubernetes in production"), "missing"),
    GapItem(12, req("R14", "Terraform", "nice"), "missing"),
]
# (message, {item: expected status}) - each message answers several items in its own order.
MESSAGES = [
    (
        "10 yes, at company B for order events, about 50k a day. 12 no. 9 i led 4 devs on the "
        "payments project",
        {10: "yes", 12: "no", 9: "yes"},
    ),
    ("no terraform. kubernetes only locally on my laptop", {12: "no", 11: "yes"}),
    (
        "For 11: we ran our services on Kubernetes in production at Company A for two years. "
        "Skip 10.",
        {11: "yes", 10: "skip"},
    ),
    (
        "I led a team of three engineers at Company B (that's 9). Never used Kafka.",
        {9: "yes", 10: "no"},
    ),
    (
        "12 - yes, I wrote Terraform modules for our AWS setup at Company A. 11 no.",
        {12: "yes", 11: "no"},
    ),
]


def test_s3_l01_bulk_answer_mapping() -> None:
    settings = Settings()

    async def run() -> list[bool]:
        results = []
        async with OllamaClient(settings) as llm:
            for message, expected in MESSAGES:
                batch = await parse_answers(message, ITEMS, llm)
                got = {a.item_number: a.status for a in batch.answers}
                got |= {n: "skip" for n in batch.skipped}
                results.append(got == expected)
                print(f"expected {expected} got {got}")
        return results

    results = asyncio.run(run())
    accuracy = sum(results) / len(results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "stage3_answers.json").write_text(
        json.dumps({"metrics": {"answer_mapping": accuracy}, "per_message": results}, indent=1)
        + "\n"
    )
    assert sum(results) >= 4, f"only {sum(results)} of 5 messages mapped correctly"
    baseline = load_baseline()
    if baseline is not None:
        regressions = compare(baseline, {"answer_mapping": accuracy}, {"answer_mapping"})
        assert not regressions, "; ".join(str(r) for r in regressions)
