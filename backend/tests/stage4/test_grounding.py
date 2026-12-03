"""Grounding eval set, S4-T24 (needs_models), S4-L01 and S4-L02 (live)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections import Counter
from pathlib import Path

import pytest

from core.config import Settings
from core.llm_fake import FakeLLM
from core.models.loader import load_registry
from evals.grounding import load_pairs, run_grounding
from evals.metrics import REPORTS_DIR, compare, load_baseline

NLI_PAIRS = [  # (premise, hypothesis, expected label)
    (
        "Used Kafka at Company B for order events.",
        "Worked with Kafka on order events.",
        "entailment",
    ),
    (
        "Built REST APIs in Python for the payments team.",
        "Wrote Python APIs for payments.",
        "entailment",
    ),
    ("Mentored two junior developers.", "Helped junior developers grow.", "entailment"),
    ("Cut build times from 50 to 20 minutes.", "Reduced build times.", "entailment"),
    (
        "Ran the on-call rotation for 40 services.",
        "Took part in on-call for services.",
        "entailment",
    ),
    ("Used Kafka at Company B for order events.", "Never used Kafka.", "contradiction"),
    (
        "Worked at Company B from 2019 to 2021.",
        "Worked at Company B from 2010 to 2012.",
        "contradiction",
    ),
    ("Managed a budget of 10k.", "Managed no budget at all.", "contradiction"),
    ("Used Docker for local testing.", "Led a team of 30 engineers at Google.", "neutral"),
    ("Wrote unit tests for the billing service.", "Holds a PhD in physics.", "neutral"),
]


def test_grounding_set_and_code_layer() -> None:
    """About 200 synthetic pairs covering paraphrases and every failure type; the code layer
    alone rejects every failure line and passes paraphrases to the next layer."""
    pairs = load_pairs()
    kinds = Counter(p["type"] for p in pairs)
    assert len(pairs) >= 200
    assert set(kinds) == {"paraphrase", "added_number", "added_skill", "changed_company",
                          "stronger_level", "changed_date"}  # fmt: skip
    fake = FakeLLM().respond("verify_line", lambda m: {"supported": True})
    result = asyncio.run(run_grounding(fake, None, pairs))
    assert result.metrics["unsupported_line_recall"] == 1.0
    assert result.metrics["false_reject_rate"] == 0.0
    assert result.metrics["grounding_llm_calls"] == kinds["paraphrase"]  # only paraphrases reach it


@pytest.mark.needs_models
def test_s4_t24_real_nli_model(no_sockets) -> None:
    """S4-T24: the real NLI model loads offline and labels 10 hand-picked pairs correctly."""
    names = [s.name for s in load_registry() if s.kind == "nli"]
    if not names:
        pytest.skip("no NLI model is registered yet (waiting for the owner's download approval)")
    from core.verify import load_nli

    for name in names:
        nli = load_nli(name)
        for premise, hypothesis, label in NLI_PAIRS:
            probs = nli.probabilities(premise, hypothesis)
            assert max(probs, key=probs.get) == label, (name, hypothesis, probs)
    assert no_sockets.attempts == []


@pytest.mark.live
def test_s4_l02_grounding_eval() -> None:
    """S4-L02: unsupported-line recall >= 95%, false rejects <= 10%, median time per line
    reported; NLI compared with model-only verification. If NLI misses its targets it is off
    (R24) and the verifier without it must still reach 95% recall."""
    from core.llm import OllamaClient
    from core.tools import load_configured_nli

    settings = Settings()

    async def run() -> dict:
        out = {}
        async with OllamaClient(settings) as llm:
            out["llm_only"] = await run_grounding(
                llm, None, nli_pass=settings.nli_pass, nli_fail=settings.nli_fail
            )
            nli = load_configured_nli(settings)
            if nli is not None:
                out["with_nli"] = await run_grounding(
                    llm, nli, nli_pass=settings.nli_pass, nli_fail=settings.nli_fail
                )
        return out

    results = asyncio.run(run())
    report = {name: {"metrics": r.metrics, "by_type": r.by_type} for name, r in results.items()}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "stage4_grounding.json").write_text(json.dumps(report, indent=1) + "\n")
    for name, r in results.items():
        print(name, json.dumps(r.metrics))
    chosen = results.get("with_nli", results["llm_only"])
    assert chosen.metrics["unsupported_line_recall"] >= 0.95
    assert chosen.metrics["false_reject_rate"] <= 0.10
    assert results["llm_only"].metrics["unsupported_line_recall"] >= 0.95
    baseline = load_baseline()
    if baseline is not None:
        regressions = compare(
            baseline, chosen.metrics, {"unsupported_line_recall", "false_reject_rate"}
        )
        assert not regressions, "; ".join(str(r) for r in regressions)


@pytest.mark.live
@pytest.mark.needs_lo
def test_s4_l01_tailor_eval_set(cv_fixtures) -> None:
    """S4-L01 (R26): tailor the 10 eval JDs against the fixture CVs with scripted answers.
    Every changed paragraph in the output corresponds to a verified, applied op; every output
    stays within the page budget. Prints the review list."""
    from evals.tailor_eval import run_tailor_eval

    settings = Settings()
    with tempfile.TemporaryDirectory(prefix="groundcv-tailor-eval-") as tmp:
        result = asyncio.run(run_tailor_eval(settings, cv_fixtures.dir, Path(tmp)))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "stage4_tailor.json").write_text(json.dumps(result.to_json(), indent=1) + "\n")
    for line in result.review_lines():
        print(line)
    assert result.unexplained == [], result.unexplained[:5]
    assert result.over_budget == []
    assert result.metrics["lines_failing_final_verifier"] == 0
    failed = [p["pair"] for p in result.pairs if p["status"] != "ok"]
    assert failed == [], failed  # every JD gets a tailored file
    baseline = load_baseline()
    if baseline is not None:
        regressions = compare(baseline, result.metrics, {"lines_failing_final_verifier"})
        assert not regressions, "; ".join(str(r) for r in regressions)
