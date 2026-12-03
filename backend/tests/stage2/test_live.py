"""S2-L01, S2-L02 (live): the eval set with the configured model, reranker and thresholds.

One eval run is shared by both tests. Results go to evals/reports/latest.json and are compared
with evals/baseline.json when it exists (a regression fails the gate, PLAN 12.4).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from core.analyze import load_configured_reranker
from core.config import Settings
from core.llm import OllamaClient
from core.match import MatchConfig
from evals.metrics import REPORTS_DIR, compare, load_baseline
from evals.runners import EVAL_CVS, EvalReport, run_eval

pytestmark = pytest.mark.live
AGREEMENT_MIN = 0.85
RECALL_MIN = 0.90


@pytest.fixture(scope="module")
def eval_report(cv_fixtures) -> EvalReport:
    import asyncio

    settings = Settings()
    reranker = load_configured_reranker(settings)

    async def run() -> EvalReport:
        with tempfile.TemporaryDirectory(prefix="groundcv-live-eval-") as tmp:
            async with OllamaClient(settings) as llm:
                reports = await run_eval(
                    llm,
                    settings,
                    {"configured": lambda: MatchConfig.from_settings(settings, reranker)},
                    fixtures_dir=cv_fixtures.dir,
                    work_dir=Path(tmp),
                )
        return reports["configured"]

    report = asyncio.run(run())
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "latest.json").write_text(json.dumps(report.to_json(), indent=1) + "\n")
    return report


def test_s2_l01_label_agreement_per_cv(eval_report: EvalReport) -> None:
    """S2-L01: zero schema errors; label agreement >= 85% for every eval fixture CV; prints the
    median time per JD; no regression against the accepted baseline."""
    m = eval_report.metrics
    print(f"median seconds per JD: {m.get('median_seconds_per_jd', 0):.1f}")
    for cv in EVAL_CVS:
        print(f"label agreement {cv}: {m[f'label_agreement/{cv}']:.3f}")
    assert m["schema_errors"] == 0
    low = {
        cv: m[f"label_agreement/{cv}"]
        for cv in EVAL_CVS
        if m[f"label_agreement/{cv}"] < AGREEMENT_MIN
    }
    assert not low, f"agreement under {AGREEMENT_MIN}: {low}"
    baseline = load_baseline()
    if baseline is not None:
        regressions = compare(baseline, m, {"label_agreement", "recall_at_5", "schema_errors"})
        assert not regressions, "; ".join(str(r) for r in regressions)


def test_s2_l02_retrieval_recall_and_ablation(eval_report: EvalReport) -> None:
    """S2-L02: recall@5 >= 0.90; the ablation report exists. If the ablation switched the
    reranker off, this test reports instead of failing (R24)."""
    recall = eval_report.metrics["recall_at_5"]
    print(f"recall@5: {recall:.3f}")
    report = REPORTS_DIR / "stage2_ablation.md"
    assert report.is_file(), "run: uv run python -m evals.ablation"
    decision = json.loads((REPORTS_DIR / "stage2_ablation.json").read_text())["decision"]
    settings = Settings()
    assert settings.reranker == (decision["reranker"] if decision["keep"] else ""), (
        "config.reranker must follow the ablation decision"
    )
    if not decision["keep"]:
        print("reranker switched off by the ablation; reporting only (R24)")
        return
    assert recall >= RECALL_MIN
