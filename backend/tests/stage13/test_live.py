"""S13-L01: the described eval set with the configured model."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

MIN_AGREEMENT = 0.80


@pytest.mark.live
async def test_s13_l01_described_job_posts() -> None:
    """S13-L01: job posts that describe skills run with no schema errors and agree with the
    labels on at least 0.80 of the items (0.60 before Stage 13). Writes
    evals/reports/described_eval.json."""
    from core.analyze import load_configured_reranker
    from core.config import get_settings
    from core.llm import OllamaClient
    from core.match import MatchConfig
    from evals.metrics import REPORTS_DIR
    from evals.runners import DESCRIBED_CVS, DESCRIBED_DIR, run_eval
    from tests.fixtures.build_fixtures import OUT, build_all

    settings = get_settings()
    reranker = load_configured_reranker(settings)
    build_all(OUT)
    with tempfile.TemporaryDirectory(prefix="groundcv-described-") as tmp:
        async with OllamaClient(settings) as llm:
            reports = await run_eval(
                llm,
                settings,
                {"configured": lambda: MatchConfig.from_settings(settings, reranker)},
                labels_dir=DESCRIBED_DIR / "labels",
                jds_dir=DESCRIBED_DIR / "jds",
                only_cvs=DESCRIBED_CVS,
                fixtures_dir=OUT,
                work_dir=Path(tmp),
            )
    report = reports["configured"]
    (REPORTS_DIR / "described_eval.json").write_text(json.dumps(report.to_json(), indent=1) + "\n")
    print(f"described label agreement: {report.metrics['label_agreement']:.3f}")
    assert report.metrics["schema_errors"] == 0 and all(not p.error for p in report.pairs)
    assert report.metrics["label_agreement"] >= MIN_AGREEMENT
