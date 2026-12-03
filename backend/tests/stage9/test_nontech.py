"""Non-tech eval set (owner's request after the real-CV report, 2026-11-29: about half the
real CVs are not in tech, while the main eval set is tech-only). Its own job posts, labels and
CVs in tests/eval/nontech/; the reviewed tech set and its baseline stay as they are."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import yaml

from core.ingest.pipeline import ingest
from core.synonyms import tokens
from evals.metrics import NONTECH_BASELINE_PATH, compare, load_baseline
from evals.runners import NONTECH_CVS, NONTECH_DIR, load_labels

STATUSES = {"matched", "partial", "missing"}
# Pairs where nothing should match: they catch false matches across fields.
NEGATIVE_PAIRS = {("teacher_maths", "cv_student"), ("sales_account_exec", "cv_marketing")}
GATED = {"label_agreement", "recall_at_5", "schema_errors"}


def _flat(text: str) -> str:
    return " " + " ".join(tokens(text)) + " "


def test_nontech_labels_are_consistent(cv_fixtures, tmp_path) -> None:
    """Every label file names a job post and a non-tech fixture CV; every phrase is in the job
    post word for word; every evidence snippet is in the CV; statuses are valid; each pair has
    something matched and something missing, so it measures both directions."""
    labels = load_labels(NONTECH_DIR / "labels")
    assert len(labels) == 10
    cv_text: dict[str, str] = {}
    for name in NONTECH_CVS:
        result = ingest(cv_fixtures.path(name), tmp_path / name)
        cv_text[name] = _flat(" ".join(r.text for r in result.region_map.non_empty()))
    for label in labels:
        jd = (NONTECH_DIR / "jds" / f"{label.jd}.txt").read_text(encoding="utf-8")
        assert label.cv in NONTECH_CVS
        statuses = {i.status for i in label.items}
        assert statuses <= STATUSES and "missing" in statuses
        if (label.jd, label.cv) not in NEGATIVE_PAIRS:
            assert "matched" in statuses, (label.jd, label.cv)
        for item in label.items:
            assert item.phrase in jd, (label.jd, item.phrase)
            for snippet in item.evidence:
                assert _flat(snippet) in cv_text[label.cv], (label.cv, snippet)
    for path in (NONTECH_DIR / "labels").glob("*.yaml"):
        assert "draft" in yaml.safe_load(path.read_text())


@pytest.mark.live
async def test_nontech_eval_runs_live() -> None:
    """Live: the non-tech set runs end to end with the configured model and writes
    evals/reports/nontech_eval.json. Once a non-tech baseline is accepted
    (`evals.accept --baseline evals/baseline_nontech.json`), no regression against it."""
    from core.analyze import load_configured_reranker
    from core.config import get_settings
    from core.llm import OllamaClient
    from core.match import MatchConfig
    from evals.metrics import REPORTS_DIR
    from evals.runners import run_eval
    from tests.fixtures.build_fixtures import OUT, build_all

    settings = get_settings()
    reranker = load_configured_reranker(settings)
    build_all(OUT)
    with tempfile.TemporaryDirectory(prefix="groundcv-nontech-") as tmp:
        async with OllamaClient(settings) as llm:
            reports = await run_eval(
                llm,
                settings,
                {"configured": lambda: MatchConfig.from_settings(settings, reranker)},
                labels_dir=NONTECH_DIR / "labels",
                jds_dir=NONTECH_DIR / "jds",
                only_cvs=NONTECH_CVS,
                fixtures_dir=OUT,
                work_dir=Path(tmp),
            )
    report = reports["configured"]
    (REPORTS_DIR / "nontech_eval.json").write_text(json.dumps(report.to_json(), indent=1) + "\n")
    print(f"non-tech label agreement: {report.metrics['label_agreement']:.3f}")
    assert report.metrics["schema_errors"] == 0
    assert all(not p.error for p in report.pairs)
    baseline = load_baseline(NONTECH_BASELINE_PATH)
    if baseline is not None:
        regressions = compare(baseline, report.metrics, GATED)
        assert not regressions, "; ".join(str(r) for r in regressions)


def test_nontech_baseline_is_kept_apart() -> None:
    """The non-tech baseline (accepted after the owner's label review, 2026-12-03) lives in
    its own file with every gated metric and one agreement per CV; the tech baseline holds no
    non-tech numbers, so neither set can overwrite the other's label_agreement."""
    nontech = load_baseline(NONTECH_BASELINE_PATH)
    assert nontech is not None, "accept a baseline into evals/baseline_nontech.json"
    assert set(nontech) >= GATED
    assert {f"label_agreement/{cv}" for cv in NONTECH_CVS} <= set(nontech)
    tech = load_baseline() or {}
    assert not any(name.endswith(tuple(NONTECH_CVS)) for name in tech)


# ---------------------------------------------------------------------------
# Fixes found by the first non-tech eval run (2026-11-29)


def _bank(roles: list[tuple[str, str, str, list[str]]]):
    from core.schemas import Fact, FactBank

    facts = []
    for i, (title, start, end, bullets) in enumerate(roles):
        rid = f"r{i}"
        facts.append(Fact(id=rid, kind="role", text=f"{title}, Example Ltd, {start} to {end}",
                          title=title, company="Example Ltd", start=start, end=end))  # fmt: skip
        facts += [Fact(id=f"{rid}b{j}", kind="bullet", text=b, role_id=rid)
                  for j, b in enumerate(bullets)]  # fmt: skip
    return FactBank(facts=facts)


def _years(text: str, bank) -> str:
    from datetime import date

    from core.schemas import Requirement
    from core.years import evaluate_years

    req = Requirement(id="R1", text=text, type="must", category="experience_years")
    return evaluate_years(req, bank, date(2026, 11, 1)).status


def test_vendor_name_kept_when_the_rest_is_an_ordinary_word() -> None:
    """ "Google Analytics" no longer becomes "analytics" (it matched a student's "Data
    Analytics" degree, a skill they do not have); distinctive products still lose the vendor."""
    from core.keys import skill_key

    assert skill_key("Google Analytics") == "google analytics"
    assert skill_key("Google Ads") == "google ads"
    assert skill_key("Microsoft Word") == "microsoft word"
    assert skill_key("Apache Kafka") == "kafka"
    assert skill_key("Microsoft Excel") == "excel"
    assert skill_key("Adobe Illustrator") == "illustrator"
    assert skill_key("Google Cloud") == "gcp"


def test_years_subject_matches_by_stem() -> None:
    """ "3+ years of teaching experience" counts "Mathematics Teacher" roles (it was missing
    for eight years of teaching)."""
    bank = _bank([("Mathematics Teacher", "Sep 2018", "Jul 2020", []),
                  ("Mathematics Teacher", "Sep 2020", "Present", [])])  # fmt: skip
    assert _years("3+ years of teaching experience", bank) == "matched"
    assert _years("3+ years of nursing experience", bank) == "missing"


def test_role_requirements_count_job_titles_not_bullets() -> None:
    """ "2+ years in an operations role" ignores a sales bullet about "operations leaders";
    a skill subject such as Python still counts bullets."""
    bank = _bank([("Account Executive", "Mar 2021", "Present",
                   ["Run product demos with finance and operations leaders.",
                    "Automated reports in Python."])])  # fmt: skip
    assert _years("2+ years in an operations role", bank) == "missing"
    assert _years("2+ years of Python", bank) == "matched"
    analyst = _bank([("Data Analyst", "Jul 2018", "Mar 2021", [])])
    assert _years("2+ years of experience as a data analyst", analyst) == "matched"


def test_stems_do_not_count_in_bullets() -> None:
    """ "Designed social graphics" in a bullet is not graphic design experience."""
    bank = _bank([("Marketing Assistant", "Jul 2020", "Mar 2022",
                   ["Designed social graphics and banners in Canva."])])  # fmt: skip
    assert _years("2+ years of graphic design experience", bank) == "missing"
