"""S2-T20 and eval-set checks: regression comparison, accept.py, labels, a fake eval run."""

from __future__ import annotations

import json

import yaml

from core.config import Settings
from core.llm_fake import FakeLLM
from core.match import MatchConfig
from evals import accept
from evals.metrics import compare
from evals.runners import EVAL_CVS, EVAL_DIR, align, evidence_ids, load_labels, run_eval
from tests.stage2.helpers import extract_responder, req


def test_s2_t20_regression_comparison_and_accept(tmp_path) -> None:
    """S2-T20: a metric worse than baseline beyond tolerance fails; within tolerance passes;
    accept.py refuses to update without a reason."""
    baseline = {
        "label_agreement": 0.90,
        "recall_at_5": 0.95,
        "schema_errors": 0.0,
        "median_seconds_per_jd": 100.0,
        "label_agreement/cv_x": 0.9,
    }
    ok = {
        "label_agreement": 0.885,
        "recall_at_5": 0.99,
        "schema_errors": 0.0,
        "median_seconds_per_jd": 500.0,
        "label_agreement/cv_x": 0.89,
    }
    assert compare(baseline, ok) == []  # within tolerance; timing never gates (R48)
    worse = dict(ok, label_agreement=0.85, schema_errors=1.0)
    failed = {r.name for r in compare(baseline, worse)}
    assert failed == {"label_agreement", "schema_errors"}
    assert {
        r.name for r in compare(baseline, {k: v for k, v in ok.items() if k != "recall_at_5"})
    } == {"recall_at_5"}

    report = tmp_path / "latest.json"
    report.write_text(json.dumps({"metrics": ok}))
    base_path, progress = tmp_path / "baseline.json", tmp_path / "PROGRESS.md"
    progress.write_text("# Progress\n\n## Decisions made during build\n\nx\n")
    common = ["--report", str(report), "--baseline", str(base_path), "--progress", str(progress)]
    assert accept.main(common) == 2
    assert accept.main([*common, "--reason", "   "]) == 2
    assert not base_path.exists()
    assert accept.main([*common, "--reason", "first accepted run"]) == 0
    saved = json.loads(base_path.read_text())
    assert saved["metrics"] == ok and saved["history"][0]["reason"] == "first accepted run"
    text = progress.read_text()
    assert "## Eval baseline updates" in text and "first accepted run" in text
    assert accept.main([*common, "--reason", "second run"]) == 0
    assert progress.read_text().count("## Eval baseline updates") == 1
    assert len(json.loads(base_path.read_text())["history"]) == 2


def test_eval_set_is_complete_and_evidence_exists(cv_fixtures, tmp_path) -> None:
    """10 synthetic JDs, labels for every JD and eval CV (R66), and every evidence snippet
    is real text from that CV (R23)."""
    from core.ingest.pipeline import ingest
    from core.schemas import Fact, FactBank

    jds = sorted(p.stem for p in (EVAL_DIR / "jds").glob("*.txt"))
    assert len(jds) == 10
    labels = load_labels(EVAL_DIR / "labels")
    assert {(s.jd, s.cv) for s in labels} == {(j, c) for j in jds for c in EVAL_CVS}
    texts = {}
    for cv in EVAL_CVS:
        result = ingest(cv_fixtures.path(cv), tmp_path / cv)
        texts[cv] = [r.text for r in result.region_map.regions]
    for s in labels:
        assert all(i.status in ("matched", "partial", "missing") for i in s.items)
        bank = FactBank(
            facts=[Fact(id=f"F{i}", kind="other", text=t) for i, t in enumerate(texts[s.cv])]
        )
        for item in s.items:
            if item.status != "missing" and item.evidence:
                assert evidence_ids(bank, item.evidence), (s.jd, s.cv, item.phrase)


def test_alignment_of_parsed_requirements() -> None:
    from evals.runners import LabelItem

    items = [
        LabelItem(phrase=p, status="matched")
        for p in (
            "Python",
            "Apache Airflow",
            "BigQuery or Snowflake",
            "5+ years of backend development",
            "Kafka",
        )
    ]
    reqs = [
        req("R1", "Experience with Python"),
        req("R2", "Airflow"),
        req("R3", "BigQuery or Snowflake"),
        req("R4", "5+ years backend development experience"),
        req("R5", "Docker"),
    ]
    got = {i: r.id for i, r in align(items, reqs).items()}
    assert got == {0: "R1", 1: "R2", 2: "R3", 3: "R4"}


async def test_eval_runner_with_fake_model(cv_fixtures, tmp_path) -> None:
    """The eval runner end to end on one pair with a scripted model."""
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    source = EVAL_DIR / "labels" / "backend_python__cv_single_column.yaml"
    (labels_dir / source.name).write_text(source.read_text())
    data = yaml.safe_load(source.read_text())
    fake = FakeLLM()
    fake.respond("extract_cv", extract_responder)
    fake.queue("jd_check", {"multiple": False, "titles": ["Senior Backend Engineer"]})
    categories = {
        "5+ years of backend development": "experience_years",
        "Mentoring junior engineers": "soft",
        "BSc in Computer Science or a related field": "education",
    }
    fake.queue(
        "extract_jd",
        {
            "requirements": [
                {
                    "text": i["phrase"],
                    "type": "must",
                    "category": categories.get(i["phrase"], "skill"),
                }
                for i in data["items"]
            ]
        },
    )

    def judge(messages):
        block = (
            messages[-1]["content"].split("<requirements>\n", 1)[1].split("\n</requirements>")[0]
        )
        cands = messages[-1]["content"].split("<cv_text>\n", 1)[1]
        results = []
        for line in block.splitlines():
            rid = line.split(" ", 1)[0]
            first = cands.split(f"Candidates for {rid}:\n", 1)[1].split(":", 1)[0]
            results.append(
                {"requirement_id": rid, "status": "matched", "fact_ids": [first], "note": ""}
            )
        return {"results": results}

    fake.respond("match_judge", judge)
    reports = await run_eval(
        fake,
        Settings(),
        {"plain": MatchConfig},
        labels_dir=labels_dir,
        fixtures_dir=cv_fixtures.dir,
        work_dir=tmp_path / "work",
    )
    report = reports["plain"]
    (pair,) = report.pairs
    assert pair.error == "" and len(pair.rows) == len(data["items"])
    assert all(r.got != "unparsed" for r in pair.rows)
    m = report.metrics
    assert 0 <= m["label_agreement"] <= 1 and "recall_at_5" in m and m["schema_errors"] == 0
    assert m["label_agreement/cv_single_column"] == m["label_agreement"]
    rows = {r.phrase: r for r in pair.rows}
    assert rows["Kafka"].got in ("matched", "missing")
    assert rows["Python"].got == "matched" and rows["Python"].method in ("exact", "synonym")
    assert rows["5+ years of backend development"].got == "matched"
    assert json.dumps(report.to_json())
