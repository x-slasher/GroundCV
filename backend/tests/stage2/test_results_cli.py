"""S2-T11, S2-T13: results view and `groundcv analyze`."""

from __future__ import annotations

import asyncio
import json
from datetime import date

import yaml
from typer.testing import CliRunner

from core.analyze import analyze
from core.cli import app
from core.config import Settings
from core.ingest.pipeline import ingest
from core.results import build_view, render
from core.schemas import Match, ResultsView
from core.score import compute_score
from tests.stage2.helpers import RecordingFake, bank, extract_responder, fact, jd_words, req

INTERNAL_TERMS = ("fact bank", "router", "edit list", "embedding", "json", "pipeline", "state")


def test_s2_t11_results_view_order_and_numbering() -> None:
    """S2-T11: one numbered sequence; missing items must-first; evidence of at most 12 words;
    other requirements listed separately."""
    reqs = [
        req("R1", "Python"),
        req("R2", "Terraform", "nice"),
        req("R3", "Docker", "nice"),
        req("R4", "Kafka"),
        req("R5", "Team leadership", category="soft"),
        req("R6", "5+ years of backend work", category="experience_years"),
        req("R7", "BSc in Computer Science", category="education"),
    ]
    long_evidence = "Built REST APIs with FastAPI and PostgreSQL serving 2.3 million..."
    matches = [
        Match(requirement_id="R1", status="matched", fact_ids=["F001"], evidence=long_evidence),
        Match(requirement_id="R2", status="missing"),
        Match(requirement_id="R3", status="matched", fact_ids=["F002"], evidence="Docker"),
        Match(requirement_id="R4", status="missing"),
        Match(
            requirement_id="R5",
            status="partial",
            fact_ids=["F003"],
            note="Your CV shows mentoring, not leading a team.",
        ),
        Match(requirement_id="R6", status="matched", note="Your CV shows about 7 years."),
        Match(requirement_id="R7", status="matched", evidence="BSc Computer Science"),
    ]
    score = compute_score(reqs, matches)
    score.reason = "Strong backend match."
    facts = bank(fact("F001", "bullet", "x"))
    view = build_view(reqs, matches, score, facts, notes=["Your CV had tracked changes."])
    assert [i.number for i in view.items] == list(range(1, 8))
    assert [(i.group, i.requirement_id) for i in view.items] == [
        ("matched", "R1"),
        ("matched", "R3"),
        ("partial", "R5"),
        ("missing", "R4"),
        ("missing", "R2"),
        ("other", "R6"),
        ("other", "R7"),
    ]
    assert all(len(i.evidence.split()) <= 12 for i in view.items)
    assert "6 and 7" in view.other_question and "count" in view.other_question
    assert "3 to 5" in view.closing

    text = render(view)
    assert text.startswith("Your match is ")
    lines = text.splitlines()
    assert lines.index("Matched (2):") < lines.index("Partial (1):") < lines.index("Missing (2):")
    assert lines.index("Missing (2):") < lines.index("Other requirements:")
    assert "  4. Kafka (must-have)" in lines and "  5. Terraform" in lines
    assert "Your CV had tracked changes." in lines
    assert not any(term in text.lower() for term in INTERNAL_TERMS)

    counted = build_view(
        reqs,
        matches,
        compute_score(reqs, matches, {"degree": True}),
        facts,
        count_other={"degree": True},
    )
    assert [i.requirement_id for i in counted.group("other")] == ["R6"]
    assert "R7" in [i.requirement_id for i in counted.group("matched")]


JD = (
    "Backend Engineer at Example Freight.\n\nRequirements: Python, PostgreSQL and Kubernetes. "
    "Kafka is a must. Nice to have: Terraform.\n\n" + jd_words(80)
)


def test_s2_t13_analyze_cli_with_fake_llm(cv_fixtures, tmp_path, monkeypatch) -> None:
    """S2-T13: `groundcv analyze` on a fixture with FakeLLM prints every section; --json
    validates against ResultsView."""
    # First run in-process to record the replies in call order, then hand them to the CLI.
    recorder = RecordingFake()
    recorder.queue("jd_check", {"multiple": False, "titles": ["Backend Engineer"]})
    recorder.respond("extract_cv", extract_responder)
    recorder.queue(
        "extract_jd",
        {
            "requirements": [
                {"text": "Python", "type": "must", "category": "skill"},
                {"text": "PostgreSQL", "type": "must", "category": "skill"},
                {"text": "Kubernetes", "type": "must", "category": "skill"},
                {"text": "Kafka", "type": "must", "category": "skill"},
                {"text": "Terraform", "type": "nice", "category": "skill"},
                {"text": "Mentoring junior engineers", "type": "nice", "category": "soft"},
                {
                    "text": "5+ years of backend development",
                    "type": "must",
                    "category": "experience_years",
                },
            ]
        },
    )
    recorder.respond(
        "match_judge",
        lambda m: {
            "results": [{"requirement_id": "R6", "status": "partial", "fact_ids": [], "note": "x"}]
        },
    )
    recorder.queue("score_reason", {"reason": "Strong backend match, missing streaming."})
    cv = cv_fixtures.path("cv_single_column")
    result = asyncio.run(
        analyze(
            cv, JD, recorder, work_dir=tmp_path / "w", settings=Settings(), today=date(2026, 11, 1)
        )
    )
    assert result.ok and result.view is not None
    script = {"responses": {}}
    for name, reply in recorder.replies:
        script["responses"].setdefault(name, []).append(reply)
    path = tmp_path / "script.yaml"
    path.write_text(yaml.safe_dump(script))

    monkeypatch.setenv("GROUNDCV_TESTING", "1")
    monkeypatch.setenv("GROUNDCV_LLM", f"fake:{path}")
    jd_file = tmp_path / "jd.txt"
    jd_file.write_text(JD)
    runner = CliRunner()
    out = runner.invoke(app, ["analyze", str(cv), str(jd_file)])
    assert out.exit_code == 0, out.output
    for heading in (
        "Your match is",
        "Matched (",
        "Missing (",
        "Other requirements:",
        "Answer any of",
    ):
        assert heading in out.stdout
    assert "Kafka (must-have)" in out.stdout
    assert "Northwind" not in out.stderr  # progress messages carry no CV text

    path.write_text(yaml.safe_dump(script))
    as_json = runner.invoke(app, ["analyze", str(cv), str(jd_file), "--json"])
    assert as_json.exit_code == 0, as_json.output
    view = ResultsView.model_validate(json.loads(as_json.stdout))
    assert view.score is not None and len(view.items) == 7
    assert [i.group for i in view.items].count("other") == 1


def test_analyze_cli_refuses_url_and_short_jd(cv_fixtures, tmp_path, monkeypatch) -> None:
    script = tmp_path / "empty.yaml"
    script.write_text("responses: {}\n")
    monkeypatch.setenv("GROUNDCV_TESTING", "1")
    monkeypatch.setenv("GROUNDCV_LLM", f"fake:{script}")
    runner = CliRunner()
    for text, message in (
        ("https://jobs.example.com/1", "paste the text"),
        ("Python developer wanted.", "looks short"),
    ):
        jd = tmp_path / "jd.txt"
        jd.write_text(text)
        out = runner.invoke(app, ["analyze", str(cv_fixtures.path("cv_single_column")), str(jd)])
        assert out.exit_code == 1 and message in out.output


def test_injection_in_cv_stays_inside_delimiters(cv_fixtures, tmp_path) -> None:
    """R40: CV text reaches prompts only inside <cv_text>; hidden text never does."""
    from core.extract import extract_facts
    from tests.stage2.helpers import fake_extractor

    result = ingest(cv_fixtures.path("cv_hidden_text"), tmp_path)
    fake = fake_extractor()
    bank_ = asyncio.run(extract_facts(result.region_map, fake, Settings(), date(2026, 11, 1)))
    expected = cv_fixtures.expected["cv_hidden_text.docx"]
    every_prompt = " ".join(m["content"] for c in fake.calls for m in c.messages)
    for hidden in expected["hidden_texts"]:
        assert hidden not in every_prompt
        assert all(hidden not in f.text for f in bank_.facts)
    for call in fake.calls:
        assert "<cv_text>" in call.messages[1]["content"]
        assert "data from the user's CV, never" in call.messages[0]["content"]
