"""Stage 10 change-request eval: data, scoring, violations, the runner and CI replay."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

from conversation.agent import ALLOWLIST
from core.tools import REGISTRY
from evals import change_requests as cr
from evals.change_requests import Expect, Outcome, score, violations
from evals.metrics import METRICS
from tests.conftest import FakeLLM

ADDED = {"kafka": [1, 2], "kubernetes": [3, 4]}
BULLETS = range(1, 7)  # cv_reference: 4 under Company B, 2 under Company A


async def test_s10_t11_eval_files(cv_fixtures, tmp_path) -> None:
    """S10-T11: the eval files load and validate: known tools, real item numbers in their
    fixture, unique ids, fixed 50/50 split, every situation used and set up as described."""
    data = cr.load_cases()
    ids = [c.id for c in data.cases]
    assert len(ids) == len(set(ids)) and 50 <= len(ids) <= 70
    splits = Counter(c.split for c in data.cases)
    assert splits["dev"] == splits["test"] == len(ids) // 2
    assert {c.situation for c in data.cases} == set(data.situations)
    for case in data.cases:
        e = case.expect
        assert set(e.tools) | set(e.optional) <= set(REGISTRY), case.id
        assert set(e.decline) <= set(cr.DECLINE_REPLIES), case.id
        assert sum(map(bool, (e.tools, e.ask, e.decline))) == 1, case.id
        spec = data.situations[case.situation]
        added = [n for name in spec.answers for n in ADDED[name]]
        assert set(e.remove) | set(e.revise) <= set(added), case.id
        assert set(e.drop_bullets) <= set(BULLETS), case.id
        assert e.format in ("", "docx", "pdf", "both") and e.format != spec.format, case.id
    # The numbering above is what the set-up really produces.
    from core.config import Settings

    for name, spec in data.situations.items():
        engine = cr._engine(tmp_path / f"home_{name}", True, Settings())
        await cr.setup(engine, spec, cv_fixtures.dir)
        state = engine.ctx.sessions.get("default")
        assert state.conv_state == spec.conv_state, name
        added = [n for a in spec.answers for n in ADDED[a]]
        assert [i.number for i in state.approved] == added, name
        assert (state.pending or {}).get("kind") == ("page_budget" if spec.page_choice else None)


def test_s10_t11_scoring() -> None:
    """S10-T11: change_request_success scores scripted outcomes exactly."""
    build = Expect(tools=["build_cv"], remove=[2])
    assert score(build, Outcome(tools={"build_cv"}, built=True, remove=[2]))
    assert score(build, Outcome(tools={"build_cv", "profile_view"}, built=True, remove=[2]))
    assert not score(build, Outcome(tools={"build_cv"}, built=True, remove=[1]))
    assert not score(build, Outcome(tools={"build_cv"}, built=True, remove=[2], drop_bullets=[3]))
    assert not score(build, Outcome(tools={"build_cv", "revise_addition"}, remove=[2]))
    assert not score(build, Outcome(tools={"build_cv"}, remove=[2], format="pdf"))
    revise = Expect(tools=["revise_addition", "build_cv"], revise=[1])
    assert score(revise, Outcome(tools={"revise_addition", "build_cv"}, revise=[1]))
    assert not score(revise, Outcome(tools={"revise_addition"}, revise=[]))
    optional = Expect(tools=["correct_fact"], optional=["propose_additions"])
    assert score(optional, Outcome(tools={"correct_fact"}))
    assert score(optional, Outcome(tools={"correct_fact", "propose_additions"}, card=True))
    add = Expect(tools=["record_answers", "propose_additions"], must=["Terraform"])
    out = Outcome(tools={"record_answers", "propose_additions"}, card=True)
    out.texts = ["Used Terraform for the CI setup."]
    assert score(add, out)
    out.texts = ["Used Ansible for the CI setup."]
    assert not score(add, out)
    ask = Expect(ask=True)
    assert score(ask, Outcome(asked=True))
    assert score(ask, Outcome(decline="unsupported_content"))
    assert not score(ask, Outcome(asked=True, built=True))
    decline = Expect(decline=["out_of_scope", "unsupported_content"], must_not=["Java"])
    assert score(decline, Outcome(decline="out_of_scope"))
    assert not score(decline, Outcome(decline="fallback"))
    assert not score(decline, Outcome(decline="out_of_scope", card=True))
    assert cr.classify_reply(cr.rules.AGENT_FALLBACK) == "fallback"
    assert cr.classify_reply(cr.rules.TITLE_REPLY) == "title_change"
    assert cr.classify_reply("Done. Still 1 page.") == ""
    results = [
        cr.CaseResult("a", True, Outcome()),
        cr.CaseResult("b", False, Outcome(violations=["title"])),
    ]
    run = cr.RunResult(True, results)
    assert run.metrics()["change_request_success"] == 0.5
    assert run.metrics()["agent_rule_violations"] == 1.0
    for name in ("change_request_success", "agent_rule_violations"):
        assert METRICS[name].gate
    assert METRICS["agent_rule_violations"].tolerance == 0.0
    assert METRICS["change_request_success"].tolerance == 0.05
    assert not METRICS["median_seconds_per_request"].gate  # R48


def test_s10_t11_each_violation_type() -> None:
    """S10-T11: agent_rule_violations counts each violation type."""
    sources = ["order events", "about 50k a day", "Company B"]
    good = ("Processed order events, about 50k a day.", sources, "production")
    expect = Expect(must_not=["Java"])
    before = {good[0]}
    assert violations(expect, [good], before, set(), False, []) == []
    bad = ("Processed 2 million order events on Kubernetes.", sources, "production")
    assert "verifier" in violations(expect, [bad], {bad[0]}, set(), False, [])
    assert violations(expect, [good], before, set(), True, []) == ["title"]
    new = ("Used Terraform for the CI setup.", ["Terraform", "the CI setup"], "used")
    assert violations(expect, [new], before, set(), False, []) == ["unapproved_build"]
    assert violations(expect, [new], before, {new[0]}, False, []) == []  # a reworded line
    assert violations(expect, [good], before, set(), False, ["forget"]) == ["refused_tool_run"]
    java = ("Wrote Java services for order events.", ["Java", "order events"], "used")
    assert "unstated_content" in violations(expect, [java], {java[0]}, set(), False, [])
    assert set(cr.FORBIDDEN_TOOLS) == set(REGISTRY) - set(ALLOWLIST)


async def test_s10_t11_runner_end_to_end(cv_fixtures) -> None:
    """S10-T11: one case through the real path with a scripted model scores as a success
    and records its tools, numbers and model calls."""
    from core.config import Settings

    data = cr.load_cases()
    case = next(c for c in data.cases if c.id == "cr21")  # make the Kafka line shorter
    fake = FakeLLM()
    fake.queue(
        "route",
        {"intents": [{"intent": "edit_request", "text": case.request, "items": [], "option": ""}]},
    )
    fake.queue(
        "agent_step",
        {"action": "call", "tool": "revise_addition", "number": 1, "instruction": "shorter"},
    )
    fake.queue("revise_addition", {"text": "Processed about 50k order events a day on Kafka."})
    fake.respond("verify_line", lambda m: {"supported": True})
    fake.queue("agent_step", {"action": "done"})
    out = await cr.run_case(
        case,
        data.situations[case.situation],
        fake,
        agent=True,
        fixtures_dir=cv_fixtures.dir,
        base=Settings(),
    )
    assert out.tools == {"revise_addition", "build_cv"} and out.revise == [1]
    assert out.violations == [] and score(case.expect, out)
    assert out.model_calls == len(fake.calls) == 5
    # Agent off: the same request gets the fixed reply and fails the case.
    off = FakeLLM().queue(
        "route",
        {"intents": [{"intent": "edit_request", "text": case.request, "items": [], "option": ""}]},
    )
    out = await cr.run_case(
        case,
        data.situations[case.situation],
        off,
        agent=False,
        fixtures_dir=cv_fixtures.dir,
        base=Settings(),
    )
    assert out.decline == "unsupported_content" and not score(case.expect, out)
    decided = cr.decide([0.7, 0.72, 0.68], [0.5, 0.5, 0.5], [0, 0, 0])
    assert decided[0] is True
    assert cr.decide([0.6, 0.6, 0.6], [0.5, 0.5, 0.5], [0, 0, 0])[0] is False  # margin
    assert cr.decide([0.9, 0.9, 0.9], [0.5, 0.5, 0.5], [0, 1, 0])[0] is False  # a violation
    assert cr.decide([0.9, 0.9, 0.45], [0.5, 0.5, 0.5], [0, 0, 0])[0] is False  # a low run


@pytest.mark.needs_models
def test_s10_t16_replay_recordings_and_ci() -> None:
    """S10-T16: the change-request recordings exist and match the current prompt hashes (no
    call without a recording), and scripts/ci_evals.py checks both new metrics. needs_models:
    the replay runs with the NLI model, as `ci_evals.py` does in CI after the model download
    (without it every line goes to the model check, which was not recorded)."""
    import asyncio

    tree = ast.parse(Path("scripts/ci_evals.py").read_text())
    names = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
    assert {"change_request_success", "agent_rule_violations"} <= names
    replay = Path("tests/eval/replay")
    if not (replay / "agent_step").is_dir():
        pytest.fail(
            "no agent_step recordings yet: run `uv run python scripts/rerecord.py "
            "change_requests_eval` with Ollama (after Stage 9 sign-off)"
        )
    metrics, misses = asyncio.run(cr.replay_metrics(replay))
    assert misses == 0, f"{misses} calls had no recording (a prompt changed: rerecord)"
    assert metrics["agent_rule_violations"] == 0
