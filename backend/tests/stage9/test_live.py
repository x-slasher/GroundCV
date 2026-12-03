"""Stage 9 live tests S9-L01 to S9-L03. They read what the one-off runs wrote (teacher check,
the tuned model in Ollama, the evaluation report). Generation, teaching, training and export
run outside the gate, on the owner's go-ahead (docs/FINETUNE.md)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from core.config import get_settings
from core.llm import OllamaClient, build_messages
from evals.prompt_evals import load_routing
from tests.stage0.helpers import Ping
from training.dataset import collect
from training.evaluate import REPORT_PATH, TEACHER_CHECK_PATH, decide, decide_helper
from training.tasks import TASKS, run_input
from training.teach import load_inputs

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[2]


def _tuned_tag() -> str:
    assert REPORT_PATH.is_file(), "no evaluation report: run training.evaluate --helper <tag>"
    return json.loads(REPORT_PATH.read_text())["tuned"]


def test_s9_l01_teacher_not_worse_than_base() -> None:
    """S9-L01: the teacher check ran; a task is used only if the teacher is at least as good as
    the base on it, and the dataset leaves out the others."""
    assert TEACHER_CHECK_PATH.is_file(), "no teacher check: run training.evaluate --teacher-check"
    tasks = json.loads(TEACHER_CHECK_PATH.read_text())["tasks"]
    assert set(tasks) == set(TASKS)
    for result in tasks.values():
        assert result["use"] == (result["teacher"] >= result["base"])
    assert any(r["use"] for r in tasks.values()), "the teacher beats the base on no task"
    _examples, held = collect([t for t in TASKS if not tasks[t]["use"]])
    assert all("teacher not better" in reason for reason in held.values())


async def test_s9_l02_tuned_model_answers_and_returns_valid_json() -> None:
    """S9-L02: the tuned model in the local Ollama answers the ping check and gives
    schema-valid JSON for every target prompt on 5 fixed inputs."""
    client = OllamaClient(get_settings(), model=_tuned_tag())
    try:
        reply = await client.chat("ping", build_messages("ping", {"word": "ready"}), Ping)
        assert isinstance(reply, Ping) and reply.ok
        situations = load_routing().situations
        for task in TASKS:
            for item in load_inputs(task)[:5]:
                outcome = await run_input(item, client, situations)
                assert outcome.reason != "schema", f"{task} {item.id}: no valid JSON"
    finally:
        await client.aclose()


def test_s9_l03_decision_follows_the_rule() -> None:
    """S9-L03: the recorded decision follows the adoption rule (amendment A1 for a helper);
    if adopted, the configured helper (or model) is the tuned one (owner decision 5: set
    locally) and the replay recordings match the current prompts and model."""
    report = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.is_file() else None
    assert report, "no evaluation report: run training.evaluate --helper <tag> --gate"
    runs = {m: (r["base"], r["tuned"]) for m, r in report["metrics"].items()}
    common = {
        "live_gate_passed": report["live_gate_passed"],
        "verifier_failures": report["verifier_failures"],
        "peak_ram_gb": report["peak_ram_gb"],
    }
    helper = report.get("mode") == "helper"
    if helper:
        again = decide_helper(
            runs,
            base_seconds=report["base_seconds"],
            helper_seconds=report["helper_seconds"],
            **common,
        )
    else:
        again = decide(runs, **common)
    assert again.adopt == report["decision"]["adopt"]
    assert again.reasons == report["decision"]["reasons"]
    if report["decision"]["adopt"]:
        configured = get_settings().helper_model if helper else get_settings().model
        assert configured == report["tuned"]
        done = subprocess.run([sys.executable, "scripts/ci_evals.py"], cwd=ROOT, check=False)
        assert done.returncode == 0
