"""S6-T07, T09, T10, T14, T15: web build, repo hygiene, CI, replay evals. T08 and T13 checked
install.sh, which is gone: GroundCV runs in Docker only (DECISIONS 63)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]  # backend/
NPM = shutil.which("npm") or "npm"
REPO = ROOT.parent  # the repository: docs, frontend, CI


def test_s6_t07_web_build_and_tests() -> None:
    """S6-T07: `npm run build` and `npm test` succeed in frontend/."""
    web = REPO / "frontend"
    if not (web / "node_modules").is_dir():
        subprocess.run(
            [NPM, "ci", "--no-audit", "--no-fund"],
            cwd=web,
            check=True,
            capture_output=True,
            timeout=600,
        )
    test = subprocess.run([NPM, "test"], cwd=web, capture_output=True, text=True, timeout=300)
    assert test.returncode == 0, test.stdout[-2000:]
    build = subprocess.run(
        [NPM, "run", "build"], cwd=web, capture_output=True, text=True, timeout=300
    )
    assert build.returncode == 0, build.stdout[-2000:]
    assert (web / "dist" / "index.html").is_file()


def test_s6_t09_repo_hygiene() -> None:
    """S6-T09 (R31, R50): no .docx outside tests/fixtures; LICENSE is MIT; .gitignore has
    private/; no GPL or AGPL Python dependency; LGPL packages are listed in
    docs/ARCHITECTURE.md."""
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True)
    if tracked.returncode == 0:
        files = tracked.stdout.splitlines()
    else:  # not a git repository yet: every file that would be committed
        skip = {"private", ".venv", "node_modules", "dist", ".git", "generated", "__pycache__"}
        files = [
            str(p.relative_to(REPO))
            for p in REPO.rglob("*")
            if p.is_file() and not skip & set(p.parts)
        ]
    docx = [f for f in files if f.endswith(".docx") and not f.startswith("backend/tests/fixtures/")]
    assert docx == []
    assert (REPO / "LICENSE").read_text().startswith("MIT License")
    assert "private/" in (REPO / ".gitignore").read_text().splitlines()
    got = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_licenses.py")],
        capture_output=True,
        text=True,
    )
    assert got.returncode == 0, got.stdout
    from scripts.check_licenses import classify

    assert classify("GNU Affero General Public License v3") == "agpl"
    assert classify("License :: OSI Approved :: GNU General Public License v3 (GPLv3)") == "gpl"
    assert classify("LGPL-2.1-or-later") == "lgpl" and classify("MIT") == "ok"


def test_s6_t10_ci_workflow() -> None:
    """S6-T10: the CI workflow is valid YAML and runs ruff, fast tests, needs_lo tests and the
    web build."""
    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())
    steps = [s.get("run", "") for job in workflow["jobs"].values() for s in job["steps"]]
    text = "\n".join(steps)
    assert "ruff check" in text and "ruff format --check" in text
    assert 'pytest -m "not live and not needs_lo' in text
    assert 'pytest -m "needs_lo' in text
    assert "npm run build" in text and "npm test" in text
    assert "ci_evals.py" in text
    yaml.safe_load((REPO / ".github" / "workflows" / "live-eval.yml").read_text())


@pytest.mark.needs_models
def test_s6_t14_ci_eval_fails_on_regression(tmp_path) -> None:
    """S6-T14: the CI eval job fails when a replay or offline metric regresses beyond its
    tolerance (doctored baseline)."""
    import json

    from scripts import ci_evals

    real = json.loads((ROOT / "evals" / "baseline.json").read_text())
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps(real))
    assert ci_evals.main(["--baseline", str(ok)]) == 0
    doctored = dict(real, metrics=dict(real["metrics"], label_agreement=0.99))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doctored))
    assert ci_evals.main(["--baseline", str(bad)]) == 1


@pytest.mark.needs_models
async def test_s6_t15_replay_eval_offline(no_sockets) -> None:
    """S6-T15: the replay eval runs the full pipeline from recorded outputs with no Ollama and
    no network."""
    from core.llm_replay import DEFAULT_REPLAY_DIR
    from scripts.ci_evals import grounding_metrics, replay_metrics

    metrics = await replay_metrics(DEFAULT_REPLAY_DIR)
    assert metrics["schema_errors"] == 0 and metrics["label_agreement"] >= 0.85
    assert metrics["recall_at_5"] >= 0.90
    grounding = await grounding_metrics()
    assert grounding is not None and grounding["grounding_llm_calls"] == 0
    assert no_sockets.attempts == []


def test_model_step_downloads_only_models_in_use(tmp_path) -> None:
    """Downloads cover the configured reranker and NLI model; `--all` adds the
    evaluation-only candidates (bge-reranker-base)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GROUNDCV_")}
    env["GROUNDCV_HOME"] = str(tmp_path / "home")
    script = str(ROOT / "scripts" / "download_models.py")
    plain = subprocess.run(
        [sys.executable, script, "--dry-run"], capture_output=True, text=True, env=env
    )
    assert "jina-reranker-v1-tiny-en" in plain.stdout and "nli-deberta-v3-small" in plain.stdout
    assert "bge-reranker-base" not in plain.stdout
    every = subprocess.run(
        [sys.executable, script, "--dry-run", "--all"], capture_output=True, text=True, env=env
    )
    assert "bge-reranker-base" in every.stdout
