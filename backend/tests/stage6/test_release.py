"""S6-T07 to T10, T13 to T15: web build, installer, repo hygiene, CI, replay evals."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.conftest import not_on_windows

ROOT = Path(__file__).resolve().parents[2]  # backend/
NPM = shutil.which("npm") or "npm"  # Windows: npm.cmd, only found by its full name
REPO = ROOT.parent  # the repository: installer, docs, frontend, CI
# The Mac steps have their own tests: tests/stage15/test_installer_mac.py.
LINUX_STEPS = pytest.mark.skipif(sys.platform != "linux", reason="apt and systemd steps")


def _stub_ollama(tmp_path: Path, models: list[str]) -> Path:
    """A fake `ollama` on PATH that reports the given models."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    listing = "NAME ID SIZE MODIFIED\\n" + "".join(f"{m} abc 1GB now\\n" for m in models)
    script = bin_dir / "ollama"
    version = 'echo "ollama version is 0.40.17"'
    script.write_text(
        f'#!/bin/sh\nif [ "$1" = "list" ]; then printf "{listing}"; else {version}; fi\n'
    )
    script.chmod(0o755)
    return bin_dir


def _installer(args: list[str], path: str, stdin: str = "") -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GROUNDCV_")}
    env["PATH"] = path
    return subprocess.run(
        ["bash", str(REPO / "install.sh"), *args],
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def _system_path() -> str:
    """PATH without /usr/local/bin (where the real ollama lives), keeping uv."""
    uv_dir = str(Path(shutil.which("uv") or "/usr/bin/uv").parent)
    return f"{uv_dir}:/usr/bin:/bin"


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


@LINUX_STEPS
def test_s6_t08_dry_run_and_shellcheck(tmp_path) -> None:
    """S6-T08: with Ollama and models present, `install.sh --dry-run` lists every step and
    exits 0; shellcheck is clean."""
    bin_dir = _stub_ollama(tmp_path, ["gemma4:e4b", "qwen3-embedding:0.6b"])
    got = _installer(["--dry-run"], f"{bin_dir}:{_system_path()}")
    assert got.returncode == 0, got.stdout + got.stderr
    for step in (
        "Checking the system",
        "Ollama",
        "System packages",
        "uv (Python package manager)",
        "Language models",
        "Python dependencies",
        "ONNX models",
        "Web app",
        "App folder and service",
        "Done",
    ):
        assert f"== {step}" in got.stdout
    assert "gemma4:e4b: installed." in got.stdout and "$ uv sync" in got.stdout
    shellcheck = shutil.which("shellcheck") or str(Path(sys.executable).parent / "shellcheck")
    lint = subprocess.run(
        [shellcheck, "install.sh", "uninstall.sh"], cwd=REPO, capture_output=True, text=True
    )
    assert lint.returncode == 0, lint.stdout


@LINUX_STEPS
def test_s6_t13_installer_without_ollama_and_models(tmp_path) -> None:
    """S6-T13: without Ollama, the dry run prints the install command and exits non-zero; with
    a model missing it shows the size and asks ("n" skips); --dry-run --yes only prints."""
    missing = _installer(["--dry-run"], _system_path())
    assert missing.returncode != 0
    assert "curl -fsSL https://ollama.com/install.sh | sh" in missing.stdout

    bin_dir = _stub_ollama(tmp_path, ["qwen3-embedding:0.6b"])
    path = f"{bin_dir}:{_system_path()}"
    asked = _installer(["--dry-run"], path, stdin="n\n")
    assert asked.returncode == 0
    assert "Download gemma4:e4b (6.6 GB)?" in asked.stdout and "Skipped gemma4:e4b" in asked.stdout
    assert "ollama pull" not in asked.stdout
    yes = _installer(["--dry-run", "--yes"], path)
    assert yes.returncode == 0 and "Would download gemma4:e4b (6.6 GB)." in yes.stdout
    assert "Download gemma4:e4b (6.6 GB)?" not in yes.stdout and "$ ollama pull" not in yes.stdout
    assert "--yes --dry-run" in yes.stdout  # ONNX download step also only prints


def test_s6_t09_repo_hygiene() -> None:
    """S6-T09 (R31, R50): no .docx outside tests/fixtures; LICENSE is MIT; .gitignore has
    private/; no GPL or AGPL Python dependency; LGPL packages appear in the README."""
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


@not_on_windows
def test_installer_downloads_only_models_in_use(tmp_path) -> None:
    """Install-time downloads cover the configured reranker and NLI model; `--all` adds the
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
