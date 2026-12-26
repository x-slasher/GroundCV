"""Stage 17: the container files. The image itself is checked by scripts/docker_smoke.sh."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def _service() -> dict:
    return yaml.safe_load(_read("compose.yaml"))["services"]["groundcv"]


def test_s17_t01_stays_on_this_machine() -> None:
    """S17-T01: the host's own network and no published port, so 127.0.0.1 keeps its meaning."""
    service = _service()
    assert service["network_mode"] == "host"
    assert "ports" not in service
    for name in ("Dockerfile", "compose.yaml"):
        assert "0.0.0.0" not in _read(name)
        assert "GROUNDCV_API_HOST" not in _read(name)


def test_s17_t02_least_rights() -> None:
    """S17-T02: normal user, read-only, no capabilities; only the data volume is kept."""
    service = _service()
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == ["no-new-privileges:true"]
    assert not service.get("privileged")
    assert service["volumes"] == ["data:/data"]
    last_stage = _read("Dockerfile").rsplit("\nFROM ", 1)[1]
    assert re.search(r"^USER groundcv$", last_stage, re.M)


def test_s17_t03_build_context_is_a_list_of_allowed_files() -> None:
    """S17-T03: everything is ignored first; private files and notes are never let back in."""
    lines = [
        line for line in _read(".dockerignore").splitlines() if line and not line.startswith("#")
    ]
    assert lines[0] == "*"
    allowed = [line[1:] for line in lines if line.startswith("!")]
    assert allowed
    for path in allowed:
        assert path.startswith(("backend/", "frontend/")) and "*" not in path, path
        assert not path.startswith(("backend/tests", "backend/training")), path
        assert (REPO / path).exists(), path


def test_s17_t04_no_model_download_while_building() -> None:
    """S17-T04: models are downloaded only after asking (hard rule 5), never by the build."""
    commands = [
        line for line in _read("Dockerfile").splitlines() if not line.lstrip().startswith("#")
    ]
    text = "\n".join(commands)
    assert "download_models" not in text
    assert "ollama" not in text.lower()
    assert "--yes" not in text


def test_s17_t05_same_packages_as_the_installer() -> None:
    """S17-T05: the image has the LibreOffice and font packages of install.sh, and uses the
    locked Python and web packages."""
    block = re.search(r"APT_PACKAGES=\(([^)]*)\)", _read("install.sh"))
    assert block
    packages = set(block[1].split()) - {"nodejs", "npm", "curl"}  # build tools
    dockerfile = _read("Dockerfile")
    for package in packages:
        assert package in dockerfile, package
    assert dockerfile.count("uv sync --frozen --no-dev") == 2
    assert "npm ci" in dockerfile


def test_s17_t11_ci_builds_and_checks_the_image() -> None:
    """S17-T11: CI runs the smoke test on Linux and checks the script itself."""
    jobs = yaml.safe_load(_read(".github/workflows/ci.yml"))["jobs"]
    assert jobs["docker"]["runs-on"].startswith("ubuntu-")
    steps = "\n".join(str(step.get("run", "")) for step in jobs["docker"]["steps"])
    assert "backend/scripts/docker_smoke.sh" in steps
    lint = "\n".join(str(step.get("run", "")) for step in jobs["python"]["steps"])
    assert re.search(r"shellcheck .*docker_smoke\.sh", lint, re.S)
