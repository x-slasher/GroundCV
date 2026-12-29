"""Stage 17: the container files. The image itself is checked by scripts/docker_smoke.sh."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import yaml

from scripts import container_forward

REPO = Path(__file__).resolve().parents[3]


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


class _Loader(yaml.SafeLoader):
    """Also reads Compose's own `!reset`."""


_Loader.add_constructor("!reset", lambda loader, node: None)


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


def test_s17_t12_docker_desktop_stays_on_this_machine() -> None:
    """S17-T12: on Docker Desktop the page is opened on the computer's 127.0.0.1 only, and nothing
    but the network differs from compose.yaml."""
    service = yaml.load(_read("compose.desktop.yaml"), _Loader)["services"]["groundcv"]  # noqa: S506
    assert service.pop("extends") == {"file": "compose.yaml", "service": "groundcv"}
    assert service.pop("ports") == ["127.0.0.1:${GROUNDCV_API_PORT:-8080}:8081"]
    assert service.pop("network_mode") is None
    assert service.pop("extra_hosts") == ["host.docker.internal:host-gateway"]
    assert service.pop("command") == ["python", "scripts/container_forward.py"]
    assert service.pop("environment")["OLLAMA_HOST"] == "http://127.0.0.1:11434"
    assert not service
    assert container_forward.OLLAMA == ("host.docker.internal", 11434)
    assert container_forward.OLLAMA_DOOR[0] == container_forward.APP[0] == "127.0.0.1"


async def _echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    writer.close()


def _port(server: asyncio.Server) -> int:
    return server.sockets[0].getsockname()[1]


async def test_s17_t14_forwards_unchanged_and_closes_both_sides() -> None:
    """S17-T14: bytes pass unchanged; when the browser leaves, the far side is told at once."""
    left = asyncio.Event()

    async def far(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _echo(reader, writer)
        left.set()

    target = await asyncio.start_server(far, "127.0.0.1", 0)
    door = await container_forward.listen(("127.0.0.1", 0), ("127.0.0.1", _port(target)))
    async with target, door:
        reader, writer = await asyncio.open_connection("127.0.0.1", _port(door))
        sent = bytes(range(256)) * 2000
        writer.write(sent)
        assert await asyncio.wait_for(reader.readexactly(len(sent)), 5) == sent
        writer.close()
        await asyncio.wait_for(left.wait(), 5)


async def test_s17_t14_a_reply_is_sent_to_the_end() -> None:
    """S17-T14: a far side that answers and closes does not cut its own reply short."""
    reply = b"x" * 3_000_000

    async def far(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.write(reply)
        await writer.drain()
        writer.close()

    target = await asyncio.start_server(far, "127.0.0.1", 0)
    door = await container_forward.listen(("127.0.0.1", 0), ("127.0.0.1", _port(target)))
    async with target, door:
        reader, writer = await asyncio.open_connection("127.0.0.1", _port(door))
        assert await asyncio.wait_for(reader.read(-1), 5) == reply
        writer.close()


async def test_s17_t14_nothing_there() -> None:
    """S17-T14: without Ollama the connection is closed, so the app can say so at once."""
    unused = await asyncio.start_server(_echo, "127.0.0.1", 0)
    port = _port(unused)
    unused.close()
    await unused.wait_closed()
    door = await container_forward.listen(("127.0.0.1", 0), ("127.0.0.1", port))
    async with door:
        reader, writer = await asyncio.open_connection("127.0.0.1", _port(door))
        assert await asyncio.wait_for(reader.read(), 10) == b""
        writer.close()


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


def test_s17_t05_packages_in_the_image() -> None:
    """S17-T05: the image has LibreOffice and the metric-compatible fonts, and uses the locked
    Python and web packages."""
    dockerfile = _read("Dockerfile")
    for package in ("libreoffice-writer", "fonts-crosextra-carlito", "fonts-crosextra-caladea",
                    "fonts-liberation", "fontconfig"):  # fmt: skip
        assert package in dockerfile, package
    assert dockerfile.count("uv sync --frozen --no-dev") == 2
    assert "npm ci" in dockerfile


def test_docker_is_the_only_way_to_run_it() -> None:
    """DECISIONS 63: no installer, and the guides never send anyone to one
    (Ollama has its own; the old uninstaller is mentioned)."""
    assert not [p.name for p in REPO.glob("*install*")]
    for name in ("README.md", "docs/SETUP.md", "CONTRIBUTING.md"):
        assert not re.search(r"(?<!un)(?<!ollama\.com/)install\.(sh|ps1)", _read(name)), name
    assert "docker compose up -d" in _read("README.md")


def test_line_endings() -> None:
    """Git for Windows keeps the line endings of the scripts that run in the container."""
    assert "* text=auto eol=lf" in _read(".gitattributes").splitlines()


def test_s17_t11_ci_builds_and_checks_the_image() -> None:
    """S17-T11: CI runs the smoke test on Linux and checks the script itself."""
    jobs = yaml.safe_load(_read(".github/workflows/ci.yml"))["jobs"]
    assert jobs["docker"]["strategy"]["matrix"]["runner"] == ["ubuntu-24.04", "ubuntu-24.04-arm"]
    steps = "\n".join(str(step.get("run", "")) for step in jobs["docker"]["steps"])
    assert "backend/scripts/docker_smoke.sh" in steps
    assert "backend/scripts/docker_smoke.sh --desktop" in steps
    lint = "\n".join(str(step.get("run", "")) for step in jobs["python"]["steps"])
    assert re.search(r"shellcheck .*docker_smoke\.sh", lint, re.S)
