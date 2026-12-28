"""S16-T19: the Windows CI job, its check for skipped tests, and line endings."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.conftest import SocketGuard, _install_guard, not_on_windows, summary_marker

REPO = Path(__file__).resolve().parents[3]


def test_s16_t19_windows_ci_job() -> None:
    """S16-T19: CI runs lint, every kind of test and the evals on Windows."""
    text = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = yaml.safe_load(text)["jobs"]["python-windows"]
    assert job["runs-on"].startswith("windows-")
    steps = "\n".join(str(step.get("run", "")) for step in job["steps"])
    for text in ("ruff check", "not needs_lo", '"needs_lo and', '"needs_models and',
                 "check_skips.py needs_windows", "ci_evals.py"):  # fmt: skip
        assert text in steps, text


@pytest.mark.parametrize(
    ("passed", "skipped", "code"),
    [(3, {}, 0), (0, {}, 1), (3, {"needs_windows": ["a"]}, 1), (3, {"needs_lo": ["b"]}, 1),
     (3, {"needs_mac": ["c"]}, 0)],
)  # fmt: skip
def test_s16_t19_skipped_tests_fail_the_job(tmp_path, passed, skipped, code) -> None:
    """S16-T19: a skipped Windows test, or none run at all, fails the job."""
    for part in ("fast", "libreoffice", "models"):
        (tmp_path / f"summary-{part}.json").write_text(
            json.dumps({"outcomes": {"needs_windows": {"passed": passed}}, "skipped": skipped})
        )
    script = REPO / "backend/scripts/check_skips.py"
    run = subprocess.run([sys.executable, str(script), "needs_windows", str(tmp_path)])
    assert run.returncode == code


def test_s16_t19_tests_for_other_systems_are_kept_apart(request) -> None:
    """S16-T19: a test for Linux and Mac only is not counted as one missing on Windows; any
    other test keeps its marker."""
    node = request.node
    node.add_marker(pytest.mark.needs_mcp)
    assert summary_marker(node, "win32") == "needs_mcp"
    node.add_marker(not_on_windows)
    assert summary_marker(node, "win32") == "other_system"
    assert summary_marker(node, "linux") == "needs_mcp"


def test_s16_t19_socket_guard_allows_only_the_loops_own_pair(monkeypatch) -> None:
    """S16-T19: Windows joins an event loop's own socket pair over 127.0.0.1. That is not a
    connection of the test; any other one is still refused."""
    windows_way = getattr(socket, "_fallback_socketpair", socket.socketpair)
    monkeypatch.setattr(socket, "socketpair", windows_way)
    no_sockets = _install_guard(monkeypatch, SocketGuard(allow_local=False))
    first, second = socket.socketpair()
    first.close()
    second.close()
    assert no_sockets.attempts == []
    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        socket.socket() as client,
        pytest.raises(AssertionError, match="network connection"),
    ):
        client.connect(server.getsockname())
    assert len(no_sockets.attempts) == 1


def test_s16_t19_line_endings() -> None:
    """S16-T19: Git for Windows keeps the line endings of scripts and recorded data."""
    rules = (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "* text=auto eol=lf" in rules
    assert b"\r" not in (REPO / "install.sh").read_bytes()
