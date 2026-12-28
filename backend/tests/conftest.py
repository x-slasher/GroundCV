"""Shared test setup: markers, auto-skips, FakeLLM, socket guard, isolated home folder."""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import socket
import sys
import threading
from collections import defaultdict
from pathlib import Path

import pytest

from core.llm_fake import FakeCall, FakeLLM, UnqueuedPrompt, hash_vector

__all__ = ["FakeCall", "FakeLLM", "UnqueuedPrompt", "hash_vector"]

ROOT = Path(__file__).resolve().parent.parent
# The Linux and Mac file rights, shell scripts and links; Windows has its own tests (Stage 16).
NOT_ON_WINDOWS = "Linux and Mac only"
not_on_windows = pytest.mark.skipif(sys.platform == "win32", reason=NOT_ON_WINDOWS)

# A test with several markers is counted under the first one here, so a Mac or Windows test that
# also needs LibreOffice counts as a Mac or Windows test.
MARKERS = (
    "live",
    "needs_mac",
    "needs_windows",
    "needs_lo",
    "needs_models",
    "needs_training",
    "needs_mcp",
)


# ---------------------------------------------------------------------------
# Options and markers


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="run tests that need Ollama")


def _live_enabled(config: pytest.Config) -> bool:
    return bool(config.getoption("--live")) or os.environ.get("GROUNDCV_LIVE") == "1"


def _lo_missing() -> str | None:
    from core.programs import libreoffice

    return None if libreoffice() else "needs LibreOffice"


def _models_missing() -> str | None:
    from core.models.loader import is_installed, load_registry

    specs = [s for s in load_registry() if s.kind != "test"]
    if not specs:
        return "no ONNX models are registered yet"
    missing = [s.name for s in specs if not is_installed(s.name)]
    if missing:
        return f"ONNX models not downloaded: {', '.join(missing)}"
    return None


def _mcp_missing() -> str:
    """Why the Stage 10 MCP extra is unavailable, or "" when it is installed."""
    import importlib.util

    if importlib.util.find_spec("mcp") is None:
        return "the mcp extra is not installed (uv sync --extra mcp)"
    return ""


def _training_missing() -> str | None:
    """The Stage 9 `training` extra (torch, transformers, peft) is optional."""
    import importlib.util

    missing = [m for m in ("torch", "transformers", "peft")
               if importlib.util.find_spec(m) is None]  # fmt: skip
    return f"training extra not installed ({', '.join(missing)})" if missing else None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    live = _live_enabled(config)
    lo_reason = _lo_missing()
    models_reason: str | None = None
    models_checked = False
    for item in items:
        if "live" in item.keywords and not live:
            item.add_marker(pytest.mark.skip(reason="live test: pass --live or GROUNDCV_LIVE=1"))
        if "needs_lo" in item.keywords and lo_reason:
            item.add_marker(pytest.mark.skip(reason=lo_reason))
        if "needs_mac" in item.keywords and sys.platform != "darwin":
            item.add_marker(pytest.mark.skip(reason="needs a Mac"))
        windows = item.get_closest_marker("needs_windows")
        if windows and sys.platform != "win32":
            # The installer tests also run elsewhere where PowerShell (`pwsh`) is installed.
            other = windows.kwargs.get("or_program")
            if not (other and shutil.which(other)):
                item.add_marker(pytest.mark.skip(reason="needs Windows"))
        if "needs_training" in item.keywords and _training_missing():
            item.add_marker(pytest.mark.skip(reason=_training_missing()))
        if "needs_mcp" in item.keywords and _mcp_missing():
            item.add_marker(pytest.mark.skip(reason=_mcp_missing()))
        if "needs_models" in item.keywords:
            if not models_checked:
                models_reason, models_checked = _models_missing(), True
            if models_reason:
                item.add_marker(pytest.mark.skip(reason=models_reason))


# ---------------------------------------------------------------------------
# Per-marker summary for scripts/gate.sh

_OUTCOMES: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
_SKIPPED: dict[str, list[str]] = defaultdict(list)
_ITEM_MARKER: dict[str, str] = {}


def summary_marker(item: pytest.Item, platform: str = sys.platform) -> str:
    """The marker a test is counted under. On Windows a test for Linux and Mac only is kept
    apart: scripts/check_skips.py must not take it for one that should have run there."""
    if platform == "win32" and any(
        m.kwargs.get("reason") == NOT_ON_WINDOWS for m in item.iter_markers("skipif")
    ):
        return "other_system"
    return next((m for m in MARKERS if item.get_closest_marker(m)), "unmarked")


def pytest_itemcollected(item: pytest.Item) -> None:
    _ITEM_MARKER[item.nodeid] = summary_marker(item)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    marker = _ITEM_MARKER.get(report.nodeid, "unmarked")
    if report.skipped and report.when in ("setup", "call"):
        _SKIPPED[marker].append(report.nodeid)
    if report.when == "setup" and report.skipped:
        _OUTCOMES[marker]["skipped"] += 1
    elif report.when == "setup" and report.failed:
        _OUTCOMES[marker]["error"] += 1
    elif report.when == "call":
        if report.passed:
            _OUTCOMES[marker]["passed"] += 1
        elif report.skipped:
            _OUTCOMES[marker]["skipped"] += 1
        else:
            _OUTCOMES[marker]["failed"] += 1


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    target = os.environ.get("GROUNDCV_GATE_SUMMARY")
    if target:
        Path(target).write_text(json.dumps({"outcomes": _OUTCOMES, "skipped": _SKIPPED}, indent=1))


# ---------------------------------------------------------------------------
# Fixtures


@pytest.fixture(autouse=True)
def isolated_env(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep tests away from the real ~/.groundcv and from the owner's shell settings.

    Non-live tests start with no GROUNDCV_* or OLLAMA_HOST variables, so they always see the
    documented defaults. Live tests keep the owner's model settings but never the test hooks.
    One exception: non-live tests before Stage 10 run with GROUNDCV_AGENT=off. Their scripted
    models describe the Stage 9 code paths, which the agent leaves unchanged when off (Stage 10
    build 1); Stage 10 tests set the agent themselves, and live tests use the real default.
    """
    live = request.node.get_closest_marker("live") is not None
    real_home = Path(os.environ.get("GROUNDCV_HOME", "~/.groundcv")).expanduser()
    for name in list(os.environ):
        if name in ("GROUNDCV_LLM", "GROUNDCV_TESTING") or (
            not live and (name.startswith("GROUNDCV_") or name == "OLLAMA_HOST")
        ):
            monkeypatch.delenv(name, raising=False)
    if not live and "stage10" not in request.node.path.parts:
        monkeypatch.setenv("GROUNDCV_AGENT", "off")
    if request.node.get_closest_marker("needs_models") is None:
        home = tmp_path / "groundcv_home"
        monkeypatch.setenv("GROUNDCV_HOME", str(home))
        if live and (real_home / "models").is_dir():
            # Live tests use the installed ONNX models but never the real profile.
            home.mkdir(parents=True, exist_ok=True)
            _link_folder(home / "models", real_home / "models")


def _link_folder(link: Path, target: Path) -> None:
    """A symbolic link needs extra rights on Windows; a junction does the same without them."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


class FixtureSet:
    """Generated fixture CVs (R46) and what each should contain."""

    def __init__(self, directory: Path, expected: dict[str, dict]):
        self.dir = directory
        self.expected = expected

    def path(self, name: str) -> Path:
        return self.dir / (name if "." in name else f"{name}.docx")

    def good(self) -> list[str]:
        return sorted(n.removesuffix(".docx") for n in self.expected if n.startswith("cv_"))


@pytest.fixture(scope="session")
def cv_fixtures() -> FixtureSet:
    from tests.fixtures.build_fixtures import OUT, build_all

    return FixtureSet(OUT, build_all(OUT))


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


_LOCAL_NAMES = {"localhost", "localhost.localdomain"}


def _is_local(address: object) -> bool:
    if not isinstance(address, tuple) or not address:
        return True  # AF_UNIX paths and similar are local
    host = str(address[0])
    if host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class SocketGuard:
    """Records and blocks outgoing connections. `allow_local=False` blocks every connection."""

    def __init__(self, allow_local: bool):
        self.allow_local = allow_local
        self.attempts: list[object] = []
        self.pairing = threading.local()

    def check(self, address: object) -> None:
        if getattr(self.pairing, "on", False):
            return
        self.attempts.append(address)
        if not (self.allow_local and _is_local(address)):
            raise AssertionError(f"Test opened a network connection to {address!r}")


def _install_guard(monkeypatch: pytest.MonkeyPatch, guard: SocketGuard) -> SocketGuard:
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def connect(self, address):  # type: ignore[no-untyped-def]
        guard.check(address)
        return original_connect(self, address)

    def connect_ex(self, address):  # type: ignore[no-untyped-def]
        guard.check(address)
        return original_connect_ex(self, address)

    original_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):  # type: ignore[no-untyped-def]
        if host is not None and not (guard.allow_local and _is_local((host, 0))):
            guard.check((host, args[0] if args else 0))
        return original_getaddrinfo(host, *args, **kwargs)

    original_socketpair = socket.socketpair

    def socketpair(*args, **kwargs):  # type: ignore[no-untyped-def]
        # Every asyncio loop makes one for itself; on Windows Python joins it over 127.0.0.1.
        guard.pairing.on = True
        try:
            return original_socketpair(*args, **kwargs)
        finally:
            guard.pairing.on = False

    monkeypatch.setattr(socket, "socketpair", socketpair)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return guard


@pytest.fixture
def socket_guard(monkeypatch: pytest.MonkeyPatch) -> SocketGuard:
    """Fail any connection to anything other than 127.0.0.1 / ::1 / localhost."""
    return _install_guard(monkeypatch, SocketGuard(allow_local=True))


@pytest.fixture
def no_sockets(monkeypatch: pytest.MonkeyPatch) -> SocketGuard:
    """Fail any connection at all, including to localhost."""
    return _install_guard(monkeypatch, SocketGuard(allow_local=False))
