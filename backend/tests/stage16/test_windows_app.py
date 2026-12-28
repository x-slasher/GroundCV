"""S16-T01 to T08, T14 to T16: app code that differs on Windows, simulated on every system."""

from __future__ import annotations

import ast
import asyncio
import logging
import mimetypes
import re
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import files, fonts, programs, render
from core.store import private
from tests.stage6.test_api import _client
from tests.stage14.test_history import SEND
from tests.stage15.test_mac_fonts import _missing, _pkg, _sfnt

ROOT = Path(__file__).resolve().parents[2]
PARTS = ("core", "conversation", "api", "mcp_server")
APP = [path for part in PARTS for path in (ROOT / part).rglob("*.py")]


@pytest.fixture
def windows(tmp_path, monkeypatch) -> Path:
    """A simulated Windows whose folders are all in `tmp_path`."""
    monkeypatch.setattr(programs, "is_windows", lambda: True)
    monkeypatch.setattr(programs, "is_mac", lambda: False)
    monkeypatch.setattr(files, "_WAITS", (0.0, 0.0))
    monkeypatch.setattr(private, "_secured", set())
    private._windows_user.cache_clear()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path / "Windows"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setenv("PROGRAMFILES", str(tmp_path / "Program Files"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
    monkeypatch.delenv("ProgramW6432", raising=False)
    fonts._families.cache_clear()
    yield tmp_path
    fonts._families.cache_clear()
    private._windows_user.cache_clear()


def _office(root: Path) -> Path:
    exe = root / "LibreOffice" / "program" / "soffice.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    return exe


def test_s16_t01_lock(tmp_path) -> None:
    """S16-T01: a held lock is refused, also to another process, and free again afterwards."""
    path = tmp_path / ".busy"
    ask = (
        "import sys; from pathlib import Path; from core.files import try_lock; "
        "sys.exit(0 if try_lock(Path(sys.argv[1])) else 7)"
    )
    held = files.try_lock(path)
    assert held is not None and files.try_lock(path) is None
    assert subprocess.run([sys.executable, "-c", ask, str(path)], cwd=ROOT).returncode == 7
    files.unlock(held)
    assert subprocess.run([sys.executable, "-c", ask, str(path)], cwd=ROOT).returncode == 0


def test_s16_t01_windows_lock_calls(tmp_path, monkeypatch) -> None:
    """S16-T01: without fcntl the lock uses msvcrt: one byte at the start, without waiting."""
    calls = []
    taken = []

    def locking(fd: int, mode: int, count: int) -> None:
        calls.append((mode, count))
        if taken:
            raise PermissionError(13, "taken")

    fake = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr(files, "fcntl", None)
    held = files.try_lock(tmp_path / "x")
    assert held is not None
    files.unlock(held)
    assert calls == [(2, 1), (0, 1)] and held.closed
    taken.append(True)
    assert files.try_lock(tmp_path / "x") is None


def test_s16_t02_libreoffice_folders(windows, monkeypatch) -> None:
    """S16-T02: Program Files first, then the user's own programs; nothing on other systems."""
    assert programs.libreoffice() is None
    own = _office(windows / "Local" / "Programs")
    assert programs.libreoffice() == str(own)
    shared = _office(windows / "Program Files")
    assert programs.libreoffice() == str(shared)
    monkeypatch.setattr(programs, "is_windows", lambda: False)
    assert programs.libreoffice() is None


def test_s16_t03_fonts(windows) -> None:
    """S16-T03: fonts of Windows, of the user and inside LibreOffice count; others are named."""
    for folder, family in (
        (windows / "Windows/Fonts", "House Sans"),
        (windows / "Local/Microsoft/Windows/Fonts", "My Own Font"),
        (_office(windows / "Program Files").parents[1] / "share/fonts/truetype", "Carlito"),
    ):
        folder.mkdir(parents=True)
        (folder / "a.ttf").write_bytes(_sfnt(family))
    names = ("House Sans", "My Own Font", "Calibri", "Fancy Script Pro")
    assert _missing(_pkg(windows, *names), *names) == ["Fancy Script Pro"]


class _Process:
    def __init__(self, log: list, args: tuple, hangs: bool) -> None:
        self.log, self.args, self.pid, self.returncode = log, args, 4321, 0
        self.ended = asyncio.Event()
        if not hangs:
            self.ended.set()

    async def wait(self) -> int:
        await self.ended.wait()
        return 0

    def kill(self) -> None:
        self.log.append("kill")
        self.ended.set()


async def test_s16_t04_whole_family_is_ended(windows, monkeypatch) -> None:
    """S16-T04: a hung conversion ends LibreOffice and the program it started; no window is
    shown, and the profile address is a valid file address."""
    _office(windows / "Program Files")
    log: list = []
    monkeypatch.setattr(programs, "NO_WINDOW", 0x08000000)

    async def start(*args, **kwargs):
        assert kwargs["creationflags"] == 0x08000000
        log.append(args)
        return _Process(log, args, hangs="taskkill" not in args[0])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    with pytest.raises(render.RenderError, match="longer than 1 seconds"):
        await render.to_pdf(
            windows / "a.docx", windows / "out", render.Settings(soffice_timeout_s=1)
        )
    assert log[1][0].endswith("taskkill.exe") and log[1][1:] == ("/F", "/T", "/PID", "4321")
    assert log[2] == "kill"
    address = next(a for a in log[0] if a.startswith("-env:UserInstallation="))
    assert re.match(r"-env:UserInstallation=file:///[^\\ ]+$", address)


def test_s16_t05_private_folder(windows, monkeypatch) -> None:
    """S16-T05: the folder is limited to the user and the system account, once per process, and
    what is inside inherits it."""
    commands = []

    def run(command, **kwargs):
        commands.append([Path(command[0]).name, *command[1:]])
        user = '"pc\\\\someone","S-1-5-21-1-2-3-1001"\n'
        return subprocess.CompletedProcess(command, 0, stdout=user)

    monkeypatch.setattr(private.subprocess, "run", run)
    home = private.private_dir(windows / "home")
    private.private_file(home / "profile.db")
    private.private_dir(home / "sessions")
    private.private_dir(home)
    assert [c[0] for c in commands] == ["whoami.exe", "icacls.exe", "icacls.exe"]
    assert commands[1][1:] == [str(home.resolve()), "/reset", "/q"]
    assert commands[2][1:] == [
        str(home.resolve()), "/inheritance:r", "/grant:r",
        "*S-1-5-21-1-2-3-1001:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F", "/q",
    ]  # fmt: skip


def test_s16_t05_failure_is_logged(windows, monkeypatch, caplog) -> None:
    """S16-T05: when the access list cannot be set, a warning without the path is logged."""

    def run(command, **kwargs):
        raise subprocess.CalledProcessError(5, command)

    monkeypatch.setattr(private.subprocess, "run", run)
    with caplog.at_level(logging.WARNING):
        assert private.private_dir(windows / "home").is_dir()
    assert "could not make stored data private" in caplog.text
    assert str(windows) not in caplog.text


def test_s16_t06_open_files(windows, monkeypatch, caplog) -> None:
    """S16-T06: a file that is open for a moment is replaced and deleted on a later try; one that
    stays open is reported, never called deleted."""
    new, old = windows / "new", windows / "old"
    new.write_text("n")
    real_replace, real_unlink = Path.replace, Path.unlink
    fails = [1, 1]

    def flaky(real):
        def call(self, *args, **kwargs):
            if fails:
                fails.pop()
                raise PermissionError(13, "open elsewhere")
            return real(self, *args, **kwargs)

        return call

    monkeypatch.setattr(Path, "replace", flaky(real_replace))
    monkeypatch.setattr(Path, "unlink", flaky(real_unlink))
    files.replace(new, old)
    assert old.read_text() == "n" and not new.exists()
    fails[:] = [1]
    assert files.delete(old) and not old.exists()
    old.write_text("stays")
    fails[:] = [1] * 50
    with caplog.at_level(logging.WARNING):
        assert files.delete(old) is False
    assert "could not be deleted" in caplog.text and "old" not in caplog.text
    with pytest.raises(PermissionError):
        files.replace(old, windows / "x")


def test_s16_t07_paths_typed_in_the_chat(windows) -> None:
    """S16-T07: backslashes in a Windows path are kept, with and without quotes."""
    from core.cli import _typed_path

    for typed in (r'"C:\Users\x\My CV.docx"', r" C:\Users\x\My CV.docx "):
        assert _typed_path(typed) == r"C:\Users\x\My CV.docx"


async def test_s16_t07_ctrl_c(monkeypatch) -> None:
    """S16-T07: Ctrl+C stops the step only, also where the loop cannot take signals itself."""
    from core.cli import _ctrl_c_stops

    def refuse(*args):
        raise NotImplementedError

    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", refuse, raising=False)
    stopped = asyncio.Event()
    before = signal.getsignal(signal.SIGINT)
    with _ctrl_c_stops(stopped.set):
        signal.raise_signal(signal.SIGINT)
        await asyncio.wait_for(stopped.wait(), 5)
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.needs_mcp
def test_s16_t08_mcp_paths(windows, monkeypatch) -> None:
    """S16-T08: links, junctions and files on another computer are refused; a path that only
    resolves to another spelling (a short name) is accepted."""
    from core.config import Settings
    from mcp_server import server

    ctx = SimpleNamespace(settings=Settings(home=windows / "home"))
    given = windows / "docs" / "cv.docx"
    given.parent.mkdir()
    given.write_bytes(b"cv")
    monkeypatch.setattr(server, "_without_system_link", lambda path: path)
    real_resolve = Path.resolve
    short = windows / "elsewhere" / "cv.docx"
    short.parent.mkdir()
    short.write_bytes(b"cv")
    monkeypatch.setattr(
        Path, "resolve", lambda self, strict=False: short if self == given
        else real_resolve(self, strict=strict),
    )  # fmt: skip
    assert Path(server.copy_cv(str(given), ctx)).read_bytes() == b"cv"
    monkeypatch.setattr(Path, "is_junction", lambda self: self == given.parent)
    with pytest.raises(server.FileRefused, match="not a link"):
        server.copy_cv(str(given), ctx)
    share = SimpleNamespace(drive="\\\\server\\share", suffix=".docx")
    monkeypatch.setattr(server, "_without_system_link", lambda path: share)
    with pytest.raises(server.FileRefused, match="copy the file to this computer"):
        server.copy_cv(r"\\server\share\cv.docx", ctx)


def test_s16_t14_background_start(tmp_path) -> None:
    """S16-T14: started without a window, all output goes to a private log that is emptied at
    each start, in the folder given with --home."""
    home = tmp_path / "my home"
    home.mkdir()
    (home / "server.log").write_text("from the last start")
    code = (
        "import sys, core.cli, core.background as b\n"
        "core.cli.serve_command = lambda: print('served from', core.cli.get_settings().home_dir)\n"
        "sys.stdout = sys.stderr = None\n"
        f"b.main(['groundcv', '--home', {str(home)!r}])\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout == "" and done.stderr == ""
    assert (home / "server.log").read_text(encoding="utf-8").strip() == f"served from {home}"


def test_s16_t15_text_files_name_their_encoding() -> None:
    """S16-T15: Windows does not read text as UTF-8 by itself, so the app always says so. Only
    core/files.py may use the lock module that Windows does not have."""
    problems = []
    for path in APP:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if "fcntl" in names and path.name != "files.py":
                problems.append(f"{path.name}:{node.lineno} fcntl")
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            named = any(k.arg == "encoding" for k in node.keywords)
            if node.func.attr in ("read_text", "write_text") and not named:
                problems.append(f"{path.name}:{node.lineno} {node.func.attr}")
            first = node.args[0] if node.args else None
            mode = first.value if isinstance(first, ast.Constant) else ""
            if node.func.attr == "open" and mode in ("r", "w", "a") and not named:
                problems.append(f"{path.name}:{node.lineno} open")
    assert problems == []


def test_s16_t16_scripts_are_sent_as_scripts(tmp_path, monkeypatch) -> None:
    """S16-T16: the web app loads also when the Windows registry calls .js plain text."""
    from fastapi.testclient import TestClient

    import api.app as app
    from core.config import Settings

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<p>hi")
    (dist / "a.js").write_text("1")
    monkeypatch.setattr(app, "WEB_DIST", dist)
    mimetypes.add_type("text/plain", ".js")
    with TestClient(
        app.create_app(Settings(home=tmp_path / "home")), base_url="http://127.0.0.1:8080"
    ) as client:
        assert client.get("/a.js").headers["content-type"].startswith("text/javascript")


@pytest.mark.parametrize("where", ["one chat", "page", "conversation"])
def test_s16_t06_a_file_left_behind_is_not_called_deleted(tmp_path, monkeypatch, where) -> None:
    """S16-T06: when another program holds a saved file open, the user is told, and what could
    not be deleted stays listed for another try."""
    client, state = _client(tmp_path)
    history = state.history
    made = tmp_path / "cv.docx"
    made.write_bytes(b"x")
    chat = history.start("a chat")
    history.add_file(chat, "file", made)
    with monkeypatch.context() as patch:
        patch.setattr(files, "delete", lambda path: False)
        if where == "conversation":
            client.post(SEND, json={"text": "delete my profile"})
            said = client.post(SEND, json={"text": "Yes, delete"}).text
            assert "open in another program" in said and "is deleted" not in said
        else:
            url = f"/api/chats/{chat}/delete" if where == "one chat" else "/api/my-data/delete"
            got = client.post(url, json={"confirm": True})
            assert got.status_code == 409 and "open in another program" in got.json()["detail"]
        assert history.exists(chat)
    url = f"/api/chats/{chat}/delete"
    assert client.post(url, json={"confirm": True}).status_code == 200
    assert not history.exists(chat) and not list(history.files.rglob("*.docx"))
    client.__exit__(None, None, None)
